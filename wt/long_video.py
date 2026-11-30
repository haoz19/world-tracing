"""Long-video inference with the dynamic model.

The dynamic model denoises fixed-length clips (``clip_length`` frames, 24 for
``r91b``).  :func:`infer_long_video` covers a longer video with overlapping
windows that all use one square crop (``preprocess_clip_for_model`` over every
frame) and stitches them without blending:

1. **Windows** of ``clip_length`` frames at stride 16; the last window ends on
   the last frame.  Each frame is taken from the window in which it lies
   closest to the window centre (no averaging, no interpolation).
2. **Shared noise**: a frame receives the same initial noise in every window
   that contains it (the trained frame-correlated prior, indexed by the global
   frame number), so overlapping windows start from the same sample.
3. **Cleanup**: the released dynamic edge-flyer preset
   (:data:`wt.postproc.DYNAMIC_PRESET_SOFT_L0`) filters each frame's mask; XYZ
   stays the raw prediction.
4. **Scale alignment**: the scale of a prediction is only defined per window.
   Each window gets one positive scalar, fitted on the layer-0 points of the
   frames it shares with the previous window and chained from the first one.
5. **Ray gauge** (optional): the predicted field of view also drifts slightly
   between windows.  Each frame's intrinsics ``K_t`` are fitted to its layer-0
   points and all its layers are mapped to frame 0's camera,
   ``p' = K_0^-1 K_t p`` (depth unchanged), so every frame projects with ``K_0``.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
import torch

from wt.inference import _bypass_activation_checkpointing, inference_video_diffusion
from wt.postproc import DYNAMIC_PRESET_SOFT_L0, filter_edge_flyers

WINDOW_STRIDE = 16


def plan_windows(
    num_frames: int, window: int, stride: int = WINDOW_STRIDE
) -> tuple[list[int], list[int]]:
    """Return the window start frames and, per frame, the index of its owner window."""
    if num_frames < window:
        raise ValueError(f"need at least {window} frames, got {num_frames}")
    starts = list(range(0, num_frames - window + 1, stride))
    if starts[-1] != num_frames - window:
        starts.append(num_frames - window)
    owner = [
        min(
            (i for i, s in enumerate(starts) if s <= f < s + window),
            key=lambda i: (abs(f - (starts[i] + (window - 1) / 2)), i),
        )
        for f in range(num_frames)
    ]
    return starts, owner


def shared_window_noise(
    frame_ids: list[int],
    num_layers: int,
    height: int,
    width: int,
    channels: int,
    rho: float,
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    """Frame-correlated prior noise ``[1, C, T*L, H, W]`` indexed by global frame.

    ``x[f] = sqrt(rho) * eps_shared + sqrt(1 - rho) * eps_f``, with ``eps_shared``
    drawn from ``seed`` and ``eps_f`` from a generator seeded by ``(seed, f)``,
    so frame ``f`` gets identical noise in every window that contains it.
    """
    shape = (1, num_layers * height * width, channels)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    shared = torch.randn(shape, generator=gen, device=device)
    frames = []
    for f in frame_ids:
        gen.manual_seed(seed + 1000003 * (int(f) + 1))
        indep = torch.randn(shape, generator=gen, device=device)
        frames.append(math.sqrt(rho) * shared + math.sqrt(1.0 - rho) * indep)
    num_time = len(frame_ids)
    return (
        torch.stack(frames, dim=1)
        .reshape(1, num_time, num_layers, height, width, channels)
        .permute(0, 5, 1, 2, 3, 4)
        .reshape(1, channels, num_time * num_layers, height, width)
        .contiguous()
    )


def fit_intrinsics(xyz_l0: np.ndarray, mask_l0: np.ndarray) -> tuple[np.ndarray, float]:
    """Pinhole ``K`` (float64) fitted to layer-0 points, and its p95 error in pixels.

    Least squares of ``u = fx X/Z + cx`` and ``v = fy Y/Z + cy`` with pixel
    centres at ``+0.5`` (same model as :func:`wt.solve_intrinsics_from_xyz`).
    """
    width = mask_l0.shape[1]
    valid = mask_l0 & np.isfinite(xyz_l0).all(-1) & (xyz_l0[..., 2] > 0)
    ids = np.flatnonzero(valid)
    if len(ids) < 128:
        raise ValueError(f"only {len(ids)} valid layer-0 pixels; cannot fit intrinsics")
    p = xyz_l0.reshape(-1, 3)[ids].astype(np.float64)
    xy = p[:, :2] / p[:, 2:]
    uv = np.c_[ids % width + 0.5, ids // width + 0.5]
    ones = np.ones(len(p))
    fx, cx = np.linalg.lstsq(np.c_[xy[:, 0], ones], uv[:, 0], rcond=None)[0]
    fy, cy = np.linalg.lstsq(np.c_[xy[:, 1], ones], uv[:, 1], rcond=None)[0]
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
    error = np.linalg.norm(xy * [fx, fy] + [cx, cy] - uv, axis=1)
    return K, float(np.quantile(error, 0.95))


def overlap_scale(
    xyz_a: np.ndarray, mask_a: np.ndarray, xyz_b: np.ndarray, mask_b: np.ndarray
) -> float:
    """Scale ``s`` with ``s * b ~= a`` from the layer-0 maps of shared frames.

    Inputs are ``[S, H, W, 3]`` / ``[S, H, W]`` for the S frames both windows
    contain.  Per frame: median over the common mask (eroded by one pixel) of
    the per-point radial least-squares ratio ``<a, b> / <b, b>``.  The scale is
    the median over every other shared frame, as in the demo pipeline.
    """
    kernel = np.ones((3, 3), np.uint8)
    ratios = []
    for a, ma, b, mb in zip(xyz_a, mask_a, xyz_b, mask_b):
        valid = cv2.erode((ma & mb).astype(np.uint8), kernel).astype(bool)
        pa, pb = a[valid].astype(np.float64), b[valid].astype(np.float64)
        ratio = np.einsum("ij,ij->i", pa, pb) / np.maximum(np.einsum("ij,ij->i", pb, pb), 1e-12)
        ratios.append(float(np.median(ratio)))
    return float(np.median(ratios[::2]))


@torch.no_grad()
def infer_long_video(
    model,
    cfg: dict,
    rgb_clip: torch.Tensor,
    mask_clip: torch.Tensor,
    *,
    seed: int = 42,
    stride: int = WINDOW_STRIDE,
    cleanup: bool = True,
    ray_gauge: bool = True,
) -> dict:
    """Predict a whole video of ``N >= clip_length`` frames (see module docstring).

    Args:
        model / cfg: a dynamic config from :func:`wt.checkpoint.build_model_and_load_ckpt`.
        rgb_clip / mask_clip: every frame, preprocessed together by
            :func:`wt.data.preprocess_clip_for_model` (``[1, N, 3, H, W]`` and
            ``[1, N, L, H, W]``, any device).

    Returns a dict with ``xyz`` ``[N, L, H, W, 3]`` float32 (camera coordinates of
    each frame, 0 outside ``mask``), ``mask`` ``[N, L, H, W]`` bool, ``K``
    ``[N, 3, 3]`` (equal to frame 0's with ``ray_gauge``), ``window_starts``,
    ``owner_window`` ``[N]``, ``window_scale`` (per window) and
    ``intrinsics_fit_p95_px`` ``[N]``.
    """
    device = next(model.parameters()).device
    window = int(cfg["clip_length"])
    kwargs = dict(cfg["inference_kwargs"])
    rho = float(kwargs.get("noise_time_corr", 0.0))
    num_frames, num_layers, height, width = mask_clip.shape[1:]
    starts, owner = plan_windows(num_frames, window, stride)
    print(f"[wt] {num_frames} frames -> {len(starts)} window(s) of {window} starting at {starts}")

    xyz_out = np.zeros((num_frames, num_layers, height, width, 3), np.float32)
    mask_out = np.zeros((num_frames, num_layers, height, width), bool)
    scales: list[float] = []
    previous = None  # (start, layer-0 xyz, layer-0 mask) of the previous window
    for w, start in enumerate(starts):
        frames = list(range(start, start + window))
        noise = shared_window_noise(frames, num_layers, height, width, 3, rho, seed, device)
        torch.manual_seed(seed)  # the model's own draws (noise fill outside the mask)
        torch.cuda.manual_seed(seed)
        with (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16),
            _bypass_activation_checkpointing(model),
        ):
            xyz, mask, _ = inference_video_diffusion(
                model,
                rgb_clip[:, start : start + window].to(device),
                gt_mask_clip=mask_clip[:, start : start + window].to(device),
                use_gt_mask=True,
                invalid_fill_mode="noise",
                initial_noise=noise,
                **kwargs,
            )
        xyz = xyz[0].float().cpu().numpy()
        mask = mask[0].cpu().numpy().astype(bool)
        if cleanup:
            mask = np.stack(
                [filter_edge_flyers(x, m, **DYNAMIC_PRESET_SOFT_L0)[1] for x, m in zip(xyz, mask)]
            )
        if previous is None:
            scales.append(1.0)
        else:
            prev_start, prev_xyz, prev_mask = previous
            shared = prev_start + window - start
            relative = overlap_scale(
                prev_xyz[-shared:], prev_mask[-shared:], xyz[:shared, 0], mask[:shared, 0]
            )
            if not 0.8 < relative < 1.2:
                print(f"[wt] WARNING: large scale change between windows {w - 1} and {w}: {relative:.3f}")
            scales.append(scales[-1] * relative)
        print(f"[wt] window {w}: frames {start}-{start + window - 1}, scale {scales[-1]:.4f}")
        for f in frames:
            if owner[f] == w:
                m = mask[f - start] & np.isfinite(xyz[f - start]).all(-1) & (xyz[f - start, ..., 2] > 0)
                xyz_out[f][m] = xyz[f - start][m] * np.float32(scales[-1])
                mask_out[f] = m
        previous = (start, xyz[:, 0].copy(), mask[:, 0].copy())
        del xyz, mask, noise

    K = np.zeros((num_frames, 3, 3))
    fit_error = np.zeros(num_frames)
    for f in range(num_frames):
        K[f], fit_error[f] = fit_intrinsics(xyz_out[f, 0], mask_out[f, 0])
    if fit_error.max() > 2.0:
        print(f"[wt] WARNING: layer-0 intrinsics fit p95 error up to {fit_error.max():.2f} px")
    if ray_gauge:
        inv_k0 = np.linalg.inv(K[0])
        for f in range(num_frames):
            m = mask_out[f]
            xyz_out[f][m] = (xyz_out[f][m].astype(np.float64) @ (inv_k0 @ K[f]).T).astype(np.float32)
        K[:] = K[0]
    return dict(
        xyz=xyz_out,
        mask=mask_out,
        K=K,
        window_starts=np.asarray(starts),
        owner_window=np.asarray(owner),
        window_scale=np.asarray(scales),
        intrinsics_fit_p95_px=fit_error,
    )
