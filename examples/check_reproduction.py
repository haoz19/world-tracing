"""Check that your install reproduces our reference outputs of a released model.

Downloads reference inputs together with the depth maps we obtained for them
with the released checkpoint, runs the same inputs through your install and
reports how far your depth maps are from ours:

* ``--config r91b`` (default): five DAVIS clips, 24 RGBA frames each (every
  2nd frame, DAVIS ground-truth masks as alpha);
* ``--config r76``: the same clips with 16 frames (the previous dynamic model);
* ``--config r107``: five object images from ``examples/test_images/object``.

Usage
-----

.. code-block:: bash

    # all reference clips x 4 seeds (~1.5 min per clip and seed on an H100)
    python examples/check_reproduction.py

    # quick check: one seed per clip
    python examples/check_reproduction.py --seeds 42

    # the object model (a few seconds per image)
    python examples/check_reproduction.py --config r107

How to read the result: the same code and weights reproduce the reference up
to GPU floating-point noise (well below ``PASS_REL_DIFF``; the newer models
vary less between seeds, hence their tighter threshold).  Anything that
changes the sampling -- outdated code or weights, a different noise prior,
different preprocessing -- gives a different sample, which differs from the
reference about as much as another seed does (the per-clip "seed gap" printed
next to each result).

Your predictions are written to ``--out`` so they can be sent back to us.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from wt import inference_diffusion, inference_video_diffusion
from wt.checkpoint import HF_REPOS, build_model_and_load_ckpt
from wt.data import (
    load_rgba_image,
    load_video_clip,
    preprocess_clip_for_model,
    preprocess_rgba_for_model,
)
from wt.inference import _bypass_activation_checkpointing

REF_SUBDIR = {"r91b": "reproduce/davis", "r76": "reproduce/davis", "r107": "reproduce/objects"}
PASS_REL_DIFF = {"r76": 0.01, "r91b": 0.002, "r107": 0.002}


def fetch_reference(config: str, ref: str | None) -> Path:
    if ref is not None:
        return Path(ref)
    from huggingface_hub import snapshot_download

    subdir = REF_SUBDIR[config]
    root = snapshot_download(HF_REPOS[config], allow_patterns=[f"{subdir}/*"])
    return Path(root) / subdir


@torch.no_grad()
def predict(model, cfg: dict, sample_dir: Path, seeds: list[int], device: torch.device):
    """Run one reference sample like ``examples/infer_video.py`` (``frames/``)
    or ``examples/infer_rgba.py`` (``input.png``) with their default flags.

    Returns the model-resolution RGB the network saw ``[T, H, W, 3]`` and, per
    seed, depth ``[S, T, L, H, W]`` (float16, 0 outside the mask) and mask
    (``T = 1`` for an image).
    """
    bg_color = cfg.get("bg_color", (128, 128, 128))
    size, layers = cfg["image_size"], cfg["model_kwargs"]["num_layers"]
    video = cfg.get("clip_length") is not None
    if video:
        _, rgba = load_video_clip(sample_dir / "frames")
        rgb, mask, intr, rgb_resized = preprocess_clip_for_model(
            rgba, image_size=size, num_layers=layers, bg_color=bg_color
        )
        run = inference_video_diffusion
        inputs = dict(gt_mask_clip=mask.to(device))
    else:
        rgba = load_rgba_image(sample_dir / "input.png")
        rgb, mask, intr = preprocess_rgba_for_model(
            rgba, image_size=size, num_layers=layers, bg_color=bg_color
        )
        rgb_resized = [(rgb[0].permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)]
        run = inference_diffusion
        inputs = dict(gt_mask=mask.to(device))
    depths, masks = [], []
    for seed in seeds:
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        with (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16),
            _bypass_activation_checkpointing(model),
        ):
            xyz, m, _ = run(
                model,
                rgb.to(device),
                use_gt_mask=True,
                intrinsics=intr.to(device),
                invalid_fill_mode="noise",
                **inputs,
                **cfg["inference_kwargs"],
            )
        m = m.cpu().numpy().astype(bool).reshape(-1, *m.shape[-3:])  # [T, L, H, W]
        z = xyz[..., 2].float().cpu().numpy().reshape(m.shape)
        depths.append(np.where(m, z, 0.0).astype(np.float16))
        masks.append(m)
    return np.stack(rgb_resized), np.stack(depths), np.stack(masks)


def rel_depth_diff(za, ma, zb, mb, layer: int | None = None) -> float:
    """Mean ``|za - zb| / zb`` over pixels valid in both masks."""
    if layer is not None:
        za, ma, zb, mb = za[:, layer], ma[:, layer], zb[:, layer], mb[:, layer]
    both = ma & mb
    a = za[both].astype(np.float32)
    b = zb[both].astype(np.float32)
    return float((np.abs(a - b) / np.maximum(np.abs(b), 1e-6)).mean())


def seed_gap(depth: np.ndarray, mask: np.ndarray) -> float:
    """Mean L0 relative difference between pairs of reference seeds."""
    gaps = [
        rel_depth_diff(depth[i], mask[i], depth[j], mask[j], layer=0)
        for i in range(len(depth))
        for j in range(i + 1, len(depth))
    ]
    return float(np.mean(gaps)) if gaps else float("nan")


def environment() -> dict:
    env = {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}
    try:
        env["wt_commit"] = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        env["wt_commit"] = "unknown (not a git checkout)"
    return env


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", choices=sorted(REF_SUBDIR), default="r91b", help="Model to check.")
    p.add_argument("--ckpt", default=None, help="Checkpoint (default: the released weights from HF).")
    p.add_argument("--ref", default=None, help="Local reference dir (default: download from HF).")
    p.add_argument("--clips", default=None, help="Comma-separated sample names (default: all).")
    p.add_argument(
        "--seeds", default=None, help="Comma-separated seeds (default: all reference seeds)."
    )
    p.add_argument("--out", type=Path, default=Path("check_reproduction_out"))
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit(
            "A CUDA GPU is required (the reference was computed with bf16 autocast on GPU)."
        )
    device = torch.device("cuda")

    ref_root = fetch_reference(args.config, args.ref)
    manifest = json.loads((ref_root / "manifest.json").read_text())
    clips = args.clips.split(",") if args.clips else manifest.get("samples", manifest.get("clips"))
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else manifest["seeds"]
    print(f"[wt] reference: {ref_root} (made with {manifest['made_with']})")

    env = environment()
    print(f"[wt] environment: {env}")
    model, cfg = build_model_and_load_ckpt(args.config, args.ckpt or args.config, device)
    print(f"[wt] inference_kwargs: {cfg['inference_kwargs']}")
    expected = manifest.get("inference_kwargs", {"noise_time_corr": manifest.get("noise_time_corr")})
    for key, value in expected.items():
        if cfg["inference_kwargs"].get(key, 0.0) != value:
            print(
                f"[wt] WARNING: this code samples with {key}="
                f"{cfg['inference_kwargs'].get(key)}, the reference used {value}.  "
                "Update the code (git pull)."
            )

    args.out.mkdir(parents=True, exist_ok=True)
    results, ok = [], True
    for clip in clips:
        ref = np.load(ref_root / clip / "reference.npz")
        rgb, depth, mask = predict(model, cfg, ref_root / clip, seeds, device)
        np.savez_compressed(
            args.out / f"{clip}.npz", seeds=np.array(seeds), rgb=rgb, depth=depth, mask=mask
        )

        rgb_diff = int(np.abs(rgb.astype(np.int16) - ref["rgb"].astype(np.int16)).max())
        gap = seed_gap(ref["depth"], ref["mask"])
        if rgb_diff > 1:
            print(
                f"[wt] WARNING: {clip}: model input differs from ours (max |RGB diff| {rgb_diff}); check preprocessing."
            )
        for i, seed in enumerate(seeds):
            j = list(ref["seeds"]).index(seed)
            rd, rm = ref["depth"][j], ref["mask"][j]
            iou = float((mask[i] & rm).sum() / max((mask[i] | rm).sum(), 1))
            l0 = rel_depth_diff(depth[i], mask[i], rd, rm, layer=0)
            all_layers = rel_depth_diff(depth[i], mask[i], rd, rm)
            tol = PASS_REL_DIFF[args.config]
            passed = l0 < tol and all_layers < tol and iou > 0.999
            ok &= passed
            results.append(
                dict(
                    clip=clip,
                    seed=seed,
                    input_rgb_max_diff=rgb_diff,
                    mask_iou=iou,
                    l0_rel_diff=l0,
                    all_layers_rel_diff=all_layers,
                    seed_gap_l0=gap,
                    passed=passed,
                )
            )
            print(
                f"[wt] {clip:15s} seed {seed}: L0 depth diff {100 * l0:6.3f}%  all layers "
                f"{100 * all_layers:6.3f}%  mask IoU {iou:.4f}  (another seed: {100 * gap:.1f}%)  "
                f"{'PASS' if passed else 'FAIL'}"
            )

    (args.out / "summary.json").write_text(
        json.dumps({"environment": env, "results": results}, indent=1)
    )
    print(f"[wt] predictions + summary written to {args.out}/")
    if ok:
        print("[wt] PASS: your install reproduces the reference outputs.")
    else:
        print(
            "[wt] FAIL: outputs differ from the reference.  Please send us "
            f"{args.out}/summary.json and the full log."
        )


if __name__ == "__main__":
    main()
