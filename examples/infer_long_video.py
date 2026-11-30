"""Run the dynamic model on a video longer than one training clip.

Usage
-----

.. code-block:: bash

    python examples/infer_long_video.py \
        --image_dir path/to/rgba_frames/ \
        --ckpt      r91b \
        --out       /tmp/wt_long.rrd \
        --npz       /tmp/wt_long_geometry.npz

The frames (RGBA; the alpha channel is the object mask) are covered by
overlapping windows of the config's ``clip_length`` (24 for ``r91b``, stride
``--stride 16``) that share one crop and, per frame, one initial noise.  The
windows are stitched into one sequence: per-window scale alignment on the
overlaps, an optional per-frame ray-gauge fix that gives every frame the
camera of frame 0 (``--no-ray-gauge`` to skip) and the released edge-flyer
cleanup of the masks (``--no-cleanup``).  See :mod:`wt.long_video`.

``--npz`` writes ``xyz [N, L, H, W, 3]`` (camera coordinates of each frame, 0
where ``mask`` is False), ``mask [N, L, H, W]``, ``rgb [N, H, W, 3]`` (the
model input), ``K [N, 3, 3]``, ``timestamps [N]`` (seconds, from ``--fps``),
``frame_names`` and the stitching metadata (``window_starts``,
``owner_window``, ``window_scale``).  The ``.rrd`` shows the stitched
sequence on the ``frame`` timeline.  One seed is run (``--seed``, default 42).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from wt.checkpoint import DEFAULT_CONFIGS, build_model_and_load_ckpt
from wt.cli import add_common_args, resolve_bg_color
from wt.data import load_video_clip, preprocess_clip_for_model
from wt.long_video import WINDOW_STRIDE, infer_long_video
from wt.viz import init_recording_video, log_video_clip_prediction, save_rrd


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--image_dir", required=True, type=Path, help="Directory of RGBA frames.")
    p.add_argument("--npz", type=Path, default=None, help="Also save the stitched geometry here.")
    p.add_argument("--fps", type=float, default=24.0, help="Frame rate for the saved timestamps.")
    p.add_argument("--stride", type=int, default=WINDOW_STRIDE, help="Window stride in frames.")
    p.add_argument("--no-ray-gauge", action="store_true", help="Keep each frame's own predicted rays.")
    p.add_argument("--no-cleanup", action="store_true", help="Skip the edge-flyer mask cleanup.")
    add_common_args(p, default_out="infer_long_video.rrd", default_config=DEFAULT_CONFIGS["dynamic"])
    args = p.parse_args()
    if args.num_seeds not in (None, 1):
        raise SystemExit("infer_long_video.py runs a single seed; use --seed N.")
    seed = 42 if args.seed is None else args.seed
    if not torch.cuda.is_available():
        raise SystemExit("A CUDA GPU is required.")

    model, cfg = build_model_and_load_ckpt(args.config, args.ckpt, torch.device("cuda"))
    if cfg.get("clip_length") is None:
        raise SystemExit(f"--config {args.config} is not a video config.")

    frame_names, rgba_list = load_video_clip(args.image_dir, auto_alpha=not args.no_auto_alpha)
    print(f"[wt] loaded {len(rgba_list)} frame(s) from {args.image_dir}")
    rgb_clip, mask_clip, _, rgb_resized = preprocess_clip_for_model(
        rgba_list,
        image_size=cfg["image_size"],
        num_layers=cfg["model_kwargs"]["num_layers"],
        alpha_erode_px=args.alpha_erode,
        center_crop=not args.no_center_crop,
        max_object_ratio=args.crop_ratio,
        bg_color=resolve_bg_color(args, cfg),
    )
    out = infer_long_video(
        model,
        cfg,
        rgb_clip,
        mask_clip,
        seed=seed,
        stride=args.stride,
        cleanup=not args.no_cleanup,
        ray_gauge=not args.no_ray_gauge,
    )

    if args.npz is not None:
        args.npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.npz,
            rgb=np.stack(rgb_resized),
            timestamps=np.arange(len(rgb_resized)) / args.fps,
            frame_names=np.asarray(frame_names),
            seed=seed,
            **out,
        )
        print(f"[wt] wrote {args.npz}")

    rec = init_recording_video(application_id=f"wt.{args.config}.long_video")
    log_video_clip_prediction(
        rgb_clip=rgb_resized,
        xyz_clip=out["xyz"],
        mask_clip=out["mask"],
        intrinsics=out["K"][0].astype(np.float32),
        frame_names=frame_names,
        name=args.image_dir.name,
        recording=rec,
    )
    rrd_path = save_rrd(rec, args.out)
    print(f"[wt] wrote {rrd_path}")
    print(f"     view with: rerun {rrd_path}")


if __name__ == "__main__":
    main()
