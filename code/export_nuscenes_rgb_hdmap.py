#!/usr/bin/env python
# Export a frame-aligned (RGB, HD-map) pair for one nuScenes scene into a single
# folder, for quick visual sanity-checking of the RDS-HQ conversion.
#
# Unlike `render_from_rds_hq.py` (which renders interpolated 30 Hz chunks for
# Cosmos), this renders the HD-map at *exactly the native camera frame indices*,
# so RGB frame i and HD-map frame i are 1:1 aligned. It writes:
#     rgb.mp4, hdmap.mp4, rgb_hdmap_sidebyside.mp4, rgb_hdmap_overlay.mp4,
#     frames/ (a few aligned stills) and README.json
#
# Usage (from cosmos-drive-dreams-toolkits/):
#   python export_nuscenes_rgb_hdmap.py \
#       --py123d-root ../../py123d_data --nuscenes-root ../../nuscenes_raw \
#       --rds-hq-root ../../nuscenes_rds_hq_debug \
#       --split nuscenes-mini_train --scene scene-0061 \
#       --output ../../scene-0061_rgb_hdmap --fps 8

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import cv2
import imageio.v2 as imageio

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.wds_utils import get_sample  # noqa: E402
from utils.bbox_utils import create_bbox_projection, interpolate_bbox, fix_static_objects  # noqa: E402
from utils.minimap_utils import create_minimap_projection, simplify_minimap  # noqa: E402
from utils.camera.pinhole import PinholeCamera  # noqa: E402
import convert_nuscenes_py123d_to_rds_hq as C  # noqa: E402

CAM = "pcam_f0"  # front camera channel


def write_mp4(path, frames, fps):
    w = imageio.get_writer(
        str(path), fps=fps, codec="libx264", macro_block_size=None,
        ffmpeg_params=["-crf", "18", "-preset", "slow", "-pix_fmt", "yuv420p"],
    )
    for f in frames:
        w.append_data(f)
    w.close()


def main():
    ap = argparse.ArgumentParser(description="Export aligned RGB + HD-map for one nuScenes scene.")
    ap.add_argument("--py123d-root", required=True, type=Path)
    ap.add_argument("--nuscenes-root", required=True, type=Path)
    ap.add_argument("--rds-hq-root", required=True, type=Path,
                    help="output of convert_nuscenes_py123d_to_rds_hq.py (must contain pose/, etc.)")
    ap.add_argument("--split", default="nuscenes-mini_train")
    ap.add_argument("--scene", required=True, help="e.g. scene-0061")
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--fps", default=8, type=int, help="playback fps of the exported videos")
    ap.add_argument("--source-fps", default=None, type=int,
                    help="py123d source FPS (auto: 10 for *interpolated* splits else 2)")
    ap.add_argument("--target-fps", default=30, type=int, help="must match the converter's --target-fps")
    ap.add_argument("--resolution", default="1280x704", help="WxH of the output frames")
    args = ap.parse_args()

    scale, _ = C.detect_scale(args.split, args.source_fps, args.target_fps)
    rw, rh = (int(x) for x in args.resolution.lower().split("x"))
    resize = (rw, rh)
    clip = args.scene
    # multi-split convert prefixes the clip id; single-scene export assumes the bare scene id,
    # but fall back to the prefixed form if needed.
    rds = args.rds_hq_root

    scene_dir = args.py123d_root / "logs" / args.split / args.scene
    out = args.output
    out.mkdir(parents=True, exist_ok=True)

    # ---- RGB frames (native camera jpegs) ----
    cam_tbl = C.load_table(scene_dir / f"camera.{CAM}.arrow")
    dcol = C.column_or_die(cam_tbl, "data", f"camera.{CAM}.arrow")
    rgb_paths = cam_tbl.column(dcol).to_pylist()
    n_src = len(rgb_paths)
    rgb_frames = []
    for p in rgb_paths:
        img = cv2.imread(str(args.nuscenes_root / p))
        if img is None:
            raise FileNotFoundError(f"RGB frame not found: {args.nuscenes_root / p}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, resize, interpolation=cv2.INTER_AREA)
        rgb_frames.append(img)
    rgb_frames = np.stack(rgb_frames, axis=0)

    # ---- hdmap at the native frame indices (i*scale) ----
    render_frame_ids = [i * scale for i in range(n_src)]

    def sample(folder):
        tar = rds / folder / f"{clip}.tar"
        if not tar.exists():
            tar = rds / folder / f"{args.split}_{clip}.tar"
        return get_sample(str(tar))

    pose_data = sample("pose")
    pd = {k: v for k, v in pose_data.items() if "pose.front.npy" in k}
    pose_all = np.stack([pd[k] for k in sorted(pd.keys())])

    intr = sample("pinhole_intrinsic")
    ikey = [k for k in intr if k.endswith("pinhole_intrinsic.front.npy")][0]
    cam = PinholeCamera.from_numpy(intr[ikey], device="cpu")
    cam.rescale(resize[1] / cam.height, resize[0] / cam.width)

    obj = sample("all_object_info")
    obj = fix_static_objects(obj)
    obj = interpolate_bbox(obj, render_frame_ids)

    hdmap = np.zeros((len(render_frame_ids), cam.height, cam.width, 3), dtype=np.uint8)
    for mt in ("lanelines", "road_boundaries", "crosswalks"):
        data, name = simplify_minimap(str(rds / f"3d_{mt}" / f"{clip}.tar")
                                      if (rds / f"3d_{mt}" / f"{clip}.tar").exists()
                                      else str(rds / f"3d_{mt}" / f"{args.split}_{clip}.tar"))
        hdmap = np.maximum(hdmap, create_minimap_projection(name, data, pose_all[render_frame_ids], cam))
    hdmap = np.maximum(hdmap, create_bbox_projection(obj, pose_all, render_frame_ids, cam))

    assert hdmap.shape[0] == rgb_frames.shape[0] == n_src

    write_mp4(out / "rgb.mp4", rgb_frames, args.fps)
    write_mp4(out / "hdmap.mp4", hdmap, args.fps)
    write_mp4(out / "rgb_hdmap_sidebyside.mp4", np.concatenate([rgb_frames, hdmap], axis=2), args.fps)
    mask = (hdmap.max(axis=-1, keepdims=True) > 20)
    overlay = np.where(mask, (0.5 * rgb_frames + 0.5 * hdmap).astype(np.uint8), rgb_frames)
    write_mp4(out / "rgb_hdmap_overlay.mp4", overlay, args.fps)

    fdir = out / "frames"
    fdir.mkdir(exist_ok=True)
    for fi in sorted(set([0, n_src // 2, n_src - 1])):
        imageio.imwrite(fdir / f"rgb_{fi:03d}.png", rgb_frames[fi])
        imageio.imwrite(fdir / f"hdmap_{fi:03d}.png", hdmap[fi])
        imageio.imwrite(fdir / f"overlay_{fi:03d}.png", overlay[fi])

    (out / "README.json").write_text(json.dumps({
        "scene": clip, "split": args.split, "camera": "CAM_FRONT (pcam_f0)",
        "num_frames": int(n_src), "playback_fps": args.fps, "resolution_wh": list(resize),
        "alignment": "rgb.mp4 frame i == hdmap.mp4 frame i (native camera cadence)",
    }, indent=2))
    print(f"Wrote {n_src} aligned frames to {out}")


if __name__ == "__main__":
    main()
