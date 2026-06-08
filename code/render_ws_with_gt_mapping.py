#!/usr/bin/env python
# Route A: render the Cosmos-format world_scenario (and hdmap) condition videos with
# render_from_rds_hq.py, AND emit a JSON that maps every real nuScenes GT camera frame
# to its frame index inside the rendered condition mp4 (chunk file + local frame).
#
# Why this is needed: the Cosmos renderer outputs 30 fps condition videos cut into
# 121-frame chunks over a *pose-interpolated* timeline, while nuScenes RGB ground truth
# only exists at the native (~2 Hz) capture instants. To compute metrics you must know,
# for each real GT frame, exactly which generated/condition frame it corresponds to.
# This script writes that correspondence and (optionally) extracts the matching GT JPEGs.
#
# It does NOT change the renderer's behavior; it re-derives the same render_frame_ids +
# chunking the renderer uses (NOT_POST_TRAINING path) so the JSON matches the mp4s.
#
# Usage (from cosmos-drive-dreams-toolkits/):
#   USE_RAY=False CUDA_VISIBLE_DEVICES=0 python render_ws_with_gt_mapping.py \
#       --rds-hq-root   ../../nuscenes_rds_hq_mv \
#       --py123d-root   ../../py123d_data \
#       --nuscenes-root ../../nuscenes_raw \
#       --split nuscenes-mini_train --scene scene-0061 \
#       --output ../../routeA/scene-0061 \
#       --dataset nuscenes --camera front --skip lidar --extract-gt

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import convert_nuscenes_py123d_to_rds_hq as C  # noqa: E402
from utils.wds_utils import get_sample  # noqa: E402

HERE = Path(__file__).resolve().parent


def compute_render_frame_ids(rds_hq_root, clip, camera, settings):
    """Re-derive the EXACT render_frame_ids + chunk layout the renderer uses
    (NOT_POST_TRAINING path), returning (chunks, flat_render_ids).

    chunks: list[list[int]] of pose indices, one list per output mp4 chunk
    flat_render_ids: concatenation (== order of frames across all chunks)
    """
    pose = get_sample(str(Path(rds_hq_root) / "pose" / f"{clip}.tar"))
    key = f"pose.{camera}.npy"
    pk = sorted(int(k.split('.')[0]) for k in pose if k.endswith(key))
    frame_num = len(pk)

    INPUT_POSE_FPS = settings["INPUT_POSE_FPS"]
    nt = settings["NOT_POST_TRAINING"]
    TARGET_RENDER_FPS = nt["TARGET_RENDER_FPS"]
    CHUNK = nt["TARGET_CHUNK_FRAME"]
    OVERLAP = nt["OVERLAP_FRAME"]

    step = INPUT_POSE_FPS // TARGET_RENDER_FPS
    render_frame_ids = list(range(0, frame_num, step))

    chunks = []
    for i in range(0, len(render_frame_ids), CHUNK - OVERLAP):
        if i + CHUNK > len(render_frame_ids):
            break  # renderer drops the incomplete tail chunk
        chunks.append(render_frame_ids[i:i + CHUNK])
    flat = [x for c in chunks for x in c]
    return chunks, flat, frame_num, step


def build_gt_mapping(py123d_root, split, scene, camera, chunks, flat, scale, clip, fps):
    """Map each native GT camera frame -> (global render idx, chunk idx, local frame idx)."""
    ch = C.CAMERA_TO_PY123D[camera]
    cam_tbl = C.load_table(Path(py123d_root) / "logs" / split / scene / f"camera.{ch}.arrow")
    dcol = C.column_or_die(cam_tbl, "data", "cam")
    tcol = C.find_column(cam_tbl, "timestamp_us")
    rel_paths = cam_tbl.column(dcol).to_pylist()
    ts = cam_tbl.column(tcol).to_pylist() if tcol else [None] * len(rel_paths)
    n_native = len(rel_paths)

    CHUNK = len(chunks[0]) if chunks else 0
    # pose index -> position in the flat rendered sequence
    pose_to_global = {pid: gi for gi, pid in enumerate(flat)}

    pairs, dropped = [], []
    for n in range(n_native):
        pose_idx = n * scale  # native frame n lands at pose index n*scale (step assumed 1)
        gi = pose_to_global.get(pose_idx)
        if gi is None:
            dropped.append(n)
            continue
        pairs.append({
            "gt_frame": n,                              # index into the native GT sequence
            "gt_jpeg": rel_paths[n].split("/")[-1],     # nuScenes filename
            "gt_timestamp_us": ts[n],
            "pose_index": pose_idx,                     # index on the 30Hz pose timeline
            "render_global_frame": gi,                  # index if all chunks concatenated
            "chunk": gi // CHUNK,                       # which <clip>_<chunk>.mp4
            "frame_in_chunk": gi % CHUNK,               # frame index inside that mp4
        })
    return {
        "scene": clip, "split": split, "camera": camera,
        "condition_fps": fps,
        "native_gt_fps_note": "nuScenes keyframes ~2Hz; timestamps are exact (not perfectly uniform)",
        "render_timeline": "30Hz pose-interpolated; condition mp4 cut into "
                           f"{CHUNK}-frame chunks (NOT_POST_TRAINING)",
        "scale_native_to_pose": scale,
        "num_native_gt_frames": n_native,
        "num_covered": len(pairs),
        "num_dropped_tail": len(dropped),
        "dropped_gt_frames": dropped,
        "correspondence": pairs,
        "howto_metric": "For each entry, compare the Cosmos-generated frame at "
                        "(chunk, frame_in_chunk) of the world_scenario/hdmap-conditioned "
                        "output against gt_jpeg. Only these covered frames are real GT; "
                        "skip dropped_gt_frames. Do NOT compute metrics on interpolated "
                        "(non-listed) frames.",
    }


def main():
    ap = argparse.ArgumentParser(description="Route A: render condition + GT-frame mapping JSON.")
    ap.add_argument("--rds-hq-root", required=True, type=Path)
    ap.add_argument("--py123d-root", required=True, type=Path)
    ap.add_argument("--nuscenes-root", required=True, type=Path)
    ap.add_argument("--split", default="nuscenes-mini_train")
    ap.add_argument("--scene", required=True)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--dataset", default="nuscenes", help="render config name (config/dataset_<name>.json)")
    ap.add_argument("--camera", default="front")
    ap.add_argument("--camera-type", default="pinhole")
    ap.add_argument("--skip", action="append", default=[], help="render modality to skip (repeatable): hdmap/lidar/world_scenario")
    ap.add_argument("--extract-gt", action="store_true", help="also copy the covered GT jpegs into output/gt_frames/")
    ap.add_argument("--no-render", action="store_true", help="only (re)build the JSON, do not run the renderer")
    args = ap.parse_args()

    out = args.output
    out.mkdir(parents=True, exist_ok=True)

    settings = json.load(open(HERE / "config" / f"dataset_{args.dataset}.json"))
    clip = args.scene
    scale, _ = C.detect_scale(args.split, None, settings["INPUT_POSE_FPS"])

    chunks, flat, frame_num, step = compute_render_frame_ids(args.rds_hq_root, clip, args.camera, settings)
    assert step == 1, f"this mapping assumes render step==1 (got {step}); native->pose uses *scale"
    fps = settings["NOT_POST_TRAINING"]["TARGET_RENDER_FPS"]

    # 1) run the official renderer (writes hdmap/ world_scenario/ under output).
    #    The renderer renders the cameras listed in config['CAMERAS'] (NOT a CLI arg),
    #    so to render a specific --camera we write a temporary per-view config whose
    #    CAMERAS=[that view] and point the renderer at it.
    if not args.no_render:
        view_settings = dict(settings)
        view_settings["CAMERAS"] = [args.camera]
        tmp_dataset = f"{args.dataset}__{args.camera}__tmp"
        tmp_cfg = HERE / "config" / f"dataset_{tmp_dataset}.json"
        tmp_cfg.write_text(json.dumps(view_settings, indent=2))
        try:
            # render_from_rds_hq.py opens config/dataset_<name>.json by RELATIVE path, so it
            # must run with cwd=HERE; absolutize -i/-o so they still resolve from there.
            cmd = [sys.executable, str(HERE / "render_from_rds_hq.py"),
                   "-d", tmp_dataset,
                   "-i", str(Path(args.rds_hq_root).resolve()),
                   "-o", str(out.resolve()),
                   "-c", args.camera_type, "-cj", clip]
            for s in args.skip:
                cmd += ["-s", s]
            env = dict(os.environ, USE_RAY="False")
            print("running (cwd=%s):" % HERE, " ".join(cmd))
            subprocess.run(cmd, check=True, env=env, cwd=str(HERE))
        finally:
            tmp_cfg.unlink(missing_ok=True)

    # 2) build + write the GT correspondence JSON
    mapping = build_gt_mapping(args.py123d_root, args.split, args.scene, args.camera,
                               chunks, flat, scale, clip, fps)
    mapping["chunks"] = [{"chunk": i, "mp4_suffix": f"{clip}_{i}.mp4", "num_frames": len(c)}
                         for i, c in enumerate(chunks)]
    (out / "gt_frame_mapping.json").write_text(json.dumps(mapping, indent=2))
    print(f"wrote {out/'gt_frame_mapping.json'}: "
          f"{mapping['num_covered']}/{mapping['num_native_gt_frames']} GT frames covered, "
          f"dropped tail {mapping['dropped_gt_frames']}")

    # 3) optionally extract the covered GT jpegs (numbered by render_global_frame)
    if args.extract_gt:
        import shutil
        gtdir = out / "gt_frames"; gtdir.mkdir(exist_ok=True)
        ch = C.CAMERA_TO_PY123D[args.camera]
        cam_tbl = C.load_table(args.py123d_root / "logs" / args.split / args.scene / f"camera.{ch}.arrow")
        rel = cam_tbl.column(C.column_or_die(cam_tbl, "data", "cam")).to_pylist()
        for e in mapping["correspondence"]:
            src = args.nuscenes_root / rel[e["gt_frame"]]
            dst = gtdir / f"gt_{e['gt_frame']:03d}__chunk{e['chunk']}_f{e['frame_in_chunk']:03d}.jpg"
            if src.exists():
                shutil.copy(src, dst)
        print(f"extracted {len(mapping['correspondence'])} GT jpegs -> {gtdir}")


if __name__ == "__main__":
    main()
