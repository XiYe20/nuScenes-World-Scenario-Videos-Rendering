#!/usr/bin/env python
# Export a multi-view (6-camera surround) world_scenario video for ONE nuScenes
# scene, to inspect cross-view consistency. For each of the 6 cameras it renders
# world_scenario at the native camera frame indices (so all views share the same
# timestamps), then tiles them into the nuScenes surround layout:
#
#     [ front_left | front | front_right ]
#     [ back_left  | back  | back_right  ]
#
# It writes per-camera world_scenario.mp4, the tiled world_scenario_surround.mp4,
# the same tiling for RGB, and an RGB|world_scenario surround overlay.
#
# GPU (moderngl) required. Usage (from cosmos-drive-dreams-toolkits/):
#   USE_RAY=False CUDA_VISIBLE_DEVICES=5 python export_nuscenes_multiview.py \
#       --py123d-root ../../py123d_data --nuscenes-root ../../nuscenes_raw \
#       --rds-hq-root ../../nuscenes_rds_hq_mv \
#       --split nuscenes-mini_train --scene scene-0061 \
#       --output ../../nuscenes_samples_mv/scene-0061 --fps 8

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import cv2
import imageio.v2 as imageio

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.wds_utils import get_sample  # noqa: E402
from utils.bbox_utils import (  # noqa: E402
    interpolate_bbox, fix_static_objects,
    create_bbox_geometry_objects_for_frame, build_per_vertex_color_map_for_world_scenario,
)
from utils.minimap_utils import (  # noqa: E402
    prepare_minimap_data_for_world_scenario, create_minimap_geometry_objects_from_data,
    prepare_traffic_light_status_data, create_traffic_light_status_geometry_objects_from_data,
)
from utils.laneline_utils import (  # noqa: E402
    prepare_laneline_type_geometry_data, create_laneline_geometry_objects_from_data,
)
from utils.camera.pinhole import PinholeCamera  # noqa: E402
from utils.graphics_utils import render_geometries  # noqa: E402
import convert_nuscenes_py123d_to_rds_hq as C  # noqa: E402

# cosmos camera name -> py123d channel (must match the converter)
CAM_TO_CH = C.CAMERA_TO_PY123D
# nuScenes surround tile layout (rows of cosmos camera names)
SURROUND_LAYOUT = [
    ["front_left", "front", "front_right"],
    ["back_left", "back", "back_right"],
]


def write_mp4(path, frames, fps):
    w = imageio.get_writer(str(path), fps=fps, codec="libx264", macro_block_size=None,
                           ffmpeg_params=["-crf", "18", "-preset", "slow", "-pix_fmt", "yuv420p"])
    for f in frames:
        w.append_data(f)
    w.close()


def load_rgb(scene_dir, nuscenes_root, ch, resize):
    t = C.load_table(scene_dir / f"camera.{ch}.arrow")
    dcol = C.column_or_die(t, "data", f"camera.{ch}.arrow")
    paths = t.column(dcol).to_pylist()
    frames = []
    for p in paths:
        img = cv2.imread(str(nuscenes_root / p))
        frames.append(cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), resize, interpolation=cv2.INTER_AREA))
    return np.stack(frames, axis=0)


def camera_model(intr, cam, resize):
    ikey = f"pinhole_intrinsic.{cam}.npy"
    m = PinholeCamera.from_numpy(intr[ikey], device="cpu")
    m.rescale(resize[1] / m.height, resize[0] / m.width)
    return m


def render_world_scenario(rds, clip, cam, intr, pose_all_cam, render_frame_ids, obj, statics):
    cam_model = camera_model(intr, cam, statics["resize"])
    name_to_data, minimap_to_rgb = statics["minimap"]
    processed_lanelines = statics["lanelines"]
    tl_pos, tl_status, tl_rgb = statics["tl"]
    bbox_color_map = statics["bbox_color_map"]
    cam_pose_init = pose_all_cam[0]
    frames = []
    for frame_id in render_frame_ids:
        cpose = pose_all_cam[frame_id]
        geoms = []
        geoms.extend(create_minimap_geometry_objects_from_data(
            name_to_data, cpose, cam_model, minimap_to_rgb, camera_pose_init=cam_pose_init))
        geoms.extend(create_laneline_geometry_objects_from_data(
            processed_lanelines, cpose, cam_model, camera_pose_init=cam_pose_init))
        geoms.extend(create_traffic_light_status_geometry_objects_from_data(
            tl_pos, tl_status, frame_id, cpose, cam_model, tl_rgb))
        geoms.extend(create_bbox_geometry_objects_for_frame(
            obj[f"{frame_id:06d}.all_object_info.json"], cpose, cam_model,
            fill_face='all', fill_face_style='solid',
            object_type_to_per_vertex_color=bbox_color_map, line_width=4, edge_color=[200, 200, 200]))
        frames.append(render_geometries(geoms, cam_model.height, cam_model.width, depth_max=200, depth_gradient=True))
    return np.stack(frames, axis=0).astype(np.uint8)


def tile_surround(per_cam, resize):
    """per_cam: dict cam->(T,H,W,3). Returns (T, 2H, 3W, 3) in SURROUND_LAYOUT order."""
    w, h = resize
    T = next(iter(per_cam.values())).shape[0]
    rows = []
    for row in SURROUND_LAYOUT:
        cols = [per_cam[c] for c in row]
        rows.append(np.concatenate(cols, axis=2))  # along width
    grid = np.concatenate(rows, axis=1)  # along height
    return grid


def label_tiles(grid_frame, resize):
    """Draw camera-name labels on a single tiled frame (in-place copy)."""
    w, h = resize
    out = grid_frame.copy()
    for r, row in enumerate(SURROUND_LAYOUT):
        for c, cam in enumerate(row):
            x, y = c * w + 8, r * h + 26
            cv2.putText(out, cam, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser(description="Export multi-view (6-cam surround) world_scenario for one scene.")
    ap.add_argument("--py123d-root", required=True, type=Path)
    ap.add_argument("--nuscenes-root", required=True, type=Path)
    ap.add_argument("--rds-hq-root", required=True, type=Path)
    ap.add_argument("--split", default="nuscenes-mini_train")
    ap.add_argument("--scene", required=True)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--fps", default=8, type=int)
    ap.add_argument("--target-fps", default=30, type=int)
    ap.add_argument("--resolution", default="1280x720", help="per-camera WxH (nuScenes is 16:9; "
                    "the 6-cam surround grid is 3x this wide and 2x this tall)")
    ap.add_argument("--cameras", default="front,front_left,front_right,back,back_left,back_right")
    args = ap.parse_args()

    rw, rh = (int(x) for x in args.resolution.lower().split("x"))
    resize = (rw, rh)
    cams = [c.strip() for c in args.cameras.split(",") if c.strip()]
    scale, _ = C.detect_scale(args.split, None, args.target_fps)
    clip = args.scene
    rds = args.rds_hq_root
    scene_dir = args.py123d_root / "logs" / args.split / args.scene
    out = args.output
    out.mkdir(parents=True, exist_ok=True)

    intr = get_sample(str(rds / "pinhole_intrinsic" / f"{clip}.tar"))
    pose = get_sample(str(rds / "pose" / f"{clip}.tar"))

    # static world_scenario data shared across cameras/frames
    minimap_wds = [str(rds / f"3d_{m}" / f"{clip}.tar") for m in ("road_boundaries", "crosswalks")]
    statics = {
        "resize": resize,
        "minimap": prepare_minimap_data_for_world_scenario(minimap_wds),
        "lanelines": prepare_laneline_type_geometry_data(str(rds / "3d_lanelines" / f"{clip}.tar")),
        "tl": prepare_traffic_light_status_data(
            str(rds / "3d_traffic_lights" / f"{clip}.tar"),
            str(rds / "3d_traffic_lights_status" / f"{clip}.tar")),
        "bbox_color_map": build_per_vertex_color_map_for_world_scenario(),
    }

    # frame count from the front camera
    n_src = C.load_table(scene_dir / f"camera.{CAM_TO_CH['front']}.arrow").num_rows
    render_frame_ids = [i * scale for i in range(n_src)]

    obj_raw = get_sample(str(rds / "all_object_info" / f"{clip}.tar"))
    obj = interpolate_bbox(fix_static_objects(obj_raw), render_frame_ids)

    rgb_per_cam, ws_per_cam = {}, {}
    for cam in cams:
        ch = CAM_TO_CH[cam]
        rgb_per_cam[cam] = load_rgb(scene_dir, args.nuscenes_root, ch, resize)
        pose_cam = {k: v for k, v in pose.items() if f".pose.{cam}.npy" in k}
        pose_all_cam = np.stack([pose_cam[k] for k in sorted(pose_cam.keys())])
        ws_per_cam[cam] = render_world_scenario(rds, clip, cam, intr, pose_all_cam, render_frame_ids, obj, statics)
        write_mp4(out / f"world_scenario_{cam}.mp4", ws_per_cam[cam], args.fps)
        print(f"  rendered {cam}: {ws_per_cam[cam].shape}")

    # surround tiles
    rgb_grid = tile_surround(rgb_per_cam, resize)
    ws_grid = tile_surround(ws_per_cam, resize)
    # label the tiles
    rgb_grid_lab = np.stack([label_tiles(f, resize) for f in rgb_grid])
    ws_grid_lab = np.stack([label_tiles(f, resize) for f in ws_grid])
    write_mp4(out / "rgb_surround.mp4", rgb_grid_lab, args.fps)
    write_mp4(out / "world_scenario_surround.mp4", ws_grid_lab, args.fps)
    # overlay surround
    mask = (ws_grid.max(axis=-1, keepdims=True) > 20)
    overlay = np.where(mask, (0.5 * rgb_grid + 0.5 * ws_grid).astype(np.uint8), rgb_grid)
    overlay_lab = np.stack([label_tiles(f, resize) for f in overlay])
    write_mp4(out / "rgb_world_scenario_surround_overlay.mp4", overlay_lab, args.fps)

    # a few aligned surround stills
    fdir = out / "frames"; fdir.mkdir(exist_ok=True)
    for fi in sorted(set([0, n_src // 2, n_src - 1])):
        imageio.imwrite(fdir / f"world_scenario_surround_{fi:03d}.png", ws_grid_lab[fi])
        imageio.imwrite(fdir / f"overlay_surround_{fi:03d}.png", overlay_lab[fi])

    (out / "README.json").write_text(json.dumps({
        "scene": clip, "split": args.split, "cameras": cams,
        "layout": SURROUND_LAYOUT, "num_frames": int(n_src),
        "tile_resolution_wh": list(resize), "playback_fps": args.fps,
        "note": "All 6 views are rendered at the SAME native camera frame indices, so a "
                "given object appears consistently across overlapping views — use the "
                "surround/overlay videos to check cross-view stability.",
    }, indent=2))
    print(f"WROTE {out}")


if __name__ == "__main__":
    main()
