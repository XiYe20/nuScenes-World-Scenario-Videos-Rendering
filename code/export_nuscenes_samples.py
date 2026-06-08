#!/usr/bin/env python
# Batch-export frame-aligned RGB + HD-map + world_scenario sample folders for one or
# more nuScenes scenes, for visual QA of the RDS-HQ conversion.
#
# For each scene it renders hdmap and world_scenario at the *native camera frame
# indices* (i*scale) so RGB frame i == hdmap/world_scenario frame i (1:1 aligned),
# and writes per-scene videos + side-by-side + overlay + a few stills.
#
# world_scenario needs a GPU (moderngl). Usage (from cosmos-drive-dreams-toolkits/):
#   USE_RAY=False CUDA_VISIBLE_DEVICES=5 python export_nuscenes_samples.py \
#       --py123d-root ../../py123d_data --nuscenes-root ../../nuscenes_raw \
#       --rds-hq-root ../../nuscenes_rds_hq_debug \
#       --output-root ../../nuscenes_samples \
#       --scenes all --modalities hdmap,world_scenario --fps 8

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
    create_bbox_projection, interpolate_bbox, fix_static_objects,
    create_bbox_geometry_objects_for_frame, build_per_vertex_color_map_for_world_scenario,
)
from utils.minimap_utils import (  # noqa: E402
    create_minimap_projection, simplify_minimap,
    prepare_minimap_data_for_world_scenario, create_minimap_geometry_objects_from_data,
    prepare_traffic_light_status_data, create_traffic_light_status_geometry_objects_from_data,
)
from utils.laneline_utils import (  # noqa: E402
    prepare_laneline_type_geometry_data, create_laneline_geometry_objects_from_data,
)
from utils.camera.pinhole import PinholeCamera  # noqa: E402
from utils.graphics_utils import render_geometries  # noqa: E402
import convert_nuscenes_py123d_to_rds_hq as C  # noqa: E402

CAM = "pcam_f0"


def write_mp4(path, frames, fps):
    w = imageio.get_writer(str(path), fps=fps, codec="libx264", macro_block_size=None,
                           ffmpeg_params=["-crf", "18", "-preset", "slow", "-pix_fmt", "yuv420p"])
    for f in frames:
        w.append_data(f)
    w.close()


def tar_for(rds, folder, clip, split):
    """Resolve a stream tar, tolerating both bare and split-prefixed clip ids."""
    p = rds / folder / f"{clip}.tar"
    if p.exists():
        return p, clip
    p2 = rds / folder / f"{split}_{clip}.tar"
    if p2.exists():
        return p2, f"{split}_{clip}"
    return None, None


def load_rgb(scene_dir, nuscenes_root, resize):
    cam_tbl = C.load_table(scene_dir / f"camera.{CAM}.arrow")
    dcol = C.column_or_die(cam_tbl, "data", f"camera.{CAM}.arrow")
    paths = cam_tbl.column(dcol).to_pylist()
    frames = []
    for p in paths:
        img = cv2.imread(str(nuscenes_root / p))
        if img is None:
            raise FileNotFoundError(nuscenes_root / p)
        frames.append(cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), resize, interpolation=cv2.INTER_AREA))
    return np.stack(frames, axis=0)


def build_camera(rds, clip, split, resize):
    tar, _ = tar_for(rds, "pinhole_intrinsic", clip, split)
    intr = get_sample(str(tar))
    ikey = [k for k in intr if k.endswith("pinhole_intrinsic.front.npy")][0]
    cam = PinholeCamera.from_numpy(intr[ikey], device="cpu")
    cam.rescale(resize[1] / cam.height, resize[0] / cam.width)
    return cam


def load_pose(rds, clip, split):
    tar, _ = tar_for(rds, "pose", clip, split)
    pose = get_sample(str(tar))
    pd = {k: v for k, v in pose.items() if "pose.front.npy" in k}
    return np.stack([pd[k] for k in sorted(pd.keys())])


def render_hdmap(rds, clip, split, cam, pose_all, render_frame_ids):
    hdmap = np.zeros((len(render_frame_ids), cam.height, cam.width, 3), dtype=np.uint8)
    for mt in ("lanelines", "road_boundaries", "crosswalks"):
        tar, _ = tar_for(rds, f"3d_{mt}", clip, split)
        data, name = simplify_minimap(str(tar))
        hdmap = np.maximum(hdmap, create_minimap_projection(name, data, pose_all[render_frame_ids], cam))
    obj_tar, _ = tar_for(rds, "all_object_info", clip, split)
    obj = interpolate_bbox(fix_static_objects(get_sample(str(obj_tar))), render_frame_ids)
    hdmap = np.maximum(hdmap, create_bbox_projection(obj, pose_all, render_frame_ids, cam))
    return hdmap


def render_world_scenario(rds, clip, split, cam, pose_all, render_frame_ids):
    minimap_types = [m for m in ("road_boundaries", "crosswalks")]  # lanelines rendered separately
    minimap_wds = [str(tar_for(rds, f"3d_{m}", clip, split)[0]) for m in minimap_types]
    name_to_data, minimap_to_rgb = prepare_minimap_data_for_world_scenario(minimap_wds)
    processed_lanelines = prepare_laneline_type_geometry_data(str(tar_for(rds, "3d_lanelines", clip, split)[0]))
    tl_pos, tl_status, tl_rgb = prepare_traffic_light_status_data(
        str(rds / "3d_traffic_lights" / f"{clip}.tar"),
        str(rds / "3d_traffic_lights_status" / f"{clip}.tar"))
    bbox_color_map = build_per_vertex_color_map_for_world_scenario()
    obj_tar, _ = tar_for(rds, "all_object_info", clip, split)
    obj = interpolate_bbox(fix_static_objects(get_sample(str(obj_tar))), render_frame_ids)
    cam_pose_init = pose_all[0]
    frames = []
    for frame_id in render_frame_ids:
        cpose = pose_all[frame_id]
        geoms = []
        geoms.extend(create_minimap_geometry_objects_from_data(
            name_to_data, cpose, cam, minimap_to_rgb, camera_pose_init=cam_pose_init))
        geoms.extend(create_laneline_geometry_objects_from_data(
            processed_lanelines, cpose, cam, camera_pose_init=cam_pose_init))
        geoms.extend(create_traffic_light_status_geometry_objects_from_data(
            tl_pos, tl_status, frame_id, cpose, cam, tl_rgb))
        geoms.extend(create_bbox_geometry_objects_for_frame(
            obj[f"{frame_id:06d}.all_object_info.json"], cpose, cam,
            fill_face='all', fill_face_style='solid',
            object_type_to_per_vertex_color=bbox_color_map, line_width=4, edge_color=[200, 200, 200]))
        frames.append(render_geometries(geoms, cam.height, cam.width, depth_max=200, depth_gradient=True))
    return np.stack(frames, axis=0).astype(np.uint8)


def export_scene(scene_dir, split, clip, rds, nuscenes_root, out_root, modalities, fps, scale, resize):
    out = out_root / f"{clip}"
    out.mkdir(parents=True, exist_ok=True)
    rgb = load_rgb(scene_dir, nuscenes_root, resize)
    n_src = rgb.shape[0]
    render_frame_ids = [i * scale for i in range(n_src)]
    cam = build_camera(rds, clip, split, resize)
    pose_all = load_pose(rds, clip, split)

    write_mp4(out / "rgb.mp4", rgb, fps)
    fdir = out / "frames"; fdir.mkdir(exist_ok=True)
    stills = sorted(set([0, n_src // 2, n_src - 1]))
    for fi in stills:
        imageio.imwrite(fdir / f"rgb_{fi:03d}.png", rgb[fi])

    produced = {"rgb.mp4": "raw front-camera video"}
    for mod in modalities:
        if mod == "hdmap":
            cond = render_hdmap(rds, clip, split, cam, pose_all, render_frame_ids)
        elif mod == "world_scenario":
            cond = render_world_scenario(rds, clip, split, cam, pose_all, render_frame_ids)
        else:
            continue
        assert cond.shape[0] == n_src
        write_mp4(out / f"{mod}.mp4", cond, fps)
        write_mp4(out / f"rgb_{mod}_sidebyside.mp4", np.concatenate([rgb, cond], axis=2), fps)
        mask = (cond.max(axis=-1, keepdims=True) > 20)
        overlay = np.where(mask, (0.5 * rgb + 0.5 * cond).astype(np.uint8), rgb)
        write_mp4(out / f"rgb_{mod}_overlay.mp4", overlay, fps)
        for fi in stills:
            imageio.imwrite(fdir / f"{mod}_{fi:03d}.png", cond[fi])
            imageio.imwrite(fdir / f"{mod}_overlay_{fi:03d}.png", overlay[fi])
        produced[f"{mod}.mp4"] = f"{mod} control video"
        produced[f"rgb_{mod}_sidebyside.mp4"] = f"rgb | {mod}"
        produced[f"rgb_{mod}_overlay.mp4"] = f"{mod} over rgb"

    (out / "README.json").write_text(json.dumps({
        "scene": clip, "split": split, "camera": "CAM_FRONT (pcam_f0)",
        "num_frames": int(n_src), "playback_fps": fps, "resolution_wh": list(resize),
        "alignment": "frame i is identical across rgb / hdmap / world_scenario (native camera cadence)",
        "files": produced,
    }, indent=2))
    return n_src


def main():
    ap = argparse.ArgumentParser(description="Batch-export aligned RGB+hdmap+world_scenario samples.")
    ap.add_argument("--py123d-root", required=True, type=Path)
    ap.add_argument("--nuscenes-root", required=True, type=Path)
    ap.add_argument("--rds-hq-root", required=True, type=Path)
    ap.add_argument("--output-root", required=True, type=Path)
    ap.add_argument("--splits", default="nuscenes-mini_train,nuscenes-mini_val")
    ap.add_argument("--scenes", default="all", help="'all' or comma-separated scene names")
    ap.add_argument("--modalities", default="hdmap,world_scenario")
    ap.add_argument("--fps", default=8, type=int)
    ap.add_argument("--target-fps", default=30, type=int)
    ap.add_argument("--resolution", default="1280x704")
    args = ap.parse_args()

    rw, rh = (int(x) for x in args.resolution.lower().split("x"))
    resize = (rw, rh)
    modalities = [m.strip() for m in args.modalities.split(",") if m.strip()]
    want = None if args.scenes.strip() == "all" else set(s.strip() for s in args.scenes.split(","))

    done = []
    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        split_dir = args.py123d_root / "logs" / split
        if not split_dir.is_dir():
            continue
        scale, _ = C.detect_scale(split, None, args.target_fps)
        for scene_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            clip = scene_dir.name
            if want is not None and clip not in want:
                continue
            # only export if this scene was converted
            if tar_for(args.rds_hq_root, "pose", clip, split)[0] is None:
                print(f"[skip] {split}/{clip}: no pose tar (not converted)")
                continue
            try:
                n = export_scene(scene_dir, split, clip, args.rds_hq_root, args.nuscenes_root,
                                 args.output_root, modalities, args.fps, scale, resize)
                print(f"[ok] {split}/{clip}: {n} frames -> {args.output_root / clip}")
                done.append(clip)
            except Exception as e:  # noqa: BLE001
                import traceback
                print(f"[FAIL] {split}/{clip}: {e}")
                traceback.print_exc()
    print(f"Exported {len(done)} scene(s): {done}")


if __name__ == "__main__":
    main()
