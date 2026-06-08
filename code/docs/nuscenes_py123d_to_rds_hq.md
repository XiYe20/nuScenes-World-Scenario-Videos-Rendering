# nuScenes (py123d) → RDS-HQ → Cosmos control videos

`convert_nuscenes_py123d_to_rds_hq.py` converts py123d-processed nuScenes data
into the RDS-HQ-like WebDataset layout that `render_from_rds_hq.py` consumes, so
you can render Cosmos-compatible HD-map / bbox / LiDAR control videos for
nuScenes the same way you do for Waymo.

## Environment

Both the converter and the renderer need a Python env with: `pyarrow`, `msgpack`,
`scipy`, `numpy`, `webdataset`, `termcolor`, `tqdm` (converter) plus `torch`
(+CUDA), `decord`, `opencv`, `imageio`, `shapely`, `trimesh`, `pyproj`,
`pymap3d`, `python-pycg`, `moderngl`, `ray` (renderer). On this machine the
`cosmos-predict1` conda env has all of these:

```bash
PY=~/miniconda3/envs/cosmos-predict1/bin/python
```

(`py123d` itself is NOT required at convert time — the converter hardcodes the
verified `NuScenesBoxDetectionLabel` table and only imports py123d opportunistically.)

## 1. Convert

From `Cosmos-Drive-Dreams/cosmos-drive-dreams-toolkits`:

```bash
$PY convert_nuscenes_py123d_to_rds_hq.py \
  --py123d-root ../../py123d_data \
  --nuscenes-root ../../nuscenes_raw \
  --output-root  ../../nuscenes_rds_hq \
  --splits nuscenes-interpolated-mini_train,nuscenes-interpolated-mini_val \
  --cameras front \
  --target-fps 30 \
  --include-lidar          # or --no-lidar (default)
```

- `--source-fps` is auto-detected from the split name: `10` for `*interpolated*`
  splits, `2` for native nuScenes (`nuscenes-mini_*`). Native 2 Hz splits work but
  print a recommendation to use the interpolated 10 Hz splits for smoother video.
- `--max-scenes N` limits scenes per split (debugging). `--overwrite` re-converts.
- Multiple `--splits` → clip ids are prefixed with the split name to avoid
  collisions (`nuscenes-mini_train_scene-0796`).

Output (one tar per clip):

```
pinhole_intrinsic/  pose/  vehicle_pose/  all_object_info/
3d_lanelines/  3d_road_boundaries/  3d_crosswalks/   [ lidar_raw/ ]
```

## 2. Render

```bash
USE_RAY=False CUDA_VISIBLE_DEVICES=<gpu> $PY render_from_rds_hq.py \
  -d nuscenes \
  -i ../../nuscenes_rds_hq \
  -o ../../nuscenes_cosmos_render \
  -c pinhole \
  -s lidar -s world_scenario        # render hdmap only
```

Outputs `hdmap/pinhole_front/<clip>_0.mp4`. Drop `-s lidar` (keep
`-s world_scenario`) to also render `lidar/pinhole_front/<clip>_0.mp4`.

- Use `-c pinhole` (nuScenes cameras are pinhole). `world_scenario` is skipped on
  purpose — nuScenes/py123d does not provide the traffic-light status format it
  needs.
- If Ray fails on long Unix socket paths, keep `USE_RAY=False`.

### LiDAR FPS must match the source

The LiDAR renderer looks up lidar frames at a stride of
`INPUT_POSE_FPS // INPUT_LIDAR_FPS`, and lidar tars are written at the source
cadence (`i * 30/source_fps`). So `INPUT_LIDAR_FPS` in the config must equal the
source FPS:

| split | source FPS | lidar stride | config |
|---|---|---|---|
| `nuscenes-interpolated-mini_*` (recommended) | 10 Hz | 3 | `dataset_nuscenes.json` (`INPUT_LIDAR_FPS: 10`) |
| `nuscenes-mini_*` (native 2 Hz) | 2 Hz | 15 | `dataset_nuscenes_lidar2hz.json` (`INPUT_LIDAR_FPS: 2`) |

With the wrong value the lidar render raises `KeyError: '000003.lidar_raw.npz'`.
HD-map rendering is unaffected (it uses the dense per-frame poses, not the lidar
cadence), so `dataset_nuscenes.json` is correct for hdmap on any split.

## Conversion details / conventions

| stream | source | notes |
|---|---|---|
| intrinsics | `camera.*.arrow` msgpack meta `intrinsics=[fx,fy,cx,cy,skew]` | written as `[fx,fy,cx,cy,w,h]` |
| camera pose | `camera_to_global_se3` (PoseSE3 `[x,y,z,qw,qx,qy,qz]`) | py123d is already OpenCV/`pZmYpX`, so **no axis flip** (unlike Waymo) |
| vehicle pose | `ego_state_se3.imu_se3` | ego→world 4×4 |
| poses | densified source-FPS → 30 Hz | linear translation + SLERP rotation, +2 extrapolated tail frames (mirrors the Waymo converter) |
| boxes | `box_detections_se3` (`bounding_box_se3=[x,y,z,qw,qx,qy,qz,l,w,h]`) | label int → `NuScenesBoxDetectionLabel` name → Car/Truck/Pedestrian/Cyclist/Others; written at source indices `i*scale`, interpolated to 30 Hz by the renderer |
| HD map | `maps/nuscenes/nuscenes_<location>.arrow` (`map_layer`, `wkb`) | ROAD_LINE→lanelines (polyline), ROAD_EDGE→road_boundaries (polyline), CROSSWALK→crosswalks (surface); `z=0` (nuScenes maps are 2D) |
| lidar | `lidar.lidar_merged.data` path string → nuScenes `.pcd.bin` | `xyz` = first 3 of float32 (N,5); `lidar_to_world = ego_to_world @ lidar_to_imu_se3` |

`config/dataset_nuscenes.json` holds the Cosmos render settings (front cam,
minimap types, 30 Hz input pose FPS, 1280×704). Like the renderer's other 3rd-party
datasets, only the non-post-training path is wired up for nuScenes.
