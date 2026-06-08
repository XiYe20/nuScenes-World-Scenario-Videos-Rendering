# How to process nuScenes (py123d) into Cosmos control videos

This guide covers the full nuScenes → Cosmos pipeline added to this toolkit:

```
py123d Arrow + raw nuScenes
   └─(1) convert_nuscenes_py123d_to_rds_hq.py ─▶ RDS-HQ WebDataset (.tar)
         └─(2) render_from_rds_hq.py ─▶ hdmap / world_scenario / lidar control videos
         └─(2b) export_nuscenes_rgb_hdmap.py ─▶ frame-aligned RGB+hdmap (for visual QA)
```

It produces the three Cosmos control modalities:
- **hdmap** — HD map (lanelines / road boundaries / crosswalks) + 3D bounding boxes (CPU).
- **world_scenario** — the Cosmos-Transfer 2.5 condition: GPU moderngl render with 3D
  occlusion, solid heading boxes, and fine-grained laneline styles (GPU).
- **lidar** — accumulated LiDAR depth projected into the camera (GPU).

---

## 0. Files in this toolkit

| File | Purpose |
|---|---|
| `convert_nuscenes_py123d_to_rds_hq.py` | **Converter** — py123d Arrow + raw nuScenes → RDS-HQ tars |
| `config/dataset_nuscenes.json` | Render config (front cam, 30 Hz, 1280×704, `INPUT_LIDAR_FPS: 10`) — use for **interpolated 10 Hz** splits |
| `config/dataset_nuscenes_lidar2hz.json` | Same but `INPUT_LIDAR_FPS: 2` — use for **native 2 Hz** mini lidar |
| `export_nuscenes_rgb_hdmap.py` | Frame-aligned RGB + hdmap exporter (visual QA, not for Cosmos) |
| `render_from_rds_hq.py` | **Renderer** (upstream script; now driven with `-d nuscenes`) |
| `utils/minimap_utils.py` | **Renderer util — one small fix** (see note below) for world_scenario crosswalks |
| `docs/nuscenes_py123d_to_rds_hq.md` | Conversion details / field-by-field conventions |

> **world_scenario crosswalk fix.** `utils/minimap_utils.py` had a bug where a
> crosswalk triangle that *straddles* the camera plane (some vertices behind the
> camera) was kept and projected the behind-vertex to a garbage pixel, smearing a
> huge purple surface across the frame. nuScenes crosswalks are flat (z=0) and the
> ego drives through intersections, so this happened constantly. The fix drops any
> triangle with a vertex at/behind the camera plane (`z>=0` for all 3 vertices),
> matching how lanelines are already filtered. Combined with the converter's
> `--map-crop-radius`, world_scenario now only shows geometry actually in view.

---

## 1. Environment

Both the converter and the renderer run in **one** conda env with the full stack:

```bash
PY=~/miniconda3/envs/cosmos-predict1/bin/python
```

It has: `pyarrow, msgpack, scipy, numpy, webdataset, termcolor, tqdm` (converter) and
`torch`(+CUDA), `decord, opencv, imageio, shapely, trimesh, pyproj, pymap3d,
python-pycg, moderngl, ray` (renderer). `py123d` itself is **not** required at convert
time — the converter hardcodes the verified `NuScenesBoxDetectionLabel` table and only
imports py123d opportunistically.

> If you set up a fresh env, install the renderer extras:
> `$PY -m pip install webdataset python-pycg shapely trimesh pyproj pymap3d moderngl ray msgpack pyarrow`

---

## 2. Convert: py123d → RDS-HQ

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

CLI:
- `--splits` — comma-separated split dirs under `py123d_root/logs`. Multiple splits →
  clip ids are prefixed with the split (`<split>_<scene>`) to avoid collisions.
- `--source-fps` — auto-detected from the split name: **10** for `*interpolated*`
  splits, **2** for native nuScenes. Native 2 Hz works but prints a recommendation to
  use the interpolated 10 Hz splits for smoother video.
- `--cameras front` (default). Other channels exist (`back, front_left, back_left,
  front_right, back_right`) but only `front` is wired into the render config.
- `--max-scenes N` — limit scenes per split (debugging). `--overwrite` — re-convert.

Output (one `.tar` per clip per stream):

```
pinhole_intrinsic/  pose/  vehicle_pose/  all_object_info/
3d_lanelines/  3d_road_boundaries/  3d_crosswalks/   [ lidar_raw/ ]
```

`3d_lanelines` labels also carry `colors`/`styles` attributes (derived from py123d's
`RoadLineType`) that the **world_scenario** renderer uses for laneline styling; the
plain hdmap renderer ignores them, so the same tars serve both.

---

## 3. Render: RDS-HQ → control videos

```bash
# hdmap + world_scenario (skip lidar)
USE_RAY=False CUDA_VISIBLE_DEVICES=4 $PY render_from_rds_hq.py \
  -d nuscenes \
  -i ../../nuscenes_rds_hq \
  -o ../../nuscenes_cosmos_render \
  -c pinhole \
  -s lidar
```

`-s X` **skips** modality X. So:
- hdmap only:           `-s lidar -s world_scenario`
- hdmap + world_scenario: `-s lidar`
- all three:            (no `-s` flags)

Notes:
- **`-c pinhole`** — nuScenes cameras are pinhole.
- **GPU**: `world_scenario` and `lidar` need a GPU. Use `CUDA_VISIBLE_DEVICES=<id>`
  (here `4`, since GPU 0 was in use). `hdmap` is CPU-only.
- **`USE_RAY=False`** — single-process; avoids Ray's long-unix-socket-path failures.
- **traffic lights**: nuScenes/py123d has no traffic-light status, so the
  world_scenario renderer simply skips traffic-light geometry (no `3d_traffic_lights*`
  tars are produced). Everything else (map, lanelines, boxes) renders normally.

### LiDAR FPS must match the source

The lidar renderer indexes lidar frames at stride `INPUT_POSE_FPS // INPUT_LIDAR_FPS`,
and lidar tars are written at the source cadence (`i * 30/source_fps`). Pick the config
whose `INPUT_LIDAR_FPS` equals the source FPS:

| split | source | stride | config (`-d`) |
|---|---|---|---|
| `nuscenes-interpolated-mini_*` (recommended) | 10 Hz | 3 | `nuscenes` |
| `nuscenes-mini_*` (native 2 Hz) | 2 Hz | 15 | `nuscenes_lidar2hz` |

Wrong value → `KeyError: '000003.lidar_raw.npz'`. **hdmap and world_scenario are
unaffected** (they use the dense per-frame poses, not the lidar cadence), so `-d
nuscenes` is fine for them on any split. For native-2 Hz lidar:

```bash
USE_RAY=False CUDA_VISIBLE_DEVICES=4 $PY render_from_rds_hq.py \
  -d nuscenes_lidar2hz -i ../../nuscenes_rds_hq -o ../../out_lidar \
  -c pinhole -s world_scenario          # render lidar (+hdmap), skip world_scenario
```

Output layout:

```
<OUTPUT>/hdmap/pinhole_front/<clip>_<chunk>.mp4
<OUTPUT>/world_scenario/pinhole_front/<clip>_<chunk>.mp4
<OUTPUT>/lidar/pinhole_front/<clip>_<chunk>.mp4
```

Videos are 30 fps, cut into 121-frame chunks (`config/dataset_nuscenes.json`
`NOT_POST_TRAINING`). nuScenes mini is short, so a scene yields ~4 chunks.

---

## 4. (Optional) Frame-aligned RGB + hdmap for visual QA

To eyeball projection accuracy, export the raw front-camera video and the hdmap
rendered at the *native* camera frame indices (so RGB frame i == hdmap frame i):

```bash
$PY export_nuscenes_rgb_hdmap.py \
  --py123d-root ../../py123d_data --nuscenes-root ../../nuscenes_raw \
  --rds-hq-root ../../nuscenes_rds_hq \
  --split nuscenes-mini_train --scene scene-0061 \
  --output ../../scene-0061_rgb_hdmap --fps 8
```

Produces in `--output`: `rgb.mp4`, `hdmap.mp4`, `rgb_hdmap_sidebyside.mp4`,
`rgb_hdmap_overlay.mp4`, `frames/` (aligned stills), `README.json`.

---

## 5. Conventions / what the converter does

| stream | source (py123d) | notes |
|---|---|---|
| intrinsics | `camera.*.arrow` msgpack meta `intrinsics=[fx,fy,cx,cy,skew]` | written as `[fx,fy,cx,cy,w,h]` |
| camera pose | `camera_to_global_se3` (`[x,y,z,qw,qx,qy,qz]`) | py123d is already OpenCV/`pZmYpX` → **no axis flip** (unlike Waymo) |
| vehicle pose | `ego_state_se3.imu_se3` | ego→world 4×4 |
| poses | source FPS densified → 30 Hz | linear translation + SLERP rotation; +2 extrapolated tail frames (mirrors Waymo converter) |
| boxes | `box_detections_se3` (`[x,y,z,qw,qx,qy,qz,l,w,h]`) | int label → `NuScenesBoxDetectionLabel` name → Car/Truck/Pedestrian/Cyclist/Others; written at source indices `i*scale`, interpolated to 30 Hz by the renderer |
| HD map | `maps/nuscenes/nuscenes_<location>.arrow` (`map_layer`, `wkb`, `features`) | ROAD_LINE→lanelines (+style attrs), ROAD_EDGE→road_boundaries, CROSSWALK→crosswalks; `z=0` (nuScenes maps are 2D). The arrow holds the **whole-location** map, so features are cropped to within `--map-crop-radius` (default 75 m) of the ego trajectory — otherwise far polygons (esp. crosswalk surfaces) project as large colored blobs in world_scenario. |
| lidar | `lidar.lidar_merged.data` path string → nuScenes `.pcd.bin` | `xyz`=first 3 cols of float32(N,5); `lidar_to_world = ego_to_world @ lidar_to_imu_se3` |

`world_scenario` reuses `pose`, `pinhole_intrinsic`, `all_object_info`,
`3d_road_boundaries`, `3d_crosswalks`, and `3d_lanelines` (with the style attributes)
— no extra conversion step is needed beyond running the converter once.

---

## 6. Quick end-to-end (one native-2 Hz scene, all modalities)

```bash
cd Cosmos-Drive-Dreams/cosmos-drive-dreams-toolkits
PY=~/miniconda3/envs/cosmos-predict1/bin/python

# 1. convert
$PY convert_nuscenes_py123d_to_rds_hq.py \
  --py123d-root ../../py123d_data --nuscenes-root ../../nuscenes_raw \
  --output-root ../../nuscenes_rds_hq_debug --splits nuscenes-mini_train \
  --cameras front --max-scenes 1 --include-lidar

# 2. hdmap + world_scenario
USE_RAY=False CUDA_VISIBLE_DEVICES=4 $PY render_from_rds_hq.py -d nuscenes \
  -i ../../nuscenes_rds_hq_debug -o ../../nuscenes_cosmos_render_debug \
  -c pinhole -s lidar

# 3. lidar (native 2 Hz config)
USE_RAY=False CUDA_VISIBLE_DEVICES=4 $PY render_from_rds_hq.py -d nuscenes_lidar2hz \
  -i ../../nuscenes_rds_hq_debug -o ../../nuscenes_cosmos_render_debug \
  -c pinhole -s hdmap -s world_scenario
```
