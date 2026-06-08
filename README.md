# nuScenes → Cosmos control videos (hdmap + world_scenario)

Self-contained toolkit to convert **py123d-processed nuScenes** data into the
RDS-HQ WebDataset format and render **Cosmos-compatible control videos**:

- **hdmap** — HD map (lanelines / road boundaries / crosswalks) + 3D bounding boxes (CPU)
- **world_scenario** — Cosmos-Transfer 2.5 condition: GPU (moderngl) render with 3D
  occlusion, solid heading boxes, and styled lanelines (GPU required)
- (optional) **lidar** — accumulated LiDAR depth projected to camera (GPU; not needed for hdmap/world_scenario)

Two stages, end to end:

```
Stage 1 (py123d):  nuScenes account ─ py123d-download ─▶ nuscenes_raw/
                                     ─ py123d-conversion ─▶ py123d_data/ (Arrow)
Stage 2 (code/):   py123d_data/ + nuscenes_raw/
   └─ code/convert_nuscenes_py123d_to_rds_hq.py ─▶ RDS-HQ WebDataset (.tar)
        ├─ code/render_from_rds_hq.py            ─▶ Cosmos hdmap / world_scenario / lidar mp4 (30 fps chunks)
        ├─ code/export_nuscenes_samples.py       ─▶ per-scene aligned RGB + hdmap + world_scenario (QA)
        └─ code/export_nuscenes_multiview.py     ─▶ 6-camera surround world_scenario + RGB (QA)
```

py123d is used **only in Stage 1** to produce the data; the Stage-2 `code/` never imports
it (the one py123d fact it needs — the nuScenes label enum — is hardcoded). py123d is
included here (`py123d/`) and is also installable from PyPI.

---

## 0. Folder contents

```
nuscenes_to_cosmos/
├── README.md                  # this file
├── requirements.txt           # minimal curated deps for the convert/render code (uv)
├── requirements-full.txt      # exact full freeze of the working env (fallback)
├── run_demo.sh                # one-shot: convert + multiview export for 3 scenes
├── py123d/                    # bundled py123d source v0.5.1 (github.com/kesai-labs/py123d)
│   ├── src/py123d/...          #   data downloader + Arrow converter (produces py123d_data/)
│   ├── pyproject.toml          #   OFFLINE install: pip install -e "py123d/[nuscenes]"
│   └── .bundled_from_commit.txt#   exact upstream commit/tag this copy came from
└── code/
    ├── convert_nuscenes_py123d_to_rds_hq.py   # converter (py123d Arrow -> RDS-HQ tars)
    ├── render_from_rds_hq.py                   # Cosmos renderer (hdmap/world_scenario/lidar)
    ├── export_nuscenes_samples.py              # aligned RGB+hdmap+world_scenario per scene
    ├── export_nuscenes_multiview.py            # 6-cam surround world_scenario + RGB
    ├── export_nuscenes_rgb_hdmap.py            # aligned RGB+hdmap only
    ├── config/                                 # dataset + color/style configs
    ├── utils/                                  # renderer utilities (camera models, graphics, ...)
    └── docs/                                   # conversion field-by-field notes
```

> **Two-stage pipeline.** `py123d/` produces the inputs (`py123d_data/` + raw nuScenes);
> `code/` turns those into Cosmos control videos. Stage 1 (download + convert) is done
> once with py123d's own CLI (Section 1); Stage 2 (RDS-HQ + render) uses `code/` (Sections 3–5).

---

## 1. Stage 1 — Get the data with py123d (download + convert)

The `code/` here consumes two inputs that py123d produces: the **raw nuScenes** sensor
files (`nuscenes_raw/`) and py123d's **Arrow conversion** of them (`py123d_data/`). Use
py123d's own CLI to create both.

### 1.1 Install py123d (with the nuScenes extra)

```bash
# From PyPI (recommended):
pip install "py123d[nuscenes]"

# …or OFFLINE from the bundled source in this package:
pip install -e "py123d/[nuscenes]"
```

This installs the `py123d-download`, `py123d-conversion`, `py123d-viser` CLIs and the
`nuscenes-devkit` dependency. (Use a Python 3.10 env; the same one as Stage 2 is fine.)

### 1.2 Set the data roots + nuScenes credentials

```bash
export NUSCENES_DATA_ROOT=/path/to/nuscenes_raw      # raw sensor download target
export PY123D_DATA_ROOT=/path/to/py123d_data         # Arrow conversion output

# nuScenes account (free, from https://www.nuscenes.org) — required to download:
export NUSCENES_EMAIL="your@email"
export NUSCENES_PASSWORD="your_password"
```

### 1.3 Download raw nuScenes

```bash
# preview the download plan only, no actual download:
py123d-download dataset=nuscenes dataset.downloader.preset=mini dataset.downloader.dry_run=true

# mini   (~600 MB)  — what this demo uses
py123d-download dataset=nuscenes dataset.downloader.preset=mini

# other presets:
#   trainval_one  — trainval metadata + first sensor blob + maps + CAN bus  (~75 GB)
#   test          — test split                                              (~30 GB)
#   full          — everything                                              (~700 GB)
py123d-download dataset=nuscenes dataset.downloader.preset=trainval_one
py123d-download dataset=nuscenes dataset.downloader.preset=test
py123d-download dataset=nuscenes dataset.downloader.preset=full
```

### 1.4 Convert to py123d Arrow

```bash
# native 2 Hz mini:
py123d-conversion dataset=nuscenes-mini

# smoother 10 Hz interpolated mini (recommended if you want smoother video):
py123d-conversion dataset=nuscenes-interpolated-mini
```

(Optional) inspect a scene in the 3D viewer:
```bash
py123d-viser scene_filter=nuscenes-mini
```

### 1.5 Resulting layout (the inputs Stage 2 reads)

```
$PY123D_DATA_ROOT/                       # = py123d_data/
├── logs/<split>/<scene>/                #   e.g. logs/nuscenes-mini_train/scene-0061/
│   ├── sync.arrow  ego_state_se3.arrow  box_detections_se3.arrow
│   ├── camera.pcam_f0.arrow             #   front (+ pcam_b0/l0/l1/r0/r1 = the other 5 cams)
│   └── lidar.lidar_merged.arrow
└── maps/nuscenes/nuscenes_<location>.arrow

$NUSCENES_DATA_ROOT/                      # = nuscenes_raw/  (only these are read by code/)
└── samples/CAM_FRONT, CAM_FRONT_LEFT, CAM_FRONT_RIGHT,
            CAM_BACK,  CAM_BACK_LEFT,  CAM_BACK_RIGHT      (+ LIDAR_TOP only if --include-lidar)
```

> Camera→channel mapping: front=pcam_f0, back=pcam_b0, front_left=pcam_l0,
> back_left=pcam_l1, front_right=pcam_r0, back_right=pcam_r1.
> `sweeps/` and the nuScenes map basemaps are **not** used by Stage 2.

---

## 2. Stage 2 environment (Python 3.10 + CUDA GPU)

This is the env for the **convert/render code in `code/`**. Working env: Python 3.10.20,
torch 2.6.0+cu124. **A GPU is required** for `world_scenario` (and lidar) rendering;
hdmap is CPU-only. You can install py123d (Stage 1) into this same env.

```bash
# install uv if needed:  curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --python 3.10 .venv
source .venv/bin/activate

# 1) torch first, matching your CUDA (working env used cu124):
uv pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124

# 2) the rest (convert/render deps):
uv pip install -r requirements.txt

# 3) (optional) py123d for Stage 1, into the same env:
uv pip install "py123d[nuscenes]"        # or:  uv pip install -e "py123d/[nuscenes]"
```

Exact reproduction (instead of step 2) — pins every transitive dep:
```bash
uv pip install -r requirements-full.txt
```

Sanity check (from the package root):
```bash
PYTHONPATH=code python -c "import render_from_rds_hq, convert_nuscenes_py123d_to_rds_hq; print('imports OK')"
python -c "from pycg import Isometry; import moderngl, torch; print('GPU deps OK, cuda=', torch.cuda.is_available())"
```

---

## 3. Stage 2a — Convert py123d Arrow → RDS-HQ

Run from the package root. Multiview needs all 6 cameras:

```bash
PY=python   # the venv python from step 2
$PY code/convert_nuscenes_py123d_to_rds_hq.py \
  --py123d-root   /path/to/py123d_data \
  --nuscenes-root /path/to/nuscenes_raw \
  --output-root   ./rds_hq \
  --splits nuscenes-mini_train \
  --cameras front,front_left,front_right,back,back_left,back_right \
  --no-lidar
```

Key flags:
- `--cameras front` (single) is enough for plain hdmap/world_scenario front views;
  use all six for multiview.
- `--source-fps` auto-detected from split name (10 for `*interpolated*`, else 2).
- `--map-crop-radius 75` (default): keep only map features within 75 m of the ego
  trajectory. **Important** — the map arrow holds the whole-location map; without the
  crop, far crosswalk/lane polygons smear across world_scenario. Set `<=0` to disable.
- `--include-lidar` / `--no-lidar` (default no). LiDAR is only for the separate
  `lidar` depth condition; not needed for hdmap/world_scenario.
- `--max-scenes N`, `--overwrite`.

Output: `rds_hq/{pinhole_intrinsic,pose,vehicle_pose,all_object_info,3d_lanelines,3d_road_boundaries,3d_crosswalks}/<clip>.tar`.

---

## 4. Stage 2b — Render Cosmos control videos

```bash
USE_RAY=False CUDA_VISIBLE_DEVICES=0 $PY code/render_from_rds_hq.py \
  -d nuscenes -i ./rds_hq -o ./cosmos_render \
  -c pinhole -s lidar          # render hdmap + world_scenario, skip lidar
```
- `-s X` **skips** X. `-s lidar -s world_scenario` = hdmap only; `-s lidar` = hdmap + world_scenario.
- `-c pinhole` (nuScenes cameras are pinhole).
- `USE_RAY=False` avoids Ray socket-path issues; `CUDA_VISIBLE_DEVICES` picks the GPU.
- `-d nuscenes` reads `code/config/dataset_nuscenes.json` (front cam, 30 fps, 1280×704).
- Output: `cosmos_render/{hdmap,world_scenario}/pinhole_front/<clip>_<chunk>.mp4` (30 fps, 121-frame chunks).

LiDAR (optional): convert with `--include-lidar`, then use `-d nuscenes_lidar2hz` for
native-2 Hz mini (lidar stride must match source FPS), e.g.
`render ... -d nuscenes_lidar2hz -s hdmap -s world_scenario`.

---

## 5. Stage 2c — Multi-view (6-camera surround) world_scenario + RGB GT  ← the demo

Renders all 6 cameras at the **same** native frame indices and tiles them
(FL\|F\|FR / BL\|B\|BR) so you can inspect cross-view consistency, plus the matching
RGB ground-truth surround.

```bash
USE_RAY=False CUDA_VISIBLE_DEVICES=0 $PY code/export_nuscenes_multiview.py \
  --py123d-root   /path/to/py123d_data \
  --nuscenes-root /path/to/nuscenes_raw \
  --rds-hq-root   ./rds_hq \
  --split nuscenes-mini_train --scene scene-0061 \
  --output ./samples_mv/scene-0061 --fps 8
```
Per scene it writes:
- `world_scenario_surround.mp4` — 6-view tiled world_scenario (labeled)
- `rgb_surround.mp4` — the 6 RGB GT views, same tiling
- `rgb_world_scenario_surround_overlay.mp4` — condition overlaid on RGB
- `world_scenario_<cam>.mp4` — each of the 6 views individually
- `frames/` surround stills, `README.json`

`run_demo.sh` does Step 1 + Step 3 for three scenes in one go — edit the paths at the
top, then `bash run_demo.sh`.

---

## 5d. Per-view Cosmos world_scenario + GT-frame correspondence (for metrics)

Section 5 produces 8 fps *aligned-for-QA* surround videos. For **feeding Cosmos and
computing metrics**, you instead want each camera's world_scenario in the native
**Cosmos format** (30 fps, cut into 121-frame chunks) **plus a JSON that says which real
GT frame each rendered/generated frame corresponds to**. That is what
`render_ws_with_gt_mapping.py` produces, per camera:

```bash
for V in front front_left front_right back back_left back_right; do
  USE_RAY=False CUDA_VISIBLE_DEVICES=0 $PY code/render_ws_with_gt_mapping.py \
    --rds-hq-root ./rds_hq \
    --py123d-root /path/to/py123d_data --nuscenes-root /path/to/nuscenes_raw \
    --split nuscenes-mini_train --scene scene-0061 \
    --output ./samples_mv/scene-0061/cosmos/$V \
    --dataset nuscenes --camera $V --skip lidar --skip hdmap --extract-gt
done
```

Per-scene / per-view output layout:

```
samples_mv/<scene>/cosmos/<view>/
├── world_scenario/pinhole_<view>/<scene>_{0,1,2,3}.mp4   # 30 fps, 4 chunks × 121 frames, 1280×704
├── gt_frame_mapping.json                                  # GT frame ↔ rendered frame map
└── gt_frames/                                             # the real GT JPEGs that are covered
        gt_<gtIdx>__chunk<c>_f<localFrame>.jpg
```

### The GT ↔ world_scenario correspondence

Why a map is needed: the Cosmos condition video is **30 fps on a pose-interpolated
timeline**, but nuScenes RGB ground truth only exists at the native **~2 Hz** capture
instants. So most rendered frames have *no* real GT; only every 15th rendered frame does.

`gt_frame_mapping.json` records exactly those real frames. Each `correspondence` entry:

| field | meaning |
|---|---|
| `gt_frame` | index into the scene's native GT camera sequence (0,1,2,…) |
| `gt_jpeg` | the nuScenes filename (contains the camera, e.g. `..._CAM_FRONT_...jpg`) |
| `gt_timestamp_us` | exact capture timestamp (nuScenes keyframes are not perfectly uniform) |
| `pose_index` | index on the 30 Hz pose timeline (`= gt_frame × 15` for native-2 Hz mini) |
| `render_global_frame` | index if all chunks were concatenated (`= pose_index`, step 1) |
| `chunk` | which mp4: `<scene>_<chunk>.mp4` |
| `frame_in_chunk` | frame index **inside** that mp4 |

Also at top level: `num_native_gt_frames`, `num_covered` (=33 for these mini scenes),
`dropped_gt_frames` (the tail frames past the last full 121-chunk, e.g. `[33..38]` —
**not** covered; Route A accepts this).

**How to compute a metric.** Generate videos with Cosmos using the
`world_scenario/pinhole_<view>/<scene>_<chunk>.mp4` as condition. Then for each JSON
entry: take the **generated** frame at `(chunk, frame_in_chunk)` and compare it to
`gt_jpeg` (also pre-extracted in `gt_frames/`). Compute FID/FVD/LPIPS/PSNR over **only
these covered frames** — do **not** score the interpolated frames (they have no real GT)
or the `dropped_gt_frames`. All 6 views use the **same** `gt_frame → (chunk,
frame_in_chunk)` schedule, so cross-view metrics are directly comparable.

---

## 6. Notes / gotchas

- **world_scenario crosswalk fix**: `code/utils/minimap_utils.py` contains a fix so
  crosswalk triangles straddling the camera plane are dropped (otherwise a behind-camera
  vertex projects to a garbage pixel and fills a huge purple area). Combined with
  `--map-crop-radius`, world_scenario shows only geometry actually in view.
- **traffic lights**: nuScenes/py123d has none → world_scenario skips that layer (no
  `3d_traffic_lights*` tars). Everything else renders normally.
- **native 2 Hz vs interpolated 10 Hz**: mini is 2 Hz (scale=15 to 30 fps); fast objects'
  boxes can lag slightly between annotations. Interpolated 10 Hz splits are smoother.
- **multiview consistency** is geometric-by-construction: all 6 cameras share one global
  object set + map, each projected through its own calibrated pose, so an object cannot
  disagree between overlapping views (only the per-camera FOV differs).
