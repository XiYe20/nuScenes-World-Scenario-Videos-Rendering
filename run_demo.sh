#!/usr/bin/env bash
# One-shot demo: convert 3 nuScenes scenes (6 cameras) and export multi-view
# world_scenario + RGB ground-truth surround videos.
#
# Edit the paths below, then:  bash run_demo.sh
set -euo pipefail

# ---- EDIT THESE ----
PY=${PY:-python}                                   # venv python (see README step 2)
PY123D_ROOT=${PY123D_ROOT:-/path/to/py123d_data}
NUSCENES_ROOT=${NUSCENES_ROOT:-/path/to/nuscenes_raw}
SPLIT=${SPLIT:-nuscenes-mini_train}
SCENES=${SCENES:-"scene-0061 scene-0553 scene-0655"}   # 3 scenes
GPU=${CUDA_VISIBLE_DEVICES:-0}
# --------------------

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE="$HERE/code"
RDS="$HERE/rds_hq"
OUT="$HERE/samples_mv"

ALL_CAMS="front,front_left,front_right,back,back_left,back_right"

SCENES_CSV="$(echo "$SCENES" | tr ' ' ',')"

echo "==> [1/2] Convert (6 cameras, no lidar) -> $RDS"
$PY "$CODE/convert_nuscenes_py123d_to_rds_hq.py" \
  --py123d-root   "$PY123D_ROOT" \
  --nuscenes-root "$NUSCENES_ROOT" \
  --output-root   "$RDS" \
  --splits "$SPLIT" \
  --cameras "$ALL_CAMS" \
  --scenes "$SCENES_CSV" \
  --no-lidar

echo "==> [2/2] Multi-view world_scenario + RGB GT (GPU $GPU) -> $OUT"
for S in $SCENES; do
  echo "   -- $S"
  USE_RAY=False CUDA_VISIBLE_DEVICES="$GPU" $PY "$CODE/export_nuscenes_multiview.py" \
    --py123d-root   "$PY123D_ROOT" \
    --nuscenes-root "$NUSCENES_ROOT" \
    --rds-hq-root   "$RDS" \
    --split "$SPLIT" --scene "$S" \
    --output "$OUT/$S" --fps 8
done

echo "==> Done. Outputs under: $OUT/<scene>/"
echo "   world_scenario_surround.mp4 / rgb_surround.mp4 / rgb_world_scenario_surround_overlay.mp4"
