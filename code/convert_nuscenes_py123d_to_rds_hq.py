#!/usr/bin/env python
# Convert py123d-processed nuScenes data into an RDS-HQ-like WebDataset structure
# that can be consumed by the existing Cosmos-Drive-Dreams renderer
# (render_from_rds_hq.py).
#
#     py123d Arrow + raw nuScenes
#         -> RDS-HQ-like WebDataset (this script)
#         -> render_from_rds_hq.py
#         -> Cosmos-compatible control videos
#
# This is the nuScenes counterpart of `convert_waymo_to_rds_hq.py`. It reuses the
# same RDS-HQ output contract (see the docstrings of the convert_* functions in
# the Waymo converter):
#   - pose             : {idx:06d}.pose.{camera}.npy    -> 4x4 camera-to-world (OpenCV convention)
#   - vehicle_pose     : {idx:06d}.vehicle_pose.npy     -> 4x4 ego-to-world
#   - pinhole_intrinsic: pinhole_intrinsic.{camera}.npy -> [fx, fy, cx, cy, w, h]
#   - all_object_info  : {idx:06d}.all_object_info.json -> per-frame {track_id: {...}}
#   - 3d_lanelines / 3d_road_boundaries / 3d_crosswalks: {name}.json (polyline3d / surface)
#   - lidar_raw        : {idx:06d}.lidar_raw.npz        -> {xyz, lidar_to_world}
#
# Poses are interpolated from the source FPS (10Hz for the py123d interpolated
# splits, 2Hz for native nuScenes) up to the Cosmos input FPS (30Hz, contiguous
# frame indices). Bounding boxes and LiDAR are written at the lower-frequency
# (source) indices only; render_from_rds_hq.py interpolates the missing bbox
# frames via `interpolate_bbox`.
#
# Notes specific to py123d 0.4.x nuScenes data (verified against the arrow files):
#   * Arrow schema metadata is a single ``metadata`` key holding a msgpack blob.
#   * Camera intrinsics are stored as [fx, fy, cx, cy, skew].
#   * box_detections label is an INTEGER from py123d's NuScenesBoxDetectionLabel
#     enum; we import that enum at runtime so the int->name mapping always matches
#     the installed py123d version (the enum members are not stable across
#     versions, so hardcoding would be wrong).
#   * camera_to_global_se3 is already in py123d's default camera convention
#     ``pZmYpX`` == OpenCV/COLMAP (+Z forward, -Y up, +X right), which is exactly
#     what the cosmos PinholeCamera expects, so NO axis remap is applied (unlike
#     the Waymo converter, whose camera extrinsics are FLU).
#   * LiDAR is stored as a path string in the ``lidar.lidar_merged.data`` column.

import argparse
import ast
import importlib
import json
import struct
import sys
import traceback
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.feather as feather
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp
from termcolor import cprint
from tqdm import tqdm

try:
    import msgpack  # py123d stores arrow schema metadata as a single msgpack blob
except ImportError:  # pragma: no cover
    msgpack = None

# Make `utils` importable regardless of the current working directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.wds_utils import write_to_tar, encode_dict_to_npz_bytes  # noqa: E402


# --------------------------------------------------------------------------------------
# Static configuration
# --------------------------------------------------------------------------------------

# cosmos camera name -> py123d sensor channel name (the `camera.<py_name>.arrow` file)
CAMERA_TO_PY123D = {
    "front": "pcam_f0",
    "back": "pcam_b0",
    "front_left": "pcam_l0",
    "back_left": "pcam_l1",
    "front_right": "pcam_r0",
    "back_right": "pcam_r1",
}

# py123d HD-map layer -> cosmos minimap name (and the 3d_<name> output folder).
# py123d MapLayer enum (verified): LANE=0, ..., CROSSWALK=3, ..., ROAD_EDGE=8, ROAD_LINE=9.
# We match either the string layer name or the integer enum so we are robust to the
# exact column dtype in the map arrow.
LAYER_NAME_TO_COSMOS = {
    "ROAD_LINE": "lanelines",
    "ROAD_EDGE": "road_boundaries",
    "CROSSWALK": "crosswalks",
}
LAYER_ENUM_TO_COSMOS = {
    9: "lanelines",
    8: "road_boundaries",
    3: "crosswalks",
}
COSMOS_POLYLINE_NAMES = {"lanelines", "road_boundaries"}
COSMOS_POLYGON_NAMES = {"crosswalks"}

# py123d RoadLineType enum (py123d.datatypes.map_objects.map_layer_types) -> the
# (color, style) attribute pair the cosmos world_scenario laneline renderer
# understands (config/world_scenario_laneline_config.json keys are "<COLOR> <STYLE>").
# These attributes are *only* consumed by world_scenario rendering; the plain hdmap
# renderer ignores them, so attaching them is backward compatible.
#
# NOTE: nuScenes road lines are all exported as UNKNOWN (type 1) in the data we
# have, so in practice every laneline falls back to ("WHITE", "OTHER"). The full
# table is kept so richer splits / other datasets get correct styles for free.
ROAD_LINE_TYPE_TO_STYLE = {
    0: ("WHITE", "OTHER"),          # NONE
    1: ("WHITE", "OTHER"),          # UNKNOWN  (all nuScenes lines fall here)
    2: ("YELLOW", "DASHED_SOLID"),       # DASH_SOLID_YELLOW
    3: ("WHITE", "SOLID_GROUP"),         # DASH_SOLID_WHITE (no white dash-solid key; use dual solid)
    4: ("WHITE", "SHORT_DASHED_SINGLE"), # DASHED_WHITE
    5: ("YELLOW", "LONG_DASHED_SINGLE"), # DASHED_YELLOW
    6: ("YELLOW", "SOLID_GROUP"),        # DOUBLE_SOLID_YELLOW
    7: ("WHITE", "SOLID_GROUP"),         # DOUBLE_SOLID_WHITE
    8: ("YELLOW", "LONG_DASHED_SINGLE"), # DOUBLE_DASH_YELLOW
    9: ("WHITE", "LONG_DASHED_SINGLE"),  # DOUBLE_DASH_WHITE
    10: ("YELLOW", "SOLID_SINGLE"),      # SOLID_YELLOW
    11: ("WHITE", "SOLID_SINGLE"),       # SOLID_WHITE
    12: ("WHITE", "SOLID_SINGLE"),       # SOLID_DASH_WHITE (no white solid-dash key)
    13: ("YELLOW", "SOLID_DASHED"),      # SOLID_DASH_YELLOW
    14: ("WHITE", "SOLID_SINGLE"),       # SOLID_BLUE (no blue style; render as white solid)
}
# Fallback when the road_line_type is missing / out of range.
DEFAULT_LANELINE_STYLE = ("WHITE", "OTHER")

MIN_MOVING_SPEED = 0.2  # m/s, matches the Waymo converter

# Hardcoded copy of py123d's NuScenesBoxDetectionLabel (py123d 0.4.0,
# py123d.parser.registry). box_detections_se3.label stores these integer values.
# We prefer to import the enum at runtime (resolve_label_id_to_name) so the
# mapping tracks the installed py123d version, but py123d is not always importable
# in the render/convert environment, so this verified table is the fallback.
# DO NOT confuse with py123d's generic TrackedObjectType / DefaultBoxDetectionLabel
# enums — those use a different integer scheme.
NUSCENES_LABEL_ID_TO_NAME = {
    0: "VEHICLE_CAR",
    1: "VEHICLE_TRUCK",
    2: "VEHICLE_BUS_BENDY",
    3: "VEHICLE_BUS_RIGID",
    4: "VEHICLE_CONSTRUCTION",
    5: "VEHICLE_EMERGENCY_AMBULANCE",
    6: "VEHICLE_EMERGENCY_POLICE",
    7: "VEHICLE_TRAILER",
    8: "VEHICLE_BICYCLE",
    9: "VEHICLE_MOTORCYCLE",
    10: "HUMAN_PEDESTRIAN_ADULT",
    11: "HUMAN_PEDESTRIAN_CHILD",
    12: "HUMAN_PEDESTRIAN_CONSTRUCTION_WORKER",
    13: "HUMAN_PEDESTRIAN_PERSONAL_MOBILITY",
    14: "HUMAN_PEDESTRIAN_POLICE_OFFICER",
    15: "HUMAN_PEDESTRIAN_STROLLER",
    16: "HUMAN_PEDESTRIAN_WHEELCHAIR",
    17: "MOVABLE_OBJECT_TRAFFICCONE",
    18: "MOVABLE_OBJECT_BARRIER",
    19: "MOVABLE_OBJECT_PUSHABLE_PULLABLE",
    20: "MOVABLE_OBJECT_DEBRIS",
    21: "STATIC_OBJECT_BICYCLE_RACK",
    22: "ANIMAL",
}


# py123d object-class NAME -> cosmos bbox class. The cosmos renderer recognizes
# Car / Truck / Pedestrian / Cyclist / Others (config/hdmap_color_config.json["bbox"]).
# This is matched against the *name* of the resolved enum member (see
# resolve_label_id_to_name), so it works for both NuScenesBoxDetectionLabel and
# py123d's DefaultBoxDetectionLabel. None drops the object (e.g. the ego vehicle).
EXPLICIT_NAME_TO_COSMOS = {
    # --- NuScenesBoxDetectionLabel ---
    "VEHICLE_CAR": "Car",
    "VEHICLE_TRUCK": "Truck",
    "VEHICLE_BUS_BENDY": "Truck",
    "VEHICLE_BUS_RIGID": "Truck",
    "VEHICLE_CONSTRUCTION": "Truck",
    "VEHICLE_EMERGENCY_AMBULANCE": "Truck",
    "VEHICLE_EMERGENCY_POLICE": "Truck",
    "VEHICLE_TRAILER": "Truck",
    "VEHICLE_BICYCLE": "Cyclist",
    "VEHICLE_MOTORCYCLE": "Cyclist",
    "VEHICLE_BICYCLE_WITHOUT_RIDER": "Others",
    "HUMAN_PEDESTRIAN_ADULT": "Pedestrian",
    "HUMAN_PEDESTRIAN_CHILD": "Pedestrian",
    "HUMAN_PEDESTRIAN_CONSTRUCTION_WORKER": "Pedestrian",
    "HUMAN_PEDESTRIAN_PERSONAL_MOBILITY": "Pedestrian",
    "HUMAN_PEDESTRIAN_POLICE_OFFICER": "Pedestrian",
    "HUMAN_PEDESTRIAN_STROLLER": "Pedestrian",
    "HUMAN_PEDESTRIAN_WHEELCHAIR": "Pedestrian",
    "MOVABLE_OBJECT_TRAFFICCONE": "Others",
    "MOVABLE_OBJECT_BARRIER": "Others",
    "MOVABLE_OBJECT_PUSHABLE_PULLABLE": "Others",
    "MOVABLE_OBJECT_DEBRIS": "Others",
    "STATIC_OBJECT_BICYCLE_RACK": "Others",
    "GENERIC_OBJECT": "Others",
    "ANIMAL": "Others",
    "NUM_BOX_DETECTION_TYPES": None,  # sentinel, should never appear in data
    # --- DefaultBoxDetectionLabel ---
    "EGO": None,
    "VEHICLE": "Car",
    "TRAIN": "Truck",
    "TWO_WHEELER": "Cyclist",
    "PERSON": "Pedestrian",
    "TRAFFIC_SIGN": "Others",
    "TRAFFIC_CONE": "Others",
    "TRAFFIC_LIGHT": "Others",
    "BARRIER": "Others",
    "OTHER": "Others",
}


def object_name_to_cosmos(name):
    """Map a py123d object-class name to a cosmos bbox class.

    Uses the explicit table for known enum names; falls back to ordered keyword
    matching for unknown vocabularies. Returns None to drop the object.
    """
    n = str(name or "").strip().upper()
    if not n:
        return "Others"
    if n in EXPLICIT_NAME_TO_COSMOS:
        return EXPLICIT_NAME_TO_COSMOS[n]

    # keyword fallback (ordered so humans win over vehicle/material keywords)
    if n == "EGO":
        return None
    if "PEDESTRIAN" in n or "HUMAN" in n or n == "PERSON":
        return "Pedestrian"
    if "RACK" in n or "WITHOUT_RIDER" in n:  # static / parked, not a rider
        return "Others"
    if any(k in n for k in ("BICYCLE", "MOTORCYCLE", "CYCLE", "TWO_WHEELER")):
        return "Cyclist"
    if any(k in n for k in ("TRUCK", "BUS", "TRAILER", "CONSTRUCTION", "EMERGENCY")):
        return "Truck"
    if n == "CAR" or n == "AUTOMOBILE" or "VEHICLE" in n:
        return "Car"
    return "Others"


# --------------------------------------------------------------------------------------
# Arrow helpers (robust to exact column/metadata naming)
# --------------------------------------------------------------------------------------

def load_table(path: Path) -> pa.Table:
    """Load a py123d `.arrow` file, trying the common Arrow encodings."""
    path = str(path)
    last_err = None
    try:
        return feather.read_table(path)
    except Exception as e:  # noqa: BLE001
        last_err = e
    for opener in (pa.ipc.open_file, pa.ipc.open_stream):
        try:
            with pa.memory_map(path, "r") as src:
                return opener(src).read_all()
        except Exception as e:  # noqa: BLE001
            last_err = e
    raise RuntimeError(f"Could not read Arrow file {path}: {last_err}")


def get_metadata(table: pa.Table) -> dict:
    """Decode the schema-level metadata of a py123d Arrow table into a dict.

    py123d packs all per-stream metadata into a single ``metadata`` key whose
    value is a msgpack blob (camera intrinsics/width/height, scene location,
    lidar_to_imu_se3, ...). We unpack that blob; if it is absent we fall back to a
    best-effort str->str decode of the raw metadata.
    """
    md = table.schema.metadata or {}
    for k, v in md.items():
        ks = k.decode() if isinstance(k, (bytes, bytearray)) else k
        if ks == "metadata" and isinstance(v, (bytes, bytearray)) and msgpack is not None:
            try:
                decoded = msgpack.unpackb(v, raw=False, strict_map_key=False)
                if isinstance(decoded, dict):
                    return decoded
            except Exception:  # noqa: BLE001
                pass

    out = {}
    for k, v in md.items():
        ks = k.decode() if isinstance(k, (bytes, bytearray)) else k
        try:
            vs = v.decode() if isinstance(v, (bytes, bytearray)) else v
        except Exception:  # noqa: BLE001
            vs = v
        out[ks] = vs
    return out


def find_column(table: pa.Table, suffix: str):
    """Return the first column whose name equals or ends with `suffix` (e.g. 'imu_se3')."""
    for name in table.column_names:
        if name == suffix or name.endswith("." + suffix) or name.endswith(suffix):
            return name
    return None


def column_or_die(table: pa.Table, suffix: str, ctx: str):
    name = find_column(table, suffix)
    if name is None:
        raise KeyError(f"{ctx}: could not find a column ending with '{suffix}'. "
                       f"Available columns: {table.column_names}")
    return name


def meta_get(md: dict, *candidates):
    """Return the first metadata value whose key matches/contains one of the candidates."""
    if not isinstance(md, dict):
        return None
    for cand in candidates:
        if cand in md:
            return md[cand]
    for cand in candidates:
        for k, v in md.items():
            if isinstance(k, str) and cand in k:
                return v
    return None


def meta_get_nested(md, key):
    """Find `key` anywhere in a (possibly nested) decoded-metadata dict.

    py123d nests sensor metadata one level deep, keyed by sensor id, e.g. the
    lidar metadata is ``{"2": {"lidar_name": ..., "lidar_to_imu_se3": [...]}}``.
    """
    if not isinstance(md, dict):
        return None
    if key in md:
        return md[key]
    for v in md.values():
        if isinstance(v, dict):
            found = meta_get_nested(v, key)
            if found is not None:
                return found
    return None


def parse_number_list(raw):
    """Parse a metadata value that encodes a list of numbers (list, JSON, or repr)."""
    if raw is None:
        return None
    if isinstance(raw, (list, tuple)):
        return list(raw)
    s = str(raw).strip()
    try:
        return list(json.loads(s))
    except Exception:  # noqa: BLE001
        return list(ast.literal_eval(s))


def se3_to_matrix(se3) -> np.ndarray:
    """Convert a py123d PoseSE3 = [x, y, z, qw, qx, qy, qz] to a 4x4 matrix."""
    vals = [float(v) for v in se3[:7]]
    x, y, z, qw, qx, qy, qz = vals
    rot = R.from_quat([qx, qy, qz, qw]).as_matrix()  # scipy uses scalar-last order
    m = np.eye(4, dtype=np.float64)
    m[:3, :3] = rot
    m[:3, 3] = [x, y, z]
    return m


def camera_to_world_opencv(c2w: np.ndarray) -> np.ndarray:
    """Return camera_to_world in the OpenCV convention expected by cosmos.

    py123d normalizes every dataset's camera poses to its default convention
    ``pZmYpX`` (+Z forward, -Y up, +X right) == OpenCV/COLMAP
    (see py123d/parser/utils/sensor_utils/camera_conventions.py), which is exactly
    what the cosmos PinholeCamera expects, so `camera_to_global_se3` needs NO axis
    remap (unlike the Waymo converter, whose extrinsics are FLU).
    """
    return c2w


# --------------------------------------------------------------------------------------
# Label enum resolution
# --------------------------------------------------------------------------------------

_LABEL_ID_TO_NAME_CACHE = {}


def resolve_label_id_to_name(box_table):
    """Build an {int label -> NAME str} map for the box detection labels.

    py123d's nuScenes data encodes labels as integers from
    ``py123d.parser.registry.NuScenesBoxDetectionLabel``. Resolution order:
      1. the enum named in the box arrow metadata (``box_detection_label_class``),
         if it resolves to an actual enum class / dict;
      2. the installed py123d enum (import at runtime, so it tracks the version);
      3. the hardcoded NUSCENES_LABEL_ID_TO_NAME table (py123d is often NOT
         importable in the render/convert env, so this is the usual path).
    """
    import enum as _enum

    def enum_to_map(enum_cls):
        return {int(m.value): m.name for m in enum_cls}

    # 1) enum declared in the metadata (value may be a class, a name, or a dict)
    md = get_metadata(box_table)
    decl = meta_get(md, "box_detection_label_class", "label_class_enum_name", "label_class")
    if isinstance(decl, type) and issubclass(decl, _enum.Enum):
        return enum_to_map(decl)
    if isinstance(decl, dict):
        try:
            return {int(k): str(v) for k, v in decl.items()}
        except Exception:  # noqa: BLE001
            pass
    decl_name = decl if isinstance(decl, str) else None

    cache_key = decl_name or "<default>"
    if cache_key in _LABEL_ID_TO_NAME_CACHE:
        return _LABEL_ID_TO_NAME_CACHE[cache_key]

    # 2) import a known py123d enum (version-matched)
    candidates = []
    if decl_name:
        candidates.append(("py123d.parser.registry", decl_name))
    candidates.append(("py123d.parser.registry", "NuScenesBoxDetectionLabel"))
    for module_name, class_name in candidates:
        try:
            mod = importlib.import_module(module_name)
            enum_cls = getattr(mod, class_name, None)
            if isinstance(enum_cls, type) and issubclass(enum_cls, _enum.Enum) and len(list(enum_cls)) > 3:
                m = enum_to_map(enum_cls)
                _LABEL_ID_TO_NAME_CACHE[cache_key] = m
                return m
        except Exception:  # noqa: BLE001
            continue

    # 3) hardcoded verified table (the common case)
    _LABEL_ID_TO_NAME_CACHE[cache_key] = dict(NUSCENES_LABEL_ID_TO_NAME)
    return _LABEL_ID_TO_NAME_CACHE[cache_key]


# --------------------------------------------------------------------------------------
# Pose interpolation (source FPS -> 30Hz, contiguous indices)
# --------------------------------------------------------------------------------------

def interpolate_pose(prev_pose: np.ndarray, next_pose: np.ndarray, t: float) -> np.ndarray:
    """Linear interpolation for translation, SLERP for rotation (matches bbox_utils)."""
    prev_pose = np.asarray(prev_pose)
    next_pose = np.asarray(next_pose)
    translation = (1 - t) * prev_pose[:3, 3] + t * next_pose[:3, 3]
    rotations = R.from_matrix(np.stack([prev_pose[:3, :3], next_pose[:3, :3]]))
    rotation = Slerp([0, 1], rotations)(t)
    out = np.eye(4)
    out[:3, :3] = rotation.as_matrix()
    out[:3, 3] = translation
    return out


def densify_poses(source_mats, scale: int):
    """Densify per-source-frame 4x4 poses to a contiguous 30Hz timeline.

    Mirrors `convert_waymo_pose`: source frame i lands at index i*scale, the
    intermediate indices are interpolated, and two extra frames are extrapolated
    at the end so the clip length is a clean multiple of `scale`.

    Returns (dict {frame_idx: 4x4}, last_frame_idx).
    """
    dense = {}
    n = len(source_mats)
    for i, m in enumerate(source_mats):
        dense[i * scale] = np.asarray(m, dtype=np.float64)

    max_src_idx = (n - 1) * scale
    for t in range(max_src_idx):
        if t in dense:
            continue
        prev_idx = (t // scale) * scale
        next_idx = prev_idx + scale
        frac = (t - prev_idx) / scale
        dense[t] = interpolate_pose(dense[prev_idx], dense[next_idx], frac)

    # extrapolate the last two frames (translation only), as in the Waymo converter
    if max_src_idx >= 1:
        motion = dense[max_src_idx] - dense[max_src_idx - 1]
        motion[:3, :3] = 0
        dense[max_src_idx + 1] = dense[max_src_idx] + motion
        dense[max_src_idx + 2] = dense[max_src_idx] + 2 * motion
        last_idx = max_src_idx + 2
    else:
        last_idx = max_src_idx
    return dense, last_idx


# --------------------------------------------------------------------------------------
# Minimal WKB parser (avoids a hard shapely dependency so the converter can run in the
# same environment as the renderer).
# --------------------------------------------------------------------------------------

def _wkb_header(buf, off):
    endian = "<" if buf[off] == 1 else ">"
    off += 1
    (gtype,) = struct.unpack_from(endian + "I", buf, off)
    off += 4
    has_z = False
    base = gtype
    if base & 0x80000000:  # EWKB Z flag
        has_z = True
        base &= 0xFF
    if base >= 1000:  # ISO WKB (Z geometries live in the 1000s)
        if 1000 <= base < 2000:
            has_z = True
        base %= 1000
    return endian, base, has_z, off


def _wkb_ring(buf, off, endian, has_z):
    (npts,) = struct.unpack_from(endian + "I", buf, off)
    off += 4
    dim = 3 if has_z else 2
    coords = struct.unpack_from(endian + ("d" * dim * npts), buf, off)
    off += 8 * dim * npts
    pts = [coords[i * dim : i * dim + dim] for i in range(npts)]
    return pts, off


def parse_wkb_geometry(buf):
    """Parse a WKB blob into a list of rings; each ring is a list of (x, y[, z]).

    Supports Point/LineString/Polygon and their Multi* variants, covering the
    nuScenes lane/road-edge (LineString) and crosswalk (Polygon) layers.
    """
    buf = bytes(buf)
    endian, base, has_z, off = _wkb_header(buf, 0)
    rings = []
    if base == 1:  # Point
        dim = 3 if has_z else 2
        coords = struct.unpack_from(endian + ("d" * dim), buf, off)
        rings.append([coords])
    elif base == 2:  # LineString
        pts, off = _wkb_ring(buf, off, endian, has_z)
        rings.append(pts)
    elif base == 3:  # Polygon
        (nrings,) = struct.unpack_from(endian + "I", buf, off)
        off += 4
        for _ in range(nrings):
            pts, off = _wkb_ring(buf, off, endian, has_z)
            rings.append(pts)
    elif base in (4, 5, 6, 7):  # Multi(Point|LineString|Polygon) / GeometryCollection
        (ngeom,) = struct.unpack_from(endian + "I", buf, off)
        off += 4
        for _ in range(ngeom):
            e2, b2, z2, off = _wkb_header(buf, off)
            if b2 == 1:
                dim = 3 if z2 else 2
                coords = struct.unpack_from(e2 + ("d" * dim), buf, off)
                off += 8 * dim
                rings.append([coords])
            elif b2 == 2:
                pts, off = _wkb_ring(buf, off, e2, z2)
                rings.append(pts)
            elif b2 == 3:
                (nrings,) = struct.unpack_from(e2 + "I", buf, off)
                off += 4
                for _ in range(nrings):
                    pts, off = _wkb_ring(buf, off, e2, z2)
                    rings.append(pts)
    return rings


# --------------------------------------------------------------------------------------
# Per-stream conversion
# --------------------------------------------------------------------------------------

def read_camera_intrinsics(cam_table):
    """Return (fx, fy, cx, cy, w, h) from a py123d camera arrow's schema metadata.

    py123d stores the intrinsics as [fx, fy, cx, cy, skew]; we also accept a
    flattened 3x3 K matrix ([fx, skew, cx, 0, fy, cy, 0, 0, 1]).
    """
    md = get_metadata(cam_table)
    K = parse_number_list(meta_get(md, "intrinsics", "intrinsic", "camera_matrix"))
    if K is None:
        raise KeyError(f"camera arrow has no 'intrinsics' metadata; keys={list(md.keys())}")
    # flatten in case the matrix is stored nested ([[...],[...],[...]])
    K = list(np.asarray(K, dtype=float).reshape(-1))
    if len(K) == 9:           # flattened 3x3
        fx, cx, fy, cy = K[0], K[2], K[4], K[5]
    elif len(K) >= 4:         # [fx, fy, cx, cy, (skew)]
        fx, fy, cx, cy = K[0], K[1], K[2], K[3]
    else:
        raise ValueError(f"unexpected intrinsics length {len(K)}: {K}")
    w = meta_get(md, "width", "image_width")
    h = meta_get(md, "height", "image_height")
    if w is None or h is None:
        raise KeyError(f"camera arrow missing width/height metadata; keys={list(md.keys())}")
    return float(fx), float(fy), float(cx), float(cy), int(float(w)), int(float(h))


def convert_intrinsics(output_root, clip_id, scene_dir, cameras):
    """Write pinhole_intrinsic/<clip_id>.tar from the camera arrow metadata."""
    sample = {"__key__": clip_id}
    for cam in cameras:
        cam_file = scene_dir / f"camera.{CAMERA_TO_PY123D[cam]}.arrow"
        fx, fy, cx, cy, w, h = read_camera_intrinsics(load_table(cam_file))
        sample[f"pinhole_intrinsic.{cam}.npy"] = np.array([fx, fy, cx, cy, w, h], dtype=np.float64)
    write_to_tar(sample, output_root / "pinhole_intrinsic" / f"{clip_id}.tar")


def convert_poses(output_root, clip_id, scene_dir, cameras, scale):
    """Write pose/<clip_id>.tar (camera-to-world, OpenCV) and vehicle_pose/<clip_id>.tar."""
    # ego / vehicle pose
    ego_tbl = load_table(scene_dir / "ego_state_se3.arrow")
    ego_col = column_or_die(ego_tbl, "imu_se3", "ego_state_se3.arrow")
    ego_mats = [se3_to_matrix(s) for s in ego_tbl.column(ego_col).to_pylist()]
    ego_dense, _ = densify_poses(ego_mats, scale)

    vehicle_sample = {"__key__": clip_id}
    for idx, mat in ego_dense.items():
        vehicle_sample[f"{idx:06d}.vehicle_pose.npy"] = mat
    write_to_tar(vehicle_sample, output_root / "vehicle_pose" / f"{clip_id}.tar")

    # camera poses (all selected cameras share one tar), in OpenCV convention
    pose_sample = {"__key__": clip_id}
    for cam in cameras:
        cam_tbl = load_table(scene_dir / f"camera.{CAMERA_TO_PY123D[cam]}.arrow")
        col = column_or_die(cam_tbl, "camera_to_global_se3", f"camera.{CAMERA_TO_PY123D[cam]}.arrow")
        cam_mats = [camera_to_world_opencv(se3_to_matrix(s)) for s in cam_tbl.column(col).to_pylist()]
        cam_dense, _ = densify_poses(cam_mats, scale)
        for idx, mat in cam_dense.items():
            pose_sample[f"{idx:06d}.pose.{cam}.npy"] = mat
    write_to_tar(pose_sample, output_root / "pose" / f"{clip_id}.tar")


def convert_bboxes(output_root, clip_id, scene_dir, scale):
    """Write all_object_info/<clip_id>.tar at the source-frame indices (i*scale)."""
    tbl = load_table(scene_dir / "box_detections_se3.arrow")
    cbb = column_or_die(tbl, "bounding_box_se3", "box_detections_se3.arrow")
    ctr = find_column(tbl, "track_token")
    cla = find_column(tbl, "label")
    cve = find_column(tbl, "velocity_3d")

    label_id_to_name = resolve_label_id_to_name(tbl)

    bb_col = tbl.column(cbb).to_pylist()
    track_col = tbl.column(ctr).to_pylist() if ctr else [None] * len(bb_col)
    label_col = tbl.column(cla).to_pylist() if cla else [None] * len(bb_col)
    vel_col = tbl.column(cve).to_pylist() if cve else [None] * len(bb_col)

    def label_to_cosmos(label):
        name = label
        if isinstance(label, (int, np.integer)) and int(label) in label_id_to_name:
            name = label_id_to_name[int(label)]
        return object_name_to_cosmos(name)

    sample = {"__key__": clip_id}
    for i in range(len(bb_col)):
        frame_idx = i * scale
        frame_objects = {}
        boxes = bb_col[i] or []
        tracks = track_col[i] or []
        labels = label_col[i] or []
        vels = vel_col[i] or []
        for j, box in enumerate(boxes):
            object_type = label_to_cosmos(labels[j] if j < len(labels) else "")
            if object_type is None:  # e.g. the EGO vehicle
                continue
            box = [float(v) for v in box]
            object_to_world = se3_to_matrix(box[:7])
            length, width, height = box[7], box[8], box[9]

            track_id = tracks[j] if j < len(tracks) and tracks[j] else f"obj_{i}_{j}"

            vel = vels[j] if j < len(vels) and vels[j] is not None else [0.0, 0.0, 0.0]
            speed = float(np.linalg.norm(np.nan_to_num(np.array(vel, dtype=np.float64))))

            frame_objects[str(track_id)] = {
                "object_to_world": object_to_world.tolist(),
                "object_lwh": [length, width, height],
                "object_is_moving": bool(speed > MIN_MOVING_SPEED),
                "object_type": object_type,
            }
        sample[f"{frame_idx:06d}.all_object_info.json"] = frame_objects
    write_to_tar(sample, output_root / "all_object_info" / f"{clip_id}.tar")


def _layer_to_cosmos(layer_value):
    if isinstance(layer_value, str):
        return LAYER_NAME_TO_COSMOS.get(layer_value.strip().upper())
    try:
        return LAYER_ENUM_TO_COSMOS.get(int(layer_value))
    except (TypeError, ValueError):
        return None


def _decode_features(blob):
    """Decode a py123d map `features` cell (msgpack dict) into a plain dict.

    Returns {} when the cell is empty or cannot be decoded.
    """
    if blob is None or msgpack is None:
        return {}
    try:
        d = msgpack.unpackb(bytes(blob), raw=False, strict_map_key=False)
        return d if isinstance(d, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def _laneline_style_attributes(features):
    """Build the cosmos world_scenario `colors`/`styles` attribute list for a laneline.

    The world_scenario laneline renderer (utils/laneline_utils.py) reads
    attributes named 'colors' and 'styles', each an enumsList whose first element
    is e.g. 'WHITE' / 'SOLID_SINGLE', and looks up
    config/world_scenario_laneline_config.json under "<COLOR> <STYLE>".
    """
    rlt = features.get("road_line_type")
    try:
        rlt = int(rlt)
    except (TypeError, ValueError):
        rlt = None
    color, style = ROAD_LINE_TYPE_TO_STYLE.get(rlt, DEFAULT_LANELINE_STYLE)
    return [
        {"name": "colors", "enumsList": {"enumsList": [color]}},
        {"name": "styles", "enumsList": {"enumsList": [style]}},
    ]


def _ego_trajectory_xy(scene_dir):
    """Return the ego XY trajectory (N, 2) from ego_state_se3.arrow, or None."""
    try:
        ego_tbl = load_table(scene_dir / "ego_state_se3.arrow")
        ego_col = column_or_die(ego_tbl, "imu_se3", "ego_state_se3.arrow")
        rows = ego_tbl.column(ego_col).to_pylist()
        return np.array([[float(r[0]), float(r[1])] for r in rows], dtype=np.float64)
    except Exception:  # noqa: BLE001
        return None


def _ring_near_trajectory(ring, traj_xy, radius):
    """True if any vertex of `ring` is within `radius` metres of the ego trajectory.

    The map arrow holds the WHOLE location map; without this crop, far-away
    polygons (esp. crosswalk surfaces) project as large colored areas with no
    real object in view. Mirrors the clip-local map the Waymo converter writes.
    """
    if traj_xy is None or radius is None:
        return True
    pts = np.asarray(ring, dtype=np.float64)[:, :2]  # (V, 2)
    # min distance from any ring vertex to any trajectory point
    d2 = np.min(np.sum((pts[:, None, :] - traj_xy[None, :, :]) ** 2, axis=2))
    return d2 <= radius * radius


def convert_hdmap(output_root, clip_id, scene_dir, py123d_root, map_crop_radius=75.0):
    """Write 3d_lanelines / 3d_road_boundaries / 3d_crosswalks tars from the map arrow.

    Only map features within `map_crop_radius` metres of the ego trajectory are
    kept (set to None to disable cropping and emit the whole location map).
    nuScenes maps are 2D here, so z is set to 0.0 for every vertex.
    """
    traj_xy = _ego_trajectory_xy(scene_dir) if map_crop_radius else None
    sync_md = get_metadata(load_table(scene_dir / "sync.arrow"))
    location = meta_get(sync_md, "location", "map_location", "map_name")
    if not location:
        cprint(f"  [hdmap] no location metadata for {clip_id} (keys={list(sync_md.keys())}); skipping HD map", "yellow")
        return

    location = str(location).strip()
    map_file = py123d_root / "maps" / "nuscenes" / f"nuscenes_{location}.arrow"
    if not map_file.exists():
        cprint(f"  [hdmap] map file not found: {map_file}; skipping HD map", "yellow")
        return

    tbl = load_table(map_file)
    layer_col = find_column(tbl, "map_layer") or find_column(tbl, "layer_name") or find_column(tbl, "layer")
    wkb_col_name = find_column(tbl, "wkb")
    if layer_col is None or wkb_col_name is None:
        cprint(f"  [hdmap] map arrow missing layer/wkb columns (have {tbl.column_names}); skipping", "yellow")
        return

    layer_values = tbl.column(layer_col).to_pylist()
    wkb_values = tbl.column(wkb_col_name).to_pylist()
    feat_col = find_column(tbl, "features")
    feat_values = tbl.column(feat_col).to_pylist() if feat_col else [None] * len(layer_values)

    # collect (vertices, attributes) per cosmos layer; attributes only used for lanelines
    cosmos_to_features = {name: [] for name in LAYER_NAME_TO_COSMOS.values()}
    for layer_value, wkb, feat_blob in zip(layer_values, wkb_values, feat_values):
        cosmos_name = _layer_to_cosmos(layer_value)
        if cosmos_name is None or wkb is None:
            continue
        try:
            rings = parse_wkb_geometry(wkb)
        except Exception as e:  # noqa: BLE001
            cprint(f"  [hdmap] failed to parse a {layer_value} geometry: {e}", "yellow")
            continue
        if not rings:
            continue
        attrs = None
        if cosmos_name == "lanelines":
            attrs = _laneline_style_attributes(_decode_features(feat_blob))
        if cosmos_name in COSMOS_POLYGON_NAMES:
            ring = rings[0]  # crosswalk exterior ring
            if len(ring) >= 3 and _ring_near_trajectory(ring, traj_xy, map_crop_radius):
                cosmos_to_features[cosmos_name].append(
                    ([[float(p[0]), float(p[1]), 0.0] for p in ring], attrs))
        else:
            for ring in rings:  # polylines (lanelines / road_boundaries)
                if len(ring) >= 2 and _ring_near_trajectory(ring, traj_xy, map_crop_radius):
                    cosmos_to_features[cosmos_name].append(
                        ([[float(p[0]), float(p[1]), 0.0] for p in ring], attrs))

    for cosmos_name, feats in cosmos_to_features.items():
        vertex_key = "surface" if cosmos_name in COSMOS_POLYGON_NAMES else "polyline3d"
        labels = []
        for geom, attrs in feats:
            shape3d = {vertex_key: {"vertices": geom}}
            if attrs is not None:
                # world_scenario laneline renderer reads colors/styles from here;
                # plain hdmap rendering ignores extra keys.
                shape3d["attributes"] = attrs
            labels.append({"labelData": {"shape3d": shape3d}})
        sample = {"__key__": clip_id, f"{cosmos_name}.json": {"labels": labels}}
        write_to_tar(sample, output_root / f"3d_{cosmos_name}" / f"{clip_id}.tar")
        cprint(f"  [hdmap] {cosmos_name}: {len(feats)} features", "cyan")


def _lidar_points_from_buffer(buf):
    pts = np.frombuffer(bytes(buf), dtype=np.float32)
    for ncol in (5, 4, 3):
        if pts.size % ncol == 0:
            return pts.reshape(-1, ncol)[:, :3].astype(np.float32)
    return None


def convert_lidar(output_root, clip_id, scene_dir, nuscenes_root, scale):
    """Write lidar_raw/<clip_id>.tar at the source-frame indices (i*scale).

    lidar_to_world = ego_to_world @ lidar_to_ego, where lidar_to_ego comes from
    the `lidar_to_imu_se3` schema metadata. py123d stores the point cloud as a
    path string in the ``lidar.lidar_merged.data`` column (older layouts may use
    a `relative_path` column or an inline binary blob); all three are handled.
    nuScenes `.pcd.bin` files are float32 (N, 5); we keep the first three columns.
    """
    lidar_tbl = load_table(scene_dir / "lidar.lidar_merged.arrow")
    lidar_md = get_metadata(lidar_tbl)
    lidar_se3 = parse_number_list(meta_get_nested(lidar_md, "lidar_to_imu_se3"))
    if lidar_se3 is None:
        cprint(f"  [lidar] no lidar_to_imu_se3 metadata; skipping lidar", "yellow")
        return
    lidar_to_ego = se3_to_matrix(lidar_se3)

    ego_tbl = load_table(scene_dir / "ego_state_se3.arrow")
    ego_col = column_or_die(ego_tbl, "imu_se3", "ego_state_se3.arrow")
    ego_mats = [se3_to_matrix(s) for s in ego_tbl.column(ego_col).to_pylist()]

    src_col = (find_column(lidar_tbl, "relative_path")
               or find_column(lidar_tbl, "data")
               or find_column(lidar_tbl, "path"))
    if src_col is None:
        cprint(f"  [lidar] no point-cloud column (have {lidar_tbl.column_names}); skipping lidar", "yellow")
        return
    entries = lidar_tbl.column(src_col).to_pylist()

    def load_xyz(entry):
        if entry is None:
            return None
        if isinstance(entry, str):  # path to a .pcd.bin
            p = Path(entry)
            if not p.is_absolute():
                p = nuscenes_root / entry
            if not p.exists():
                return "MISSING"
            return _lidar_points_from_buffer(np.fromfile(str(p), dtype=np.float32).tobytes())
        return _lidar_points_from_buffer(entry)  # inline binary blob

    sample = {"__key__": clip_id}
    n = min(len(entries), len(ego_mats))
    missing = 0
    for i in range(n):
        xyz = load_xyz(entries[i])
        if isinstance(xyz, str):  # "MISSING"
            missing += 1
            continue
        if xyz is None:
            cprint(f"  [lidar] unparseable point cloud for frame {i}; skipping frame", "yellow")
            continue
        lidar_to_world = (ego_mats[i] @ lidar_to_ego).astype(np.float64)
        sample[f"{i * scale:06d}.lidar_raw.npz"] = encode_dict_to_npz_bytes(
            {"xyz": xyz, "lidar_to_world": lidar_to_world}
        )
    if missing:
        cprint(f"  [lidar] {missing}/{n} lidar files missing under {nuscenes_root}", "yellow")
    write_to_tar(sample, output_root / "lidar_raw" / f"{clip_id}.tar")


# --------------------------------------------------------------------------------------
# Scene / split orchestration
# --------------------------------------------------------------------------------------

def detect_scale(split_name, source_fps, target_fps):
    """Return (scale, source_fps) and warn if this looks like native 2Hz nuScenes."""
    if source_fps is None:
        if "interpolated" in split_name:
            source_fps = 10
        else:
            source_fps = 2
            cprint(
                "This split appears to be native 2Hz nuScenes. For Cosmos rendering, "
                "py123d's interpolated 10Hz splits are recommended. Consider running:\n"
                "    py123d-conversion dataset=nuscenes-interpolated-mini",
                "yellow",
                attrs=["bold"],
            )
    if target_fps % source_fps != 0:
        raise ValueError(
            f"target_fps ({target_fps}) must be a multiple of source_fps ({source_fps})"
        )
    return target_fps // source_fps, source_fps


def convert_scene(scene_dir, output_root, clip_id, py123d_root, nuscenes_root,
                  cameras, scale, include_lidar, overwrite, map_crop_radius=75.0):
    pose_tar = output_root / "pose" / f"{clip_id}.tar"
    if pose_tar.exists() and not overwrite:
        cprint(f"Skipping {clip_id} (already converted; use --overwrite to redo)", "yellow")
        return

    cprint(f"==> Converting {clip_id}  (cameras={cameras}, scale={scale}, lidar={include_lidar})",
           "green", attrs=["bold"])
    convert_intrinsics(output_root, clip_id, scene_dir, cameras)
    convert_poses(output_root, clip_id, scene_dir, cameras, scale)
    convert_bboxes(output_root, clip_id, scene_dir, scale)
    convert_hdmap(output_root, clip_id, scene_dir, py123d_root, map_crop_radius=map_crop_radius)
    if include_lidar:
        convert_lidar(output_root, clip_id, scene_dir, nuscenes_root, scale)


def iter_scenes(split_dir, max_scenes, only_scenes=None):
    scenes = sorted(p for p in split_dir.iterdir() if p.is_dir())
    if only_scenes:
        wanted = set(only_scenes)
        scenes = [p for p in scenes if p.name in wanted]
    if max_scenes is not None and max_scenes > 0:
        scenes = scenes[:max_scenes]
    return scenes


def main():
    parser = argparse.ArgumentParser(
        description="Convert py123d nuScenes output into an RDS-HQ-like WebDataset for Cosmos.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--py123d-root", required=True, type=Path,
                        help="py123d_data root (contains logs/ and maps/)")
    parser.add_argument("--nuscenes-root", required=True, type=Path,
                        help="raw nuScenes root (contains samples/, sweeps/, ...)")
    parser.add_argument("--output-root", required=True, type=Path,
                        help="output root for the RDS-HQ-like tars")
    parser.add_argument("--splits", required=True, type=str,
                        help="comma-separated split names under py123d_root/logs, e.g. "
                             "nuscenes-interpolated-mini_train,nuscenes-interpolated-mini_val")
    parser.add_argument("--cameras", default="front", type=str,
                        help="comma-separated cosmos camera names "
                             f"(available: {','.join(CAMERA_TO_PY123D)})")
    parser.add_argument("--target-fps", default=30, type=int,
                        help="Cosmos input pose FPS (INPUT_POSE_FPS)")
    parser.add_argument("--source-fps", default=None, type=int,
                        help="py123d recording FPS; auto-detected from the split name if omitted "
                             "(10 for *interpolated* splits, 2 otherwise)")
    parser.add_argument("--max-scenes", default=None, type=int,
                        help="convert at most this many scenes per split (for debugging)")
    parser.add_argument("--scenes", default=None, type=str,
                        help="comma-separated scene names to convert (e.g. scene-0061,scene-0553); "
                             "default: all scenes in the split")
    lidar_grp = parser.add_mutually_exclusive_group()
    lidar_grp.add_argument("--include-lidar", dest="include_lidar", action="store_true",
                           help="also convert LiDAR point clouds")
    lidar_grp.add_argument("--no-lidar", dest="include_lidar", action="store_false",
                           help="skip LiDAR conversion (default)")
    parser.set_defaults(include_lidar=False)
    parser.add_argument("--overwrite", action="store_true",
                        help="re-convert scenes even if their pose tar already exists")
    parser.add_argument("--map-crop-radius", default=75.0, type=float,
                        help="keep only map features within this many metres of the ego "
                             "trajectory (the map arrow holds the whole location map). "
                             "Set <=0 to disable cropping and emit the full map.")
    args = parser.parse_args()
    map_crop_radius = args.map_crop_radius if args.map_crop_radius and args.map_crop_radius > 0 else None

    py123d_root = args.py123d_root.resolve()
    nuscenes_root = args.nuscenes_root.resolve()
    output_root = args.output_root.resolve()
    logs_root = py123d_root / "logs"

    cameras = [c.strip() for c in args.cameras.split(",") if c.strip()]
    for cam in cameras:
        if cam not in CAMERA_TO_PY123D:
            parser.error(f"unknown camera '{cam}'. Available: {','.join(CAMERA_TO_PY123D)}")

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    multi_split = len(splits) > 1

    if not logs_root.is_dir():
        parser.error(f"py123d logs root not found: {logs_root}")

    cprint(f"py123d-root  : {py123d_root}", "blue")
    cprint(f"nuscenes-root: {nuscenes_root}", "blue")
    cprint(f"output-root  : {output_root}", "blue")
    cprint(f"splits       : {splits}", "blue")
    cprint(f"cameras      : {cameras}", "blue")

    total_ok, total_fail = 0, 0
    for split in splits:
        split_dir = logs_root / split
        if not split_dir.is_dir():
            cprint(f"!! split not found, skipping: {split_dir}", "red")
            continue

        scale, source_fps = detect_scale(split, args.source_fps, args.target_fps)
        cprint(f"\n=== split {split}  (source_fps={source_fps} -> target_fps={args.target_fps}, scale={scale}) ===",
               "magenta", attrs=["bold"])

        only_scenes = [s.strip() for s in args.scenes.split(",")] if args.scenes else None
        scenes = iter_scenes(split_dir, args.max_scenes, only_scenes=only_scenes)
        cprint(f"Found {len(scenes)} scene(s) to convert", "blue")

        for scene_dir in tqdm(scenes, desc=f"converting {split}"):
            scene_name = scene_dir.name
            clip_id = f"{split}_{scene_name}" if multi_split else scene_name
            try:
                convert_scene(
                    scene_dir, output_root, clip_id, py123d_root, nuscenes_root,
                    cameras, scale, args.include_lidar, args.overwrite,
                    map_crop_radius=map_crop_radius,
                )
                total_ok += 1
            except Exception as e:  # noqa: BLE001
                total_fail += 1
                cprint(f"!! Failed to convert {clip_id}: {e}", "red")
                traceback.print_exc()

    cprint(f"\nDone. Converted {total_ok} scene(s), {total_fail} failure(s).", "green", attrs=["bold"])
    cprint(f"Output written under: {output_root}", "green")
    if total_fail:
        sys.exit(1)


if __name__ == "__main__":
    main()
