"""VoD single scan and anonymous detections. T_o_c maps camera to odometry."""

from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import yaml

# Add unmodified MCTrack repo to sys.path
MCTRACK_ROOT = Path(__file__).resolve().parents[2] / "outputs" / "external" / "MCTrack"
if str(MCTRACK_ROOT) not in sys.path:
    sys.path.insert(0, str(MCTRACK_ROOT))

from tracker.base_tracker import Base3DTracker  # noqa: E402
from tracker.bbox import BBox  # noqa: E402
from tracker.frame import Frame  # noqa: E402

from src.fusion.selective import unwrap_angles_around_center  # noqa: E402

ROOT = MCTRACK_ROOT.parent / "4D_Radar_MOT"


def get_vod_root():
    return Path(os.environ["VOD_DATA_ROOT"])


def load_pose_odom_to_cam(vod_root: Path, fid: str) -> np.ndarray:
    """Parse NDJSON pose/{fid}.json and return 4x4 T_{odom <- cam}."""
    pose_path = (
        vod_root
        / "view_of_delft_PUBLIC"
        / "lidar"
        / "training"
        / "pose"
        / f"{fid}.json"
    )
    merged = {}
    for line in pose_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            merged.update(json.loads(line))
    return np.array(merged["odomToCamera"], dtype=np.float64).reshape(4, 4)


def load_calib_tr_velo_to_cam(calib_path: Path) -> np.ndarray:
    """Parse KITTI-format calib file and return 4x4 T_{cam <- sensor}."""
    for line in calib_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("Tr_velo_to_cam:"):
            vals = [float(x) for x in line.split(":", 1)[1].split()]
            T = np.eye(4, dtype=np.float64)
            T[:3, :4] = np.array(vals, dtype=np.float64).reshape(3, 4)
            return T
    raise ValueError(f"Tr_velo_to_cam not found in {calib_path}")


def load_lidar_points(vod_root: Path, fid: str) -> np.ndarray:
    """Load single-scan LiDAR point cloud (N, 4): [x, y, z, intensity]."""
    p = (
        vod_root
        / "view_of_delft_PUBLIC"
        / "lidar"
        / "training"
        / "velodyne"
        / f"{fid}.bin"
    )
    return np.fromfile(p, dtype=np.float32).reshape(-1, 4)


def load_radar_single_scan(vod_root: Path, fid: str) -> np.ndarray:
    """Load single-scan 4D radar point cloud (N, 7): [x, y, z, RCS, v_r, v_r_comp, time]."""
    p = (
        vod_root
        / "view_of_delft_PUBLIC"
        / "radar"
        / "training"
        / "velodyne"
        / f"{fid}.bin"
    )
    pts = np.fromfile(p, dtype=np.float32).reshape(-1, 7)
    if np.any(pts[:, 6] != 0):
        raise ValueError("Expected single scan")
    return pts


@dataclass
class VodCarObject:
    fid: str
    score: float
    bbox2d: List[float]
    h: float
    w: float
    l: float
    x_cam: float
    y_cam: float
    z_cam: float
    ry_cam: float
    center_odom: np.ndarray  # (3,)
    yaw_odom: float
    dist_range: float  # horizontal distance in camera frame hypot(x, z)


def make_box(fid, T, h, w, l, x, y, z, ry, score=0.95, offset=None):
    center = (T @ [x, y - h / 2, z, 1])[:3]
    if offset is not None:
        center[:2] += offset
        x, y, z = np.linalg.solve(T, np.r_[center, 1])[:3]
        y += h / 2
    direction = T[:3, :3] @ [math.cos(ry), 0, -math.sin(ry)]
    return VodCarObject(
        fid,
        score,
        [0.0] * 4,
        h,
        w,
        l,
        x,
        y,
        z,
        ry,
        center,
        math.atan2(direction[1], direction[0]),
        math.hypot(x, z),
    )


def smurf_boxes(data, fid, T, C):
    # Public *_smurf.json stores detections in a historically named GT field.
    rows = data["ground_truth_bboxes_hwlxyza"].get(fid, {}).get("car", [])
    scores = data["bboxes_score"].get(fid, {}).get("car", [])
    return [
        make_box(fid, T, h, w, l, *(C @ [x, y, z, 1])[:3], -yaw - math.pi / 2, score)
        for (h, w, l, x, y, z, yaw), score in zip(rows, scores, strict=True)
    ]


def oracle_boxes(root, fid, T, noise, rng):
    lines = (
        (root / "label_2_with_track_ids" / "label_2" / f"{fid}.txt")
        .read_text()
        .splitlines()
    )
    return [
        make_box(fid, T, *map(float, row[8:15]), offset=rng.normal(0, noise, 2))
        for row in map(str.split, lines)
        if row and row[0] == "Car"
    ]


def associate_radar_points_and_box_arc(
    obj: VodCarObject,
    radar_pts: np.ndarray,
    T_cam_radar: np.ndarray,
    T_odom_cam: np.ndarray,
    margin_xyz: float = 0.30,
) -> Dict[str, object]:
    """
    Geometrically associate single-scan radar points to a 3D LiDAR box (in camera frame)
    and compute:
      - phi_odom: unwrapped horizontal LOS azimuths in global odom XY (rad)
      - d_comp: single-scan ego-compensated radial Doppler v_r_compensated (m/s)
      - D_box: independent geometric angular width upper bound from expanded LiDAR box corners (rad)
      - center_az_odom: box-center LOS azimuth in global odom XY (rad)
      - radar_pts_sel: matched raw radar points (M, 7)
    """
    T_odom_radar = T_odom_cam @ T_cam_radar
    R_odom_radar = T_odom_radar[:3, :3]
    T_radar_cam = np.linalg.inv(T_cam_radar)

    # Box 8 corners (expanded by margin_xyz) in camera frame -> radar frame -> independent D_box
    hl = 0.5 * obj.l + margin_xyz
    hw = 0.5 * obj.w + margin_xyz
    hh = 0.5 * obj.h + margin_xyz
    cy, sy = math.cos(obj.ry_cam), math.sin(obj.ry_cam)
    corners_cam = []
    for sx in (-hl, hl):
        for sz in (-hw, hw):
            for sy_v in (-hh, hh):
                cx = obj.x_cam + cy * sx + sy * sz
                cy_c = (obj.y_cam - 0.5 * obj.h) + sy_v
                cz = obj.z_cam - sy * sx + cy * sz
                corners_cam.append([cx, cy_c, cz, 1.0])
    corners_cam = np.array(corners_cam, dtype=np.float64)
    corners_rad = (T_radar_cam @ corners_cam.T).T[:, :3]
    c_box_rad = (
        T_radar_cam @ np.array([obj.x_cam, obj.y_cam - 0.5 * obj.h, obj.z_cam, 1.0])
    )[:3]

    # Box center LOS in odom XY
    u_c_r3 = c_box_rad / max(float(np.linalg.norm(c_box_rad)), 1e-6)
    u_c_o3 = R_odom_radar @ u_c_r3
    center_az_odom = math.atan2(float(u_c_o3[1]), float(u_c_o3[0]))

    # Independent LiDAR angular sector width D_box in radar horizontal plane
    az_c_rad = math.atan2(float(c_box_rad[1]), float(c_box_rad[0]))
    corner_az_rad = unwrap_angles_around_center(
        np.arctan2(corners_rad[:, 1], corners_rad[:, 0]), center_angle=az_c_rad
    )
    D_box = float(
        np.clip(np.max(corner_az_rad) - np.min(corner_az_rad), 0.005, math.pi - 0.05)
    )

    # Transform radar points to camera frame & filter inside expanded 3D box
    if radar_pts.shape[0] == 0:
        return {
            "phi_odom": np.empty(0, dtype=np.float64),
            "d_comp": np.empty(0, dtype=np.float64),
            "D_box": D_box,
            "center_az_odom": center_az_odom,
            "radar_pts_sel": np.empty((0, 7), dtype=np.float32),
            "raw_spread_rad": 0.0,
            "raw_S": 0.0,
        }

    pts_h = np.hstack(
        [
            radar_pts[:, :3].astype(np.float64),
            np.ones((radar_pts.shape[0], 1), dtype=np.float64),
        ]
    )
    pts_cam = (T_cam_radar @ pts_h.T).T[:, :3]

    dx = pts_cam[:, 0] - obj.x_cam
    dy = pts_cam[:, 1] - (obj.y_cam - 0.5 * obj.h)
    dz = pts_cam[:, 2] - obj.z_cam
    lx = cy * dx - sy * dz
    lz = sy * dx + cy * dz
    mask = (np.abs(lx) <= hl) & (np.abs(lz) <= hw) & (np.abs(dy) <= hh)
    sel = radar_pts[mask]

    if sel.shape[0] == 0:
        return {
            "phi_odom": np.empty(0, dtype=np.float64),
            "d_comp": np.empty(0, dtype=np.float64),
            "D_box": D_box,
            "center_az_odom": center_az_odom,
            "radar_pts_sel": sel,
            "raw_spread_rad": 0.0,
            "raw_S": 0.0,
        }

    p_r = sel[:, :3].astype(np.float64)
    r_norm = np.maximum(np.linalg.norm(p_r, axis=1, keepdims=True), 1e-6)
    u_r3 = p_r / r_norm
    u_o3 = (R_odom_radar @ u_r3.T).T
    phi_odom = unwrap_angles_around_center(
        np.arctan2(u_o3[:, 1], u_o3[:, 0]), center_angle=center_az_odom
    )
    d_comp = sel[:, 5].astype(np.float64)

    phi_c = phi_odom - np.mean(phi_odom)
    raw_spread_rad = (
        float(np.max(phi_odom) - np.min(phi_odom)) if phi_odom.size >= 2 else 0.0
    )
    raw_S = float(np.dot(phi_c, phi_c))

    return {
        "phi_odom": phi_odom,
        "d_comp": d_comp,
        "D_box": D_box,
        "center_az_odom": center_az_odom,
        "radar_pts_sel": sel,
        "raw_spread_rad": raw_spread_rad,
        "raw_S": raw_S,
    }


def make_mctrack_kitti_cfg(use_rv_matching: bool = False) -> dict:
    """Load unmodified MCTrack config/kitti.yaml and optionally toggle RV matching."""
    cfg_path = MCTRACK_ROOT / "config" / "kitti.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["IS_RV_MATCHING"] = bool(use_rv_matching)
    return cfg


def build_mctrack_frame(frame_idx, fid, objs):
    frame = Frame(frame_id=frame_idx, cur_sample_token=fid, timestamp=frame_idx * 0.1)

    for det_idx, obj in enumerate(objs):
        c_odom = obj.center_odom.copy()
        qw = math.cos(0.5 * obj.yaw_odom)
        qz = math.sin(0.5 * obj.yaw_odom)
        bbox_dict = {
            "category": "car",
            "detection_score": obj.score,
            "lwh": [obj.l, obj.w, obj.h],
            "global_xyz": c_odom.tolist(),
            "global_orientation": [qw, 0.0, 0.0, qz],
            "global_yaw": float(obj.yaw_odom),
            "global_velocity": [0.0, 0.0],
            "global_acceleration": [0.0, 0.0],
            "bbox_image": {"camera_type": "CAM_FRONT", "x1y1x2y2": obj.bbox2d},
        }
        bb = BBox(frame_idx, bbox_dict)
        # Attach det_idx ONLY for matching back to the same frame's radar association (not GT track_id!)
        bb._vod_det_idx = det_idx
        frame.bboxes.append(bb)

    return frame
