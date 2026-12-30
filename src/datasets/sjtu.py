"""SJTU schema §2. Use explicit names, never calibration array indices."""

from pathlib import Path
from typing import Tuple, List
import json
import os
import numpy as np
from scipy.spatial.transform import Rotation


def parse_pcd_fast(path: Path) -> Tuple[List[str], np.ndarray]:
    """Parse ASCII or binary PCD file into (fields, float64 NxD array)."""
    raw = path.read_bytes()
    header_end = raw.find(b"DATA ")
    nl = raw.find(b"\n", header_end)
    header_lines = raw[:nl].decode("utf-8", errors="ignore").splitlines()
    fields, sizes, types, count = [], [], [], []
    data_mode = "ascii"
    n_pts = 0
    for line in header_lines:
        parts = line.strip().split()
        if not parts:
            continue
        k = parts[0].upper()
        if k == "FIELDS":
            fields = parts[1:]
        elif k == "SIZE":
            sizes = [int(x) for x in parts[1:]]
        elif k == "TYPE":
            types = parts[1:]
        elif k == "COUNT":
            count = [int(x) for x in parts[1:]]
        elif k == "POINTS":
            n_pts = int(parts[1])
        elif k == "DATA":
            data_mode = parts[1].lower()
    if n_pts == 0:
        return fields, np.empty((0, len(fields)), dtype=np.float64)
    body = raw[nl + 1 :]
    if data_mode == "ascii":
        arr = np.loadtxt(
            body.decode("utf-8", errors="ignore").splitlines(), dtype=np.float64
        )
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return fields, arr
    elif data_mode == "binary":
        dtype_list = []
        tmap = {
            ("F", 4): "<f4",
            ("F", 8): "<f8",
            ("I", 1): "<i1",
            ("I", 2): "<i2",
            ("I", 4): "<i4",
            ("U", 1): "<u1",
            ("U", 2): "<u2",
            ("U", 4): "<u4",
        }
        for i, (f, sz, tp) in enumerate(zip(fields, sizes, types)):
            cnt = count[i] if i < len(count) else 1
            dt = tmap.get((tp.upper(), sz), "<f4")
            dtype_list.append((f, dt) if cnt == 1 else (f, dt, (cnt,)))
        rec = np.frombuffer(
            body[: n_pts * np.dtype(dtype_list).itemsize], dtype=np.dtype(dtype_list)
        )
        cols = [rec[f].astype(np.float64).ravel() for f in fields]
        return fields, np.column_stack(cols)
    raise ValueError(f"Unsupported PCD mode: {data_mode}")


NAMES = "RadarFrontLeft RadarLeftFront RadarLeftRear RadarRearLeft RadarFrontRight RadarRightFront RadarRightRear RadarRearRight".split()


def frames(stride=1):
    root = Path(os.environ["SJTU_DATA_ROOT"])
    ext = {
        r["name"]: r["extrinsic_param"]
        for r in json.loads((root / "calibration.json").read_text())["radar"]
    }
    streams = []
    for i, name in enumerate(NAMES, 1):
        files = sorted(
            (root / "20241205_radar_pcd" / f"20241205160828_radar{i}").glob("*.pcd")
        )
        if not files:
            raise FileNotFoundError(name)
        streams.append(
            (
                np.array([int(p.stem) * 1e-9 for p in files]),
                files,
                Rotation.from_rotvec(ext[name]["rotation"]).as_matrix(),
                np.array(ext[name]["translation"]),
            )
        )
    gnss = np.loadtxt(root / "20241205160828_GNSS.txt", delimiter=",", skiprows=1)
    gnss = gnss[(gnss[:, 1] != 0) & (gnss[:, 2] != 0)]
    for ts in streams[0][0][::stride]:
        idx = np.searchsorted(gnss[:, 0], ts, side="right") - 1
        speed = gnss[idx, 10] if idx >= 0 and ts - gnss[idx, 0] <= 0.5 else None
        cloud = []
        for i, (times, files, R, t) in enumerate(streams):
            j = np.argmin(abs(times - ts))
            if abs(times[j] - ts) > 0.025:
                continue
            fields, a = parse_pcd_fast(files[j])
            p = a[:, [fields.index(k) for k in ("x", "y", "z")]] @ R.T
            u = p / np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-8)
            cloud.append(
                np.column_stack(
                    (p + t, u[:, :2], a[:, fields.index("doppler")], np.full(len(a), i))
                )
            )
        yield ts, speed, np.vstack(cloud)
