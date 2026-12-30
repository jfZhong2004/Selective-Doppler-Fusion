"""Generate predictions without opening scoring labels in SMURF mode."""

import argparse
import json
import os
import hashlib
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml
from src.datasets import vod
from src.fusion.update import doppler_step_with_cov, MODES

OUT = Path(os.environ.get("FUSION_OUTPUT_ROOT", "outputs/phase2"))
SCENES = (0, 8, 12, 18)


def step(tracker, mode, i, fid, boxes, assoc, cfg):
    pred = {
        tid: np.asarray(tr.kalman_filter_pose.predict()).ravel()[:2].tolist()
        for tid, tr in tracker.all_trajs.items()
        if tr.track_length >= 2
    }
    outputs = tracker.track_single_frame(vod.build_mctrack_frame(i, fid, boxes))
    rows = []
    for tid, box in outputs.items():
        if box.is_fake:
            continue
        j = box._vod_det_idx
        tr = tracker.all_trajs[tid]
        kf = tr.kalman_filter_pose
        a = assoc[j]
        x = np.asarray(kf.x).ravel().copy()
        P = np.asarray(kf.P).copy()
        status = "birth"
        ms = 0.0
        if tr.track_length >= 2:
            rng = np.random.default_rng([cfg["seed"], int(fid), j])
            start = perf_counter()
            x, P, status = doppler_step_with_cov(
                mode, x, P, a["phi_odom"], a["d_comp"], a["D_box"], rng, cfg["fusion"]
            )
            ms = (perf_counter() - start) * 1000
            if mode not in ("A_open", "T1_frozen"):
                kf.x = x.reshape(4, 1)
                kf.P = np.asmatrix(P)
                box.global_velocity_fusion = x[2:].tolist()
                if mode != "T2_semi":
                    box.global_xyz_lwh_yaw_fusion[:2] = x[:2]
        np.linalg.cholesky(P)
        rows.append(
            dict(
                id=int(tid),
                det=j,
                x=x.tolist(),
                P=P[2:, 2:].tolist(),
                pred=pred.get(tid),
                status=status,
                ms=ms,
            )
        )
    return rows


def run(source, modes, max_frames=None):
    if max_frames is not None and max_frames < 1:
        raise ValueError("max_frames must be positive / 帧数须为正")
    cfg = yaml.safe_load(Path("configs/vod.yaml").read_text(encoding="utf-8"))
    contamination = float(os.environ.get("DOPPLER_CONTAMINATION", "0"))
    if not 0 <= contamination <= 1:
        raise ValueError("invalid contamination rate")
    if OUT.exists():
        raise FileExistsError(f"Existing output is protected / 已有输出受保护 {OUT}")
    manifest = dict(config=cfg, source=source, modes=list(modes),
        contamination=contamination, amplitude=30.0,
        config_sha256=hashlib.sha256(Path("configs/vod.yaml").read_bytes()).hexdigest(),
        python=platform.python_version(), numpy=np.__version__,
        evaluation_scope="smoke" if max_frames is not None else "full_val",
        max_frames=max_frames)
    root = vod.get_vod_root()
    public = root / "view_of_delft_PUBLIC"
    val = (public / "lidar/ImageSets/val.txt").read_text().split()
    if len(val) != 1296 or len(set(val)) != 1296:
        raise ValueError("unexpected val split")
    OUT.mkdir(parents=True,exist_ok=False)
    (OUT / "manifest.json").write_text(json.dumps(manifest,indent=2))
    seen = []
    processed = 0
    for scene in SCENES:
        data = json.loads(
            (
                vod.ROOT
                / "VOD_dataset"
                / f"vod_dataset_info_val_{scene:02d}_smurf.json"
            ).read_text()
        )
        fids = data["ordered_frame_info"]
        if fids != val[len(seen) : len(seen) + len(fids)]:
            raise ValueError("split mismatch")
        seen.extend(fids)
        if max_frames is not None:
            fids = fids[:max_frames-processed]
        trackers = {}
        records = {m: {} for m in modes}
        for m in modes:
            mc = vod.make_mctrack_kitti_cfg()
            mc["KALMAN_FILTER_POSE"]["CV"]["NOISE"][0] = cfg["ekf"]
            trackers[m] = vod.Base3DTracker(mc)
        for i, fid in enumerate(fids):
            T = vod.load_pose_odom_to_cam(root, fid)
            C = vod.load_calib_tr_velo_to_cam(
                public / "radar/training/calib" / f"{fid}.txt"
            )
            radar = vod.load_radar_single_scan(root, fid)
            if contamination:
                noise_rng=np.random.default_rng([cfg["seed"],int(fid),999])
                mask=noise_rng.random(len(radar))<contamination
                radar=radar.copy()
                radar[mask,5]+=noise_rng.choice([-30.0,30.0],size=int(mask.sum()))
            if source.startswith("smurf"):
                boxes = vod.smurf_boxes(data, fid, T, C)
                if source == "smurf":
                    threshold = mc["THRESHOLD"]["INPUT_SCORE"]["ONLINE"][0]
                    boxes = [b for b in boxes if b.score > threshold]
            else:
                rng = np.random.default_rng([cfg["seed"], int(fid), 101])
                boxes = vod.oracle_boxes(
                    root, fid, T, 0.15 if source == "jitter" else 0, rng
                )
            assoc = [
                vod.associate_radar_points_and_box_arc(b, radar, C, T, cfg["margin"])
                for b in boxes
            ]
            for m in modes:
                records[m][fid] = step(trackers[m], m, i, fid, boxes, assoc, cfg)
        for m in modes:
            out = OUT / source / m
            out.mkdir(parents=True, exist_ok=True)
            (out / f"{scene:04d}.json").write_text(
                json.dumps(records[m], allow_nan=False)
            )
        print(source, scene, len(fids), flush=True)
        processed += len(fids)
        if max_frames is not None and processed >= max_frames:
            break
    if max_frames is None and seen != val:
        raise ValueError("incomplete val split")
    (OUT / "completed.json").write_text(json.dumps(dict(frames=processed,scope=manifest["evaluation_scope"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", choices=["smurf", "smurf_all", "oracle", "jitter"])
    parser.add_argument("modes", nargs="+", choices=MODES)
    parser.add_argument("--max-frames", type=int, help="Smoke test only; not a full evaluation / 仅冒烟测试")
    args = parser.parse_args()
    run(args.source, args.modes, args.max_frames)
