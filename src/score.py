"""Post hoc velocity and TrackEval metrics. No tracker state is modified."""

import json
import sys
from collections import Counter
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from src.datasets import vod
from src.infer import SCENES, OUT


def velocity(hist, i, tid):
    p = hist[i][tid]
    a = hist[i - 1].get(tid) if i else None
    b = hist[i + 1].get(tid) if i + 1 < len(hist) else None
    if a is not None and b is not None:
        return (b - a) / 0.2
    if a is not None:
        return (p - a) / 0.1
    if b is not None:
        return (b - p) / 0.1


def match(rows, gt):
    if not rows or not gt:
        return
    dist = cdist([r["x"][:2] for r in rows], list(gt.values()))
    for a, b in zip(*linear_sum_assignment(np.where(dist <= 2, dist, 1e6))):
        if dist[a, b] <= 2:
            yield rows[a], list(gt)[b]


def score(source, mode):
    threshold = vod.make_mctrack_kitti_cfg()["THRESHOLD"]["INPUT_SCORE"]["ONLINE"][0]
    root = vod.get_vod_root()
    base = OUT / source / mode
    target = OUT / source / "trackers" / mode / "data"
    counts = Counter()
    errors = []
    pred = []
    times = []
    samples = {}
    for scene in SCENES:
        records = json.loads((base / f"{scene:04d}.json").read_text())
        hist = []
        origins = []
        lines = []
        if source.startswith("smurf"):
            sm = json.loads(
                (
                    vod.ROOT
                    / "VOD_dataset"
                    / f"vod_dataset_info_val_{scene:02d}_smurf.json"
                ).read_text()
            )
        for i, (fid, rows) in enumerate(records.items()):
            T = vod.load_pose_odom_to_cam(root, fid)
            C = vod.load_calib_tr_velo_to_cam(
                root / "view_of_delft_PUBLIC/radar/training/calib" / f"{fid}.txt"
            )
            G = T @ C
            origins.append(G[:2, 3])
            labels = (
                (root / "label_2_with_track_ids/label_2" / f"{fid}.txt")
                .read_text()
                .splitlines()
            )
            hist.append(
                {
                    int(r[1]): vod.make_box(fid, T, *map(float, r[8:15])).center_odom[
                        :2
                    ]
                    for r in map(str.split, labels)
                    if r and r[0] == "Car"
                }
            )
            for row in rows:
                counts[row["status"]] += 1
                if row["ms"]:
                    times.append(row["ms"])
                if source.startswith("smurf"):
                    boxes = sm["ground_truth_bboxes_hwlxyza"][fid]["car"]
                    if source == "smurf":
                        boxes = [
                            b
                            for b, s in zip(boxes, sm["bboxes_score"][fid]["car"])
                            if s > threshold
                        ]
                    h, w, l, x, y, z, yaw = boxes[row["det"]]
                    # Preserve detection height and translate the bottom center by the filtered XY shift.
                    center = G @ [x, y, z, 1] - T[:, 1] * h / 2
                    dx, dy = row["x"][:2] - center[:2]
                    xyz = np.array([x, y, z]) + np.linalg.solve(G[:3, :3], [dx, dy, 0])
                    lines.append(
                        " ".join(
                            map(
                                str,
                                [
                                    i,
                                    row["id"],
                                    "car",
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                    h,
                                    w,
                                    l,
                                    *xyz,
                                    yaw,
                                    1,
                                ],
                            )
                        )
                    )
        if source.startswith("smurf"):
            target.mkdir(parents=True, exist_ok=True)
            (target / f"{scene:04d}.txt").write_text("\n".join(lines) + "\n")
        for i, (fid, rows) in enumerate(records.items()):
            for row, tid in match(rows, hist[i]):
                truth = hist[i][tid]
                if row["pred"] is not None:
                    pred.append(np.linalg.norm(row["pred"] - truth))
                v = velocity(hist, i, tid)
                if v is None or row["status"] == "birth":
                    continue
                e = row["x"][2:] - v
                u = truth - origins[i]
                u /= np.linalg.norm(u)
                nees = e @ np.linalg.solve(row["P"], e)
                errors.append([np.linalg.norm(e), e @ u, e @ [-u[1], u[0]], nees])
                ld = np.linalg.slogdet(row["P"])[1]
                samples[(fid, tid)] = [
                    e @ e,
                    nees,
                    5.99146 * np.pi * np.exp(ld / 2),
                    np.log(2 * np.pi) + (nees + ld) / 2,
                    row["status"] == "socp_2ch",
                ]
    if len(samples) != len(errors):
        raise ValueError("duplicate frame/target pair")
    E = np.array(errors)
    out = dict(
        counts=counts,
        n=len(E),
        rmse=np.sqrt(np.mean(E[:, :3] ** 2, axis=0)).tolist(),
        p95=np.percentile(E[:, 0], 95),
        maximum=E[:, 0].max(),
        pred_xy=np.mean(pred),
        nees=np.mean(E[:, 3]),
        coverage95=np.mean(E[:, 3] <= 5.99146),
        mean_ms=np.mean(times),
    )
    print(source, mode, out, flush=True)
    (base / "metrics.json").write_text(json.dumps(out, indent=2, allow_nan=False))
    return samples


def paired(samples):
    keys = sorted(set.intersection(*(set(v) for v in samples.values())))
    if not keys:
        raise ValueError("no common samples")
    out = {}
    for group in ("all", "dual"):
        subset = (
            keys
            if group == "all"
            else [k for k in keys if samples.get("T3b_full", {}).get(k, [False])[-1]]
        )
        if not subset:
            continue
        out[group] = {}
        for name, d in samples.items():
            sq, q, area, nll, _ = np.asarray([d[k] for k in subset]).T
            out[group][name] = dict(
                n=len(subset),
                rmse=np.sqrt(sq.mean()),
                coverage=np.mean(q <= 5.99146),
                area=area.mean(),
                nll=nll.mean(),
            )
    return out


def trackeval_scores(source, modes):
    sys.path.insert(0, str(vod.ROOT / "evaluation/evaluation_HOTA"))
    import trackeval

    dataset = trackeval.datasets.Kitti2DBox(
        dict(
            GT_FOLDER=str(vod.ROOT / "VOD_dataset/kitti_eval_file"),
            TRACKERS_FOLDER=str((OUT / source / "trackers").resolve()),
            TRACKERS_TO_EVAL=modes,
            CLASSES_TO_EVAL=["car"],
            SPLIT_TO_EVAL="val",
            PREMATCH_RESULT=False,
            PRINT_CONFIG=False,
        )
    )
    ev = trackeval.Evaluator(
        dict(
            PRINT_CONFIG=False,
            USE_PARALLEL=False,
            PLOT_CURVES=False,
            PRINT_RESULTS=False,
            TIME_PROGRESS=False,
            BREAK_ON_ERROR=True,
            LOG_ON_ERROR=None,
        )
    )
    results, *_ = ev.evaluate(
        [dataset],
        [
            trackeval.metrics.HOTA(),
            trackeval.metrics.CLEAR_MT(
                dict(THRESHOLD_LOW=0.5, THRESHOLD_HIGH=0.9, PRINT_CONFIG=False)
            ),
        ],
    )
    summary = {}
    for mode in modes:
        data = results[dataset.get_name()][mode]["COMBINED_SEQ"]["car"]
        summary[mode] = {
            k: float(np.mean(data["HOTA"][k])) for k in ("HOTA", "DetA", "AssA")
        }
        for k in ("MOTA", "IDSW"):
            summary[mode][k] = float(data["CLEAR_MT"][k][0])
            summary[mode][k + "_mt"] = data["CLEAR_MT"][k].tolist()
    print(summary)
    (OUT / source / "tracking.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    manifest_path = OUT / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()).get("evaluation_scope") == "smoke":
        raise ValueError("Smoke output cannot be scored as full val / 冒烟结果不能作为全量评估")
    source, *modes = sys.argv[1:]
    samples = {mode: score(source, mode) for mode in modes}
    (OUT / source / "paired.json").write_text(
        json.dumps(paired(samples), indent=2, allow_nan=False)
    )
    if source.startswith("smurf"):
        trackeval_scores(source, modes)
