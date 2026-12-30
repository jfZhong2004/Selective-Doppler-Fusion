"""Qualitative BEV, fixed spatial cells (not object identities)."""

from collections import Counter
import json
import math
from pathlib import Path
import cv2
import numpy as np
import yaml
from src.datasets.sjtu import frames
from src.fusion.selective import unwrap_angles_around_center
from src.fusion.update import doppler_step_with_cov


def draw(frame, label, pt, color=(205, 218, 230), scale=0.56):
    cv2.putText(
        frame, label, pt, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA
    )


def pixel(p, x):
    return (int(x - 8 * p[1]), int(369 - 8 * p[0]))


def render():
    cfg = yaml.safe_load(Path("configs/vod.yaml").read_text())
    out = Path("outputs/phase2")
    out.mkdir(parents=True, exist_ok=True)
    path = out / "sjtu.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 5, (1280, 720))
    if not writer.isOpened():
        raise RuntimeError("No MP4 encoder")
    count = Counter()
    try:
        for i, (ts, speed, a) in enumerate(frames(stride=4)):
            if not i:
                start = ts
            count["frames"] += 1
            if len(np.unique(a[:, 6])) == 8:
                count["all8"] += 1
            canvas = np.full((720, 1280, 3), (27, 20, 15), np.uint8)
            draw(
                canvas,
                "SJTU   /   DOPPLER FUSION                                      %05.2f s      GNSS   %s"
                % (ts - start, "unavailable" if speed is None else f"{speed:.2f} m/s"),
                (32, 36),
                scale=0.74,
            )
            for mid, name in [(320, "01    Radar 1"), (960, "02    Eight radars")]:
                draw(canvas, name, (mid - 284, 77), (89, 212, 255), 0.66)
                for radius in range(80, 300, 80):
                    cv2.circle(canvas, (mid, 369), radius, (58, 47, 38), 1, cv2.LINE_AA)
                    draw(
                        canvas,
                        str(radius // 8) + "m",
                        (mid + 3, 365 - radius),
                        scale=0.36,
                    )
                cv2.rectangle(
                    canvas, (mid - 7, 346), (mid + 7, 380), (223, 223, 223), -1
                )
                pts = a if mid == 960 else a[a[:, 6] == 0]
                pts = pts[
                    (np.linalg.norm(pts[:, :2], axis=1) < 35) & (np.abs(pts[:, 2]) < 3)
                ]
                d = pts[:, 5] + (speed or 0) * pts[:, 3]
                for p, v in zip(pts, d):
                    color = (93, 199, 124) if abs(v) < 1 else (75, 114, 255)
                    cv2.circle(
                        canvas,
                        pixel(p, mid),
                        2,
                        color if speed is not None else (160, 151, 145),
                        -1,
                    )
                if speed is None:
                    continue
                bins = {}
                for j, p in enumerate(pts):
                    bins.setdefault(tuple(np.floor(p[:2] / 4).astype(int)), []).append(
                        j
                    )
                cells = sorted(bins.items(), key=lambda item: -len(item[1]))
                drawn = 0
                for key, ids in cells:
                    center = 4 * np.array(key) + 2
                    r = np.linalg.norm(center)
                    if len(ids) < 3 or r < 6 or r > 32:
                        continue
                    # Upper bound includes the cell half-diagonal and all radar offsets (<2m).
                    D = 2 * math.asin((math.sqrt(8) + 2) / r)
                    phi = unwrap_angles_around_center(
                        np.arctan2(pts[ids, 4], pts[ids, 3]),
                        math.atan2(center[1], center[0]),
                    )
                    rng = np.random.default_rng(
                        [cfg["seed"], i, int(key[0]) + 20, int(key[1]) + 20]
                    )
                    x, _, status = doppler_step_with_cov(
                        "T3b_full",
                        np.zeros(4),
                        np.eye(4),
                        phi,
                        d[ids],
                        D,
                        rng,
                        cfg["fusion"],
                    )
                    count[f"{mid}_{status}"] += 1
                    c = (251, 204, 91) if status == "socp_2ch" else (76, 199, 249)
                    h = pixel(center, mid)
                    cv2.circle(canvas, h, 5, c, 1, cv2.LINE_AA)
                    if np.linalg.norm(x[2:]) > 0.2:
                        cv2.arrowedLine(
                            canvas,
                            h,
                            pixel(center + 1.5 * x[2:], mid),
                            c,
                            2,
                            cv2.LINE_AA,
                            tipLength=0.3,
                        )
                    drawn += 1
                    if drawn == 6:
                        break
            cv2.line(canvas, (640, 57), (640, 660), (73, 63, 54), 1)
            draw(
                canvas,
                "Green  |vr| < 1 m/s    Orange  |vr| >= 1    Grey  no GNSS",
                (35, 690),
            )
            draw(
                canvas,
                "Cell estimates    cyan: dual    gold: radial    arrows: 1.5 s",
                (665, 690),
            )
            writer.write(canvas)
    finally:
        writer.release()
    cap = cv2.VideoCapture(str(path))
    total = 0
    while cap.read()[0]:
        total += 1
    cap.release()
    if total != count["frames"]:
        raise RuntimeError("Incomplete video")
    (out / "sjtu.json").write_text(json.dumps(count, indent=2))
    print(count)


if __name__ == "__main__":
    render()
