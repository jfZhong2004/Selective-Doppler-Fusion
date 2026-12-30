import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
import yaml
from src.datasets import vod
from src.infer import step
from src.score import velocity, match


class PipelineTests(unittest.TestCase):
    def test_jitter_changes_radar_selection(self):
        T = np.eye(4)
        b = vod.make_box("1", T, 2, 2, 4, 0, 1, 10, 0, offset=[0.15, 0])
        pts = np.array([[2.28, 0, 10, 0, 0, 1, 0]])
        self.assertEqual(
            len(vod.associate_radar_points_and_box_arc(b, pts, T, T, 0.2)["d_comp"]), 1
        )
        self.assertEqual(
            vod.build_mctrack_frame(0, "1", [b]).bboxes[0].global_xyz[0], b.x_cam
        )

    def test_gt_unavailable(self):
        cfg = yaml.safe_load(Path("configs/vod.yaml").read_text())
        data = {
            "ground_truth_bboxes_hwlxyza": {"1": {"car": [[2, 2, 4, 10, 0, 0, 0]]}},
            "bboxes_score": {"1": {"car": [0.9]}},
        }

        def replay():
            tr = vod.Base3DTracker(vod.make_mctrack_kitti_cfg())
            rows = []
            with patch.object(
                Path, "read_text", side_effect=AssertionError("label access")
            ):
                for i in range(4):
                    boxes = vod.smurf_boxes(data, "1", np.eye(4), np.eye(4))
                    self.assertFalse(hasattr(boxes[0], "gt_track_id"))
                    a = dict(
                        phi_odom=np.array([0.0]), d_comp=np.array([1.0]), D_box=0.5
                    )
                    for r in step(tr, "T3b_full", i, str(i), boxes, [a], cfg):
                        r.pop("ms")
                        rows.append(r)
            return rows

        rows = replay()
        self.assertTrue(any(r["status"] == "n1_rad" for r in rows))
        data["ground_truth_IDs"] = [12345]
        self.assertEqual(rows, replay())

    def test_scoring(self):
        hist = [{2: np.array([x, 0.0])} for x in [0.0, 1.0, 3.0]]
        np.testing.assert_equal(velocity(hist, 1, 2), [15, 0])
        self.assertIsNone(velocity([hist[0]], 0, 2))
        self.assertEqual(list(match([{"x": [7, 0]}], hist[1])), [])
