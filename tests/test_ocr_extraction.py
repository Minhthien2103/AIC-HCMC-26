import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts.extract_ocr_rapidocr import (
    MediaConnectionError,
    MediaFetcher,
    _select_backend,
    is_pixel_static,
    load_completed_checkpoint,
    prepare_video_plan,
    propagate_video_records,
    save_checkpoint_atomic,
    select_anchor_frames,
)


class ExtractOcrRapidOcrTests(unittest.TestCase):
    def test_select_anchor_frames_compares_against_anchor_and_caps_run_length(self):
        # Gradual rotation drift must break against the anchor rather than chaining t to t-1.
        angles = [0.0, 0.02, 0.02, 0.25, 0.25, 0.25, 0.25]
        vecs = np.array([[np.cos(a), np.sin(a)] for a in angles], dtype=np.float32)
        owners = select_anchor_frames(vecs, threshold=0.992, max_static_run=2)
        self.assertEqual(owners, [0, 0, 0, 3, 3, 3, 6])

    def test_propagate_video_records_copies_anchor_ocr_only_when_non_empty(self):
        frames = [
            {"keyframe_name": "001", "frame_id": 0, "pts_time": 0.0},
            {"keyframe_name": "002", "frame_id": 25, "pts_time": 1.0},
            {"keyframe_name": "003", "frame_id": 50, "pts_time": 2.0},
            {"keyframe_name": "004", "frame_id": 75, "pts_time": 3.0},
        ]
        owner_of = [0, 0, 2, 2]
        anchor_results = {
            0: {"ocr_text": "Intel | 60 GIÂY", "conf": 0.91, "details": [{"text": "Intel", "prob": 0.91}]},
            2: {"ocr_text": "", "conf": 0.0},
        }
        records = propagate_video_records("L01_V001", frames, owner_of, anchor_results)
        self.assertEqual([r["keyframe_name"] for r in records], ["001", "002"])
        self.assertEqual(records[0]["ocr_text"], "Intel | 60 GIÂY")
        self.assertEqual(records[1]["ocr_text"], "Intel | 60 GIÂY")
        self.assertEqual(records[1]["conf"], 0.91)
        self.assertEqual(records[1]["inherited_from"], "001")
        self.assertNotIn("inherited_from", records[0])

    def test_prepare_video_plan_uses_siglip_index_for_only_anchor_downloads(self):
        class FakeIndex:
            def __init__(self, mat):
                self.mat = mat

            def reconstruct_batch(self, indices):
                return self.mat[indices]

        frames = [
            {"keyframe_name": "003", "frame_id": 50, "pts_time": 2.0, "faiss_idx": 12},
            {"keyframe_name": "001", "frame_id": 0, "pts_time": 0.0, "faiss_idx": 10},
            {"keyframe_name": "002", "frame_id": 25, "pts_time": 1.0, "faiss_idx": 11},
        ]
        mat = np.zeros((20, 2), dtype=np.float32)
        mat[10] = [1.0, 0.0]
        mat[11] = [1.0, 0.0]
        mat[12] = [0.0, 1.0]

        sorted_frames, owner_of, anchors = prepare_video_plan(
            frames, FakeIndex(mat), static_mode="siglip", static_threshold=0.992, max_static_run=12
        )
        self.assertEqual([f["keyframe_name"] for f in sorted_frames], ["001", "002", "003"])
        self.assertEqual(owner_of, [0, 0, 2])
        self.assertEqual(anchors, [0, 2])

        stride_frames = [
            {"keyframe_name": "001", "frame_id": 0, "pts_time": 0.0, "faiss_idx": 10},
            {"keyframe_name": "002", "frame_id": 25, "pts_time": 1.0, "faiss_idx": 12},
            {"keyframe_name": "003", "frame_id": 50, "pts_time": 2.0, "faiss_idx": 11},
            {"keyframe_name": "004", "frame_id": 75, "pts_time": 3.0, "faiss_idx": 12},
            {"keyframe_name": "005", "frame_id": 100, "pts_time": 4.0, "faiss_idx": 12},
        ]
        _, strided_owners, strided_anchors = prepare_video_plan(
            stride_frames, FakeIndex(mat), static_mode="siglip", static_threshold=0.992, max_static_run=12, stride=2
        )
        self.assertEqual(strided_owners, [0, 0, 0, 0, 4])
        self.assertEqual(strided_anchors, [0, 4])

    def test_is_pixel_static_catches_localized_subtitle_change(self):
        anchor = np.zeros((36, 64), dtype=np.uint8)
        changed = anchor.copy()
        # Only one 9x16 subtitle patch changes brightly; global mean is small (~3.9) and patch mean spikes.
        changed[27:36, 0:16] = 250
        self.assertTrue(is_pixel_static(anchor, anchor.copy()))
        self.assertFalse(is_pixel_static(changed, anchor))

    def test_atomic_checkpoint_validation_and_network_drop_abort(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            valid = root / "L01_V001.json"
            save_checkpoint_atomic(
                valid,
                {"video_id": "L01_V001", "completed": True, "stats": {"ocr_frames": 4}, "records": [{"ocr_text": "HTV7"}]},
            )
            self.assertEqual(load_completed_checkpoint(valid), (True, 4, 1))

            corrupt = root / "L01_V002.json"
            corrupt.write_text("{broken json", encoding="utf-8")
            self.assertEqual(load_completed_checkpoint(corrupt), (False, 0, 0))

            incomplete = root / "L01_V003.json"
            incomplete.write_text(json.dumps({"completed": False, "records": []}), encoding="utf-8")
            self.assertEqual(load_completed_checkpoint(incomplete), (False, 0, 0))

        fetcher = MediaFetcher("http://127.0.0.1:9999", max_workers=2)
        fetcher.fetch_one = lambda vid, name: (None, True)
        with self.assertRaises(MediaConnectionError):
            fetcher.fetch_frames("L01_V001", ["001", "002", "003"])

        fetcher.fetch_one = lambda vid, name: (None, False)  # Genuine 404s do not abort.
        self.assertEqual(fetcher.fetch_frames("L01_V001", ["001", "002", "003"]), {})

    def test_script_only_uses_existing_src_config_attributes(self):
        import ast
        from src import config

        script = (Path(__file__).resolve().parents[1] / "scripts" / "extract_ocr_rapidocr.py").read_text(encoding="utf-8")
        tree = ast.parse(script)
        attrs = {
            node.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "config"
        }
        for attr in attrs:
            self.assertTrue(hasattr(config, attr), f"src.config missing attribute referenced by script: {attr}")

    def test_select_backend_prefers_torch_on_cuda12_with_ort13(self):
        with patch("scripts.extract_ocr_rapidocr._torch_cuda_major", return_value=(True, 12)), \
             patch("scripts.extract_ocr_rapidocr._prepare_onnx_cuda", return_value=False):
            self.assertEqual(_select_backend("auto", use_gpu=True, ort_version_fn=lambda: "1.32.0"), ("torch", True))
            self.assertEqual(_select_backend("torch", use_gpu=True), ("torch", True))
            self.assertEqual(_select_backend("onnx", use_gpu=True), ("onnx", False))
            self.assertEqual(_select_backend("auto", use_gpu=False), ("onnx", False))


if __name__ == "__main__":
    unittest.main()
