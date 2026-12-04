import unittest

import numpy as np

from src.online_pipeline.segment_search import (
    event_scores, group_by_segment, segment_totals, top_indices, window_max,
)

# Two videos, one keyframe per second: rows 0-5 are video 0, rows 6-9 are video 1.
VIDEO = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1])
TIME = np.array([0, 1, 2, 3, 4, 5, 0, 1, 2, 3], dtype=np.float32)


def result(video, time, score):
    return {"id": f"{video}-{time}", "score": score, "entity": {"video": video, "time": time}}


class SegmentSearchTests(unittest.TestCase):
    def test_window_looks_forward_and_a_little_back_inside_one_video(self):
        values = np.array([0, 0, 0, 9, 0, 0, 7, 0, 0, 0], dtype=np.float32)
        out = window_max(values, VIDEO, TIME, forward=2, back=1)
        # Row 1 sees the 9 two seconds later; row 0 is too early; row 4 sees it one second back.
        self.assertEqual(out[:6].tolist(), [0, 9, 9, 9, 9, 0])
        # Row 5 ends video 0 and must not borrow the 7 that starts video 1.
        self.assertEqual(out[5], 0)
        self.assertEqual(out[6:].tolist(), [7, 7, 0, 0])

    def test_later_hint_lifts_the_right_moment_without_a_top_k_cut(self):
        first = np.array([5, 0, 0, 0, 0, 0, 5, 0, 0, 0], dtype=np.float32)   # two equal candidates
        later = np.array([0, 0, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)   # weak, only in video 0
        total = segment_totals([first, later], VIDEO, TIME, forward=3, back=0)
        self.assertEqual(top_indices(total, 1).tolist(), [0])
        # A video without the later hint is ranked lower, not dropped.
        self.assertEqual(top_indices(total, 2).tolist(), [0, 6])

    def test_event_scores_standardise_each_variant(self):
        specific = np.array([0.1, 0.1, 0.4, 0.1])
        vague = np.array([0.80, 0.81, 0.80, 0.82])   # high cosines everywhere
        fused = event_scores(np.stack([specific, vague]), [0.7, 0.3])
        self.assertEqual(int(np.argmax(fused)), 2)
        with self.assertRaises(ValueError):
            event_scores(specific, [0.0])

    def test_grouping_keeps_one_frame_per_moment_and_loses_nothing(self):
        results = [result("A", 10, .9), result("A", 12, .8), result("B", 5, .7), result("A", 40, .6),
                   result("A", 80, .5), result("A", 120, .4), result("A", 19, .3)]
        grouped = group_by_segment(results, gap=10, max_per_video=3)
        self.assertEqual([r["id"] for r in grouped],
                         ["A-10", "B-5", "A-40", "A-80", "A-12", "A-120", "A-19"])
        self.assertEqual(grouped[0]["entity"]["segment_size"], 3)
        self.assertEqual((grouped[0]["entity"]["segment_start"], grouped[0]["entity"]["segment_end"]), (10, 19))
        self.assertNotIn("segment_size", results[0]["entity"])   # input is not mutated
        self.assertEqual(group_by_segment(results, gap=0), results)


if __name__ == "__main__":
    unittest.main()
