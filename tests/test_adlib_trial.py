import unittest

import numpy as np

from tools.probe_adlib_alignment import anchor_gaps, locate_call, short_call


class AdlibTrialTests(unittest.TestCase):
    def test_only_isolated_bracketed_short_calls_are_selected(self):
        self.assertTrue(short_call("（Oh）", "oh"))
        self.assertTrue(short_call("<Woah!>", "woah"))
        self.assertFalse(short_call("Woah", "woah"))
        self.assertFalse(short_call("歌う (Oh)", "utau oh"))
        self.assertFalse(short_call("(Get together)", "get together"))
        self.assertFalse(short_call("え？<え？>", "e e"))

    def test_complete_call_inside_main_anchors_ignores_unrelated_frames(self):
        scores = np.full((30, 2), -.25, dtype=np.float32)
        scores[1:5] = .95
        scores[12:15, 0] = .8
        scores[15:19, 1] = .85
        match, _ = locate_call(scores, 8, 25)
        self.assertEqual((match.start, match.end), (12, 19))

    def test_single_supported_phone_does_not_force_the_call(self):
        scores = np.full((30, 2), -.25, dtype=np.float32)
        scores[12:15, 0] = .8
        match, report = locate_call(scores, 0, 30)
        self.assertIsNone(match)
        self.assertEqual(report["reason"], "no_complete_match")

    def test_repeated_equal_call_is_not_assigned_to_one_occurrence(self):
        scores = np.full((30, 1), -.25, dtype=np.float32)
        scores[4:8] = .8
        scores[18:22] = .8
        match, report = locate_call(scores, 0, 30)
        self.assertIsNone(match)
        self.assertEqual(report["reason"], "competing_occurrences")

    def test_short_calls_share_the_gap_between_main_lyrics(self):
        rows = [{"start": 0, "end": 2}, {"start": 4, "end": 5},
                {"start": 7, "end": 9}, {"start": 10, "end": 12}]
        self.assertEqual(list(anchor_gaps(rows, {1, 2}, 12)), [(1, 2, 10), (2, 2, 10)])
