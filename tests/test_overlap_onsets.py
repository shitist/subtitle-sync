import unittest

import numpy as np

from lyric_alignment.core import LineSpan
from lyric_alignment.overlap_onsets import apply_opening_repairs, check_opening_word


class OverlapOnsetTests(unittest.TestCase):
    def setUp(self):
        self.scores = np.zeros((180, 3))
        self.scores[82:90, 0] = .7
        self.scores[99:105, 1] = .8
        self.scores[105:120, 2] = .8
        self.bounded = np.array([[99, 99], [99, 105], [105, 120]])

    def check(self, earlier):
        paths = iter([[[0, 0], [0, 6], [6, 21]], earlier])
        return check_opening_word(self.scores, self.bounded, 100, 126, .01, lambda _: next(paths))

    def test_recovers_full_opening_only_when_earlier_path_is_stronger(self):
        checked = self.check([[32, 40], [49, 55], [55, 70]])
        self.assertEqual(checked["reason"], "supported")
        self.assertEqual(checked["earlier_word"]["start_frame"], 82)

    def test_does_not_recover_a_weak_phone_or_incomplete_word(self):
        self.assertEqual(self.check([[32, 32], [49, 55], [55, 70]])["reason"], "opening_word_incomplete")
        self.scores[82:90, 0] = .02
        self.assertEqual(self.check([[32, 40], [49, 55], [55, 70]])["reason"], "earlier_opening_not_stronger")

    def test_no_repair_if_candidate_hits_the_search_limit(self):
        self.assertEqual(self.check([[0, 40], [49, 55], [55, 70]])["reason"], "opening_at_search_limit")

    def test_two_one_frame_phones_at_the_boundary_can_also_be_rechecked(self):
        self.bounded = np.array([[99, 100], [100, 101], [101, 120]])
        self.assertEqual(self.check([[32, 40], [49, 55], [55, 70]])["reason"], "supported")

    def test_tail_loss_alone_does_not_trigger_a_recheck(self):
        self.assertIsNone(check_opening_word(self.scores, np.array([[99, 105], [105, 120], [120, 120]]),
                                             100, 126, .01, self.fail))

    def test_opening_far_from_previous_boundary_does_not_trigger(self):
        self.assertIsNone(check_opening_word(self.scores, self.bounded, 86, 126, .01, self.fail))

    def test_repair_switches_subtitles_at_the_earlier_start_without_extending_tails(self):
        lines = [LineSpan(0, 8.0, 10.0, "refined"), LineSpan(1, 10.1, 12.0, "coarse_only"),
                 LineSpan(2, 12.1, 14.0, "coarse_only")]
        check = {"line_id": 1, "word": "hello", "reason": "supported", "candidate_start": 9.8}
        repaired = apply_opening_repairs(lines, [check])
        self.assertEqual([(r.start, r.end) for r in lines], [(8.0, 9.8), (9.8, 12.0), (12.1, 14.0)])
        self.assertEqual(repaired[0]["previous_old_end"], 10.0)

    def test_repair_preserves_an_existing_gap_and_rejects_an_invalid_switch(self):
        lines = [LineSpan(0, 8.0, 9.0, "refined"), LineSpan(1, 10.1, 12.0, "coarse_only")]
        check = {"line_id": 1, "word": "hello", "reason": "supported", "candidate_start": 8.1}
        self.assertFalse(apply_opening_repairs(lines, [check]))
        check.update(reason="supported", candidate_start=9.8)
        self.assertEqual(len(apply_opening_repairs(lines, [check])), 1)
        self.assertEqual(lines[0].end, 9.0)
