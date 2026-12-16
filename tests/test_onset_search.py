import unittest

import numpy as np

from tools.probe_onset_search import complete_opening_before_gap, internal_gap, onset_curve, select_onset


class OnsetSearchTests(unittest.TestCase):
    def test_prefix_search_does_not_stretch_first_phone_over_empty_frames(self):
        scores = np.full((200, 3), -.9)
        scores[10:13, 0] = .95
        for u in range(3):
            scores[100 + 5*u:105 + 5*u, u] = .9
        curve = onset_curve(scores, .01)
        self.assertEqual(np.argmax(curve), 100)
        self.assertLess(curve[10], curve[100])

    def test_ignore_blanks_outside_lyric(self):
        self.assertEqual(internal_gap([False, True, False, False, True, False]), (2, 4))
        self.assertIsNone(internal_gap([False, True, False]))

    def test_keep_genuine_early_onset_before_interlude(self):
        self.assertIsNone(select_onset([{"time": 1.2}], {"mms": 1.3, "tifa": 1.2}, (2., 5.), 1.))

    def test_only_move_when_both_models_locate_the_late_phrase(self):
        peaks = [{"time": 5.}]
        self.assertEqual(select_onset(peaks, {"mms": 5.2, "tifa": 4.9}, (2., 5.), 1.), 5.)
        self.assertIsNone(select_onset(peaks, {"mms": 1.2, "tifa": 4.9}, (2., 5.), 1.))

    def test_keep_entire_opening_word_followed_by_a_pause(self):
        phones = [{"word": word, "start": start, "end": end} for word, start, end in
                  [("here", 1., 1.20), ("here", 1.20, 1.45), ("we", 3., 3.20)]]
        self.assertTrue(complete_opening_before_gap(phones, ["here"], 1.05, (1.5, 3.)))

    def test_partial_opening_group_does_not_keep_early_timestamp(self):
        phones = [{"word": word, "start": start, "end": end} for word, start, end in
                  [("お", 1., 1.20), ("はよ", 3., 3.20), ("う", 3.20, 3.45), ("ね", 3.45, 3.60)]]
        self.assertFalse(complete_opening_before_gap(phones, ["お", "はよ", "う"], 1.05, (1.5, 3.)))
