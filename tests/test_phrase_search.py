import unittest

import numpy as np

from lyric_alignment.phrase_search import Candidate, ordered_timeline, retrieve_candidates
from lyric_alignment.conditioned_search import require_vocal_support


class PhraseSearchTests(unittest.TestCase):
    def test_retrieve_entire_phrase_over_early_partial_match(self):
        matrix = np.full((300, 4), -5.0)
        matrix[20:45, 0] = 0.65
        for i in range(4):
            matrix[180 + i * 6:186 + i * 6, i] = 0.60
        matches = retrieve_candidates(matrix, [0, 1, 2, 3], [True, False, False, False], .02)
        self.assertGreaterEqual(matches[0].start, 180)
        self.assertLess(matches[0].end, 210)

    def test_explicit_pause_between_words_can_be_kept(self):
        matrix = np.full((240, 4), -5.)
        for start, token in [(10, 0), (18, 1), (92, 2), (100, 3)]:
            matrix[start:start + 8, token] = .62
        matches = retrieve_candidates(matrix, [0, 1, 2, 3], [True, False, True, False], .02)
        self.assertLess(matches[0].start, 18)
        self.assertGreater(matches[0].end, 100)

    def test_later_repetition_survives_candidate_pruning(self):
        matrix = np.full((350, 3), -5.)
        for at, evidence in [(20, .65), (245, .50)]:
            for unit in range(3):
                matrix[at + unit*6:at + (unit+1)*6, unit] = evidence
        matches = retrieve_candidates(matrix, [0, 1, 2], [True, False, False], .02)
        self.assertTrue(any(m.start >= 245 and m.end <= 263 and m.score > .49 for m in matches))

    def test_repeated_line_is_assigned_by_global_order(self):
        first, bridge, last = Candidate(5, 20, .2), Candidate(26, 42, .4), Candidate(49, 71, .5)
        self.assertEqual(ordered_timeline([[last, first], [bridge], [last, first]], [1] * 3),
                         [first, bridge, last])

    def test_weak_or_unavailable_line_can_remain_unmatched(self):
        first, weak, last = Candidate(5, 20, .5), Candidate(23, 25, -3.), Candidate(49, 71, .6)
        self.assertEqual(ordered_timeline([[first], [weak], [last]], [1] * 3), [first, None, last])

    def test_model_cannot_claim_interlude_by_matching_notes_either_side(self):
        values = np.tile([0., -5., -9.], (400, 1))
        values[10:40] = [-6., 0., -9.]
        values[200:260] = [-6., 0., -9.]
        joined, late = Candidate(10, 260, .6), Candidate(200, 260, .4)
        checked = require_vocal_support([[joined, late]], values, np.arange(400)*.02, .02,
                                        {"[PAD]": 0, "a": 1, "|": 2}, .02)
        self.assertEqual([(x.start, x.end) for x in checked[0]], [(200, 260)])
