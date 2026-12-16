import unittest

import numpy as np

from tools.probe_boundary_words import (
    anchored_word, apply_candidates, neighbor_overlap, order_support, phrase_audio_bounds, phrase_preference, preference,
)


class BoundaryWordTrialTests(unittest.TestCase):
    def test_fixed_end_prefers_a_complete_word_over_one_frame_per_phone(self):
        scores = np.full((60, 3), -.7)
        for phone in range(3):
            scores[10 + phone * 3:13 + phone * 3, phone] = .6
            scores[44 + phone, phone] = 1
        earlier = anchored_word(scores, 0, .01, .19, "end", tolerance=.001)
        later = anchored_word(scores, 0, .01, .47, "end", tolerance=.001)
        self.assertEqual(earlier["span"], [.10, .19])
        self.assertGreater(earlier["score"], later["score"])
        self.assertLess(later["weakest"], 0)

    def test_start_keeps_original_phone_order(self):
        scores = np.full((30, 2), -.8)
        scores[8:11, 0] = .7
        scores[11:16, 1] = .6
        result = anchored_word(scores, 2, .01, 2.08, "start", tolerance=.001)
        self.assertEqual(result["span"], [2.08, 2.16])
        self.assertTrue(all(d >= .02 for d in result["durations"]))

    def test_no_default_winner_on_disagreement_or_weak_evidence(self):
        mms = [{"score": .6}, {"score": .25}]
        tifa = [{"score": -.2}, {"score": .4}]
        self.assertIsNone(preference({"MMS": mms, "TIFA": tifa})[0])
        self.assertIsNone(preference({"MMS": mms, "TIFA": tifa}, (False, True))[0])
        self.assertEqual(preference({"MMS": mms, "TIFA": mms}, (False, True))[0], 0)

    def test_shared_neighbor_overlap_checks_both_models(self):
        a = {"coarse": [{"start": 1}, {"start": 2.1}],
             "refinement": [{"line_id": 1, "start": 2.0}]}
        self.assertEqual(neighbor_overlap(a, 0, "end", (2.1, 2.15)), [False, True])
        a["refinement"][0]["start"] = 3.0
        self.assertEqual(neighbor_overlap(a, 0, "end", (2.1, 2.15)), [False, False])

    def test_phrase_preference_can_override_one_engine_and_is_symmetric(self):
        scores = {"MMS": [{"score": -.4}, {"score": -.5}],
                  "TIFA": [{"score": -.2}, {"score": .1}]}
        scales = {"MMS": 1, "TIFA": .5}
        self.assertEqual(phrase_preference(scores, scales)[0], 1)
        self.assertEqual(phrase_preference({key: pair[::-1] for key, pair in scores.items()}, scales)[0], 0)
        self.assertIsNone(phrase_preference(scores, scales, (False, True))[0])

    def test_phrase_preference_requires_a_material_difference(self):
        scores = {"MMS": [{"score": .06}, {"score": .05}],
                  "TIFA": [{"score": .05}, {"score": .06}]}
        self.assertIsNone(phrase_preference(scores, {"MMS": 1, "TIFA": 1})[0])

    def test_phrase_gate_rejects_two_unmatched_candidates(self):
        scores = {"MMS": [{"score": -.7}, {"score": -.3}],
                  "TIFA": [{"score": -.5}, {"score": -.2}]}
        self.assertIsNone(phrase_preference(scores, {"MMS": 1, "TIFA": 1}, verification=scores)[0])

    def test_consistent_small_preference_can_be_corroborated(self):
        scores = {"MMS": [{"score": -.02}, {"score": .01}],
                  "TIFA": [{"score": .03}, {"score": .05}]}
        scales = {"MMS": 1, "TIFA": 1}
        self.assertIsNone(phrase_preference(scores, scales)[0])
        self.assertEqual(phrase_preference(scores, scales, verification=scores)[0], 1)

    def test_candidate_application_keeps_order_and_leaves_undecided_timings_alone(self):
        baseline = [{"start": 0., "end": 1.}, {"start": 2., "end": 3.}]
        updated, moves = apply_candidates(baseline, [
            {"line": 1, "edge": "end", "candidates": [1., 2.5], "selected": 1, "fused_margin": -2.},
            {"line": 2, "edge": "start", "candidates": [2., 2.2], "selected": 1, "fused_margin": -1.},
            {"line": 2, "edge": "end", "candidates": [3., 4.], "selected": None},
        ])
        self.assertEqual(updated, [{"start": 0., "end": 1.}, {"start": 2.2, "end": 3.}])
        self.assertEqual(len(moves), 1)
        self.assertEqual(baseline[1]["start"], 2.)

    def test_one_edge_scoring_excludes_neighboring_phrases(self):
        row = {"start": 7., "end": 10.}
        self.assertEqual(phrase_audio_bounds(row, "start", 5., 12.), (5., 10.15))
        self.assertEqual(phrase_audio_bounds(row, "end", 5., 12.), (6.85, 12.))

    def test_order_support_rejects_generic_high_scores_for_every_phone(self):
        equally_likely = np.full((20, 3), .8)
        raw = anchored_word(equally_likely, 0, .01, .15, "end")
        self.assertAlmostEqual(order_support(equally_likely, 0, .01, .15, "end", 1.8, raw)["score"], 0.)
        ordered = np.full((20, 3), -.5)
        for i in range(3):
            ordered[3 + 4 * i:7 + 4 * i, i] = .8
        raw = anchored_word(ordered, 0, .01, .15, "end", tolerance=.001)
        self.assertGreater(order_support(ordered, 0, .01, .15, "end", 1.8, raw)["score"], 0.)
