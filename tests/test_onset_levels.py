import unittest

import numpy as np

from lyric_alignment.core import LineSpan
from lyric_alignment.onset_levels import frame_levels, merge_level_onsets


class OnsetLevelTests(unittest.TestCase):
    def test_rms_measures_original_amplitude_on_the_alignment_grid(self):
        audio = np.r_[np.ones(16000) * .1, np.ones(16000) * .01]
        np.testing.assert_allclose(frame_levels(audio, np.array([.4, 1.4]), .02), [-20, -40])

    def _compare(self, *, later_level=-14, missing_sound=False, end=16):
        step = .02
        times = np.arange(1000) * step
        vocab = {"[PAD]": 0, "a": 1, "i": 2, "y": 3}
        scores = np.full((len(times), len(vocab)), -6, dtype=np.float32)
        scores[:, 0] = 0
        levels = np.full(len(times), -26.0)
        for start in (50, 600):
            for i, token in enumerate((1, 2, 3, 1)):
                if start == 600 and missing_sound and token == 3:
                    continue
                part = slice(start + i * 5, start + (i + 1) * 5)
                scores[part, 0] = -3
                scores[part, token] = -.1
                if start == 600:
                    levels[part] = later_level
        coarse = [LineSpan(0, 1, end, "coarse"), LineSpan(1, 17, 19, "coarse")]
        final = [LineSpan(0, 1, end, "refined"), LineSpan(1, 17, 19, "coarse_only")]
        checks, fixes = merge_level_onsets(final, coarse, {0: 1.0}, [["a", "i", "ya"], ["a"]],
                                           ["a iya", "a"], vocab, scores, times, step, levels)
        return final, checks, fixes

    def test_louder_complete_opening_wins_at_equal_phonetic_score(self):
        final, checks, fixes = self._compare()
        self.assertEqual(fixes, [{"line_id": 0, "old_start": 1, "start": 12, "end": 16}])
        self.assertEqual(checks[0]["opening"], "aiya")
        self.assertEqual((final[0].end, final[1].start), (16, 17))

    def test_equal_level_and_loud_incomplete_opening_keep_existing_cue(self):
        for options in ({"later_level": -26}, {"missing_sound": True}):
            with self.subTest(options=options):
                final, _, fixes = self._compare(**options)
                self.assertEqual(fixes, [])
                self.assertEqual(final[0].start, 1)

    def test_normal_cue_does_not_enter_level_reranking(self):
        final, checks, fixes = self._compare(end=5)
        self.assertEqual((checks, fixes), ([], []))
        self.assertEqual(final[0].start, 1)


if __name__ == "__main__":
    unittest.main()
