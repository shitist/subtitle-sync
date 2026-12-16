import unittest

import numpy as np

from lyric_alignment.core import coarse_lines, decode_frames, make_targets
from tools.probe_background_alignment import align_with_background


class BackgroundTrialTests(unittest.TestCase):
    vocab = {"a": 0, "b": 1, "m": 2, "|": 3, "[PAD]": 4}

    def test_background_vocal_does_not_borrow_the_first_letter(self):
        values = np.log(np.asarray([
            [.79, .01, .18, .01, .01],
            *[[.04, .03, .91, .01, .01]] * 4,
            [.55, .05, .25, .05, .10],
            [.02, .92, .02, .02, .02],
            [.01, .01, .01, .01, .96],
        ]))
        times = np.arange(len(values), dtype=float)
        target, owners = make_targets(["ab"], self.vocab)
        old = coarse_lines(decode_frames(values, target, 4), owners, values, target, times, 1, 1)[0]
        self.assertEqual((old.start, old.end), (0, 7))
        new = align_with_background(values, times, 1, ["ab"], self.vocab)[0]
        self.assertEqual((new.start, new.end), (5, 7))

    def test_sustained_letters_and_silence(self):
        values = np.log(np.asarray([
            [.01, .01, .01, .01, .96],
            *[[.96, .01, .01, .01, .01]] * 3,
            *[[.01, .96, .01, .01, .01]] * 2,
            [.01, .01, .01, .01, .96],
        ]))
        new = align_with_background(values, np.arange(len(values)), 1, ["ab"], self.vocab)[0]
        self.assertEqual((new.start, new.end), (1, 6))
