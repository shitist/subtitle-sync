"""End-to-end decoding on small, deterministic frame matrices."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np

from lyric_alignment import COARSE_PROFILE, PROFILE
from lyric_alignment.backend import spoken_text
from lyric_alignment.core import LineSpan, coarse_lines, decode_frames, make_targets
from lyric_alignment.endpoint_search import VocalEvidence, merge_acoustic_edges
from lyric_alignment.path_search import select_paths
from lyric_alignment.resources import MMS_REVISION
from lyric_alignment.workflow import load_coarse_cache


VOCAB = {key: i for i, key in enumerate([*"abcdm|", "[PAD]"])}
WORD = "a"*10 + "b"*10 + "c"*10 + "d"*10
HARMONY = "_"*60 + "?"*140 + "_"*30


def song(seq, text):
    values = np.full((len(seq), len(VOCAB)), -8., np.float32)
    for i, letter in enumerate(seq):
        if letter == "?":
            # The harmony resembles 'm' but 'd' still beats the blank by a lot.
            values[i, VOCAB["m"]] = -.2
            values[i, VOCAB["d"]] = -3.4
            values[i, VOCAB["[PAD]"]] = -11.
        else:
            values[i, VOCAB[letter if letter != "_" else "[PAD]"]] = -.08
    times = np.arange(len(seq)) * .02
    targets, owners = make_targets(text, VOCAB)
    path = decode_frames(values, targets, VOCAB["[PAD]"])
    rows = coarse_lines(path, owners, values, targets, times, .02, len(text))
    return rows, path, targets, owners, VocalEvidence(values, times, .02, VOCAB), len(seq) * .02


def verify(window, *, ownership, review):
    left, right = window.start, window.end
    i, = window.keep_ids
    score = .72 if right - left < 2 else .05
    return ([LineSpan(i, left, right, "refined", 1., score)],
            [dict(start=left, end=right, score=score, margin=.3)], .9, [])


class PathTests(unittest.TestCase):
    def test_unwritten_vocal_after_main_lyric(self):
        rows, *args = song(WORD + HARMONY, ["abcd"])
        self.assertGreater(rows[0].end, 4)
        check, = select_paths(rows, *args, verify)
        self.assertTrue(check["applied"])
        self.assertAlmostEqual(rows[0].end, .8)
        json.dumps(check, allow_nan=False)

    def test_unwritten_vocal_between_repetitions_keeps_second_occurrence(self):
        rows, *args = song(WORD + "|" + HARMONY + WORD, ["abcd", "abcd"])
        previous = rows[1]
        select_paths(rows, *args, verify)
        self.assertAlmostEqual(rows[0].end, .8)
        self.assertEqual(rows[1], previous)
        self.assertGreater(rows[1].start, 5.)

    def test_no_move_on_failed_or_contradictory_verification(self):
        for verifier in (Mock(side_effect=RuntimeError("offline")),
                         Mock(return_value=verify(Mock(start=0., end=1., keep_ids=(0,)), ownership={}, review=True))):
            rows, *args = song(WORD + HARMONY, ["abcd"])
            before = rows.copy()
            check, = select_paths(rows, *args, verifier)
            self.assertFalse(check["applied"])
            self.assertEqual(rows, before)

    def test_protect_sustained_note_fast_lines_silence_and_written_vocals(self):
        for seq, text in [(WORD + "d"*600, ["abcd"]), (WORD + "|mmmmm", ["abcd", "m"]),
                          ("abcd|abcd", ["abcd", "abcd"]), (WORD + "|" + "_"*800 + WORD, ["abcd"]*2)]:
            rows, *args = song(seq, text)
            before = rows.copy()
            select_paths(rows, *args, Mock(side_effect=AssertionError("unexpected candidate")))
            self.assertEqual(rows, before)
            self.assertAlmostEqual(rows[-1].end, len(seq) * .02)

    def test_background_never_skips_a_required_label_even_when_all_frames_are_weak(self):
        rng = np.random.default_rng(493)
        for n in (5, 6, 15, 150):
            values = rng.uniform(-8, 0, size=(n, 4))
            path = decode_frames(values, np.array([0, 1, 1, 2, 0]), 3,
                                 background=([0, 2, 5], np.zeros(n), 1.))
            used = path[path >= 0]
            np.testing.assert_array_equal(np.unique(used), np.arange(5))
            self.assertTrue(np.all(np.diff(used) >= 0))

    def test_silent_gap_cannot_be_upgraded_inside_word(self):
        with self.assertRaises(ValueError):
            decode_frames(np.zeros((5, 3)), np.array([0, 1]), 2, np.array([True, False, True]),
                          background=([1], np.zeros(5), 1.))

    def test_ellipsis_does_not_request_repetition(self):
        for text in ("まだ君を", "One more time", "声（こえ）"):
            for suffix in ("……", "...", "…"):
                self.assertEqual(spoken_text(text + suffix).strip(), spoken_text(text).strip())

    def test_v15_and_failed_path_verification_are_not_coarse_cache_hits(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "report.json"
            expected = {"profile": PROFILE, "video": "same"}
            for version, checks, reuse in (("ja-mms-frame-overlap-fp32-v3", [], False),
                                           (COARSE_PROFILE, [{"error": "offline"}], False),
                                           (COARSE_PROFILE, [], True)):
                result = {"coarse_profile": version, "models": {"coarse_revision": MMS_REVISION},
                          "coarse": [LineSpan(0, 1., 3., "coarse").record()], "path_checks": checks}
                path.write_text(json.dumps({"metadata": {"profile": "old", "video": "same"},
                                            "acoustic_alignment": result}), encoding="utf8")
                self.assertEqual(load_coarse_cache(path, expected) is not None, reuse)


class ConsensusTests(unittest.TestCase):
    def evaluate(self, hits, count=2):
        def phone(t):
            return dict(word="a", phone="a", start=t, end=t+.1, score=.75, margin=.4)
        base = LineSpan(0, 1., 4., "coarse")
        row = LineSpan(0, 1.55, 4., "refined", 1., .7)
        phones = [phone(1.55), phone(3.9)]
        views = [dict(mode=mode, start=phone(1.55), end=phone(3.9), start_time=.2*i, end_time=5.,
                      coverage=1., start_word=dict(phones=1, sounded=1, supported=1, supported_seconds=.1))
                 for i, mode in enumerate(("isolated", "wider_context")[:count])]
        evidence = Mock()
        evidence.interval.return_value = dict(frames=28, voiced_frames=20, edge_letter_frames=hits)
        rows, details = merge_acoustic_edges([base], [row], {0: phones}, ["ab"], 5., evidence, {0: views})
        return rows[0], details[0]["start"]

    def test_consensus_can_overcome_a_moderate_edge_risk(self):
        row, detail = self.evaluate(6)
        self.assertAlmostEqual(row.start, 1.55)
        self.assertIn("possible_lost_edge_audio", detail["alternatives"][0]["outweighed"])

    def test_protect_sustained_audio_and_require_three_views(self):
        for hits, count in [(24, 2), (6, 1)]:
            row, detail = self.evaluate(hits, count)
            self.assertEqual(row.start, 1.)
            self.assertFalse(detail["applied"])
