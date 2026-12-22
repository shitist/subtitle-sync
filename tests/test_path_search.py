"""End-to-end decoding on small, deterministic frame matrices."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np

from lyric_alignment import COARSE_PROFILE, PROFILE
from lyric_alignment.backend import _refinement_windows, spoken_text
from lyric_alignment.core import LineSpan, coarse_lines, decode_frames, make_targets
from lyric_alignment.endpoint_search import VocalEvidence, merge_acoustic_edges
from lyric_alignment.path_search import select_paths
from lyric_alignment.resources import MMS_REVISION
from lyric_alignment.workflow import load_coarse_cache


VOCAB = {key: i for i, key in enumerate([*"abcdm|", "[PAD]"])}
WORD = "a"*10 + "b"*10 + "c"*10 + "d"*10
HARMONY = "_"*60 + "?"*140 + "_"*30


def song(seq, text, competing_score=-3.4):
    values = np.full((len(seq), len(VOCAB)), -8., np.float32)
    for i, letter in enumerate(seq):
        if letter == "?":
            # The harmony resembles 'm' but 'd' still beats the blank by a lot.
            values[i, VOCAB["m"]] = -.2
            values[i, VOCAB["d"]] = competing_score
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
    def test_second_move_must_beat_the_first_repair(self):
        # Two competing sounds with different similarity to the last vowel.
        # The first pass removes only the more distant one.
        _, _, targets, owners, evidence, duration = song(WORD + "?"*40 + "_"*120 + "?"*200, ["abcd"])
        evidence.values[40:80, VOCAB["d"]] = -1.8
        path = decode_frames(evidence.values, targets, VOCAB["[PAD]"])
        for final_score, expected in ((.80, .8), (.54, 1.6)):
            def verify_tail(window, *, ownership, review):
                score = final_score if window.end < 1.5 else .55 if window.end < 7 else .1
                return ([LineSpan(0, window.start, window.end, "refined", 1., score)],
                        [dict(start=window.start, end=window.end, score=score, margin=.3)], .9, [])

            rows = coarse_lines(path, owners, evidence.values, targets, evidence.times, .02, 1)
            checks = select_paths(rows, path, targets, owners, evidence, duration, verify_tail)
            self.assertTrue(checks[0]["applied"])
            self.assertAlmostEqual(checks[0]["alternative"][0]["end"], 1.6)
            self.assertAlmostEqual(checks[1]["verification"][0]["old"]["score"], .55)
            self.assertAlmostEqual(rows[0].end, expected)

    def test_relocate_two_lines_when_first_belongs_inside_the_second_crop(self):
        # Competing vowels before the lyrics pull the entire first occurrence
        # away. The second occurrence owns BOTH correct locations initially.
        rows, _, targets, owners, evidence, duration = song(
            "?" * 500 + WORD + "|" + WORD, ["abcd", "abcd"], competing_score=-1.6)
        evidence.values[400:500, VOCAB["a"]] = -1.
        evidence.values[400:500, VOCAB["d"]] = -8.
        path = decode_frames(evidence.values, targets, VOCAB["[PAD]"])
        rows = coarse_lines(path, owners, evidence.values, targets, evidence.times, .02, 2)
        self.assertLess(rows[0].end, 10.)
        self.assertLess(rows[1].start, 10.)
        checks = select_paths(rows, path, targets, owners, evidence, duration, verify)
        np.testing.assert_allclose([(r.start, r.end) for r in rows], [(10., 10.8), (10.82, 11.62)])
        self.assertTrue(any(c["applied"] and c["line_ids"] == [0, 1] for c in checks))
        json.dumps(checks, allow_nan=False)

    def test_competing_voice_in_a_long_tail_requires_independent_confirmation(self):
        # The wrong final vowel beats the old background state for ten seconds.
        for n in (150, 420, 580, 850, 1300):
            rows, *args = song(WORD + "?" * n, ["abcd"], competing_score=-1.6)
            self.assertAlmostEqual(rows[0].end, .8 + n * .02)
            checks = select_paths(rows, *args, verify)
            self.assertEqual([c["reason"] for c in checks if c["applied"]], ["compact_phrases"])
            self.assertAlmostEqual(rows[0].end, .8)
            json.dumps(checks, allow_nan=False)

        rows, *args = song(WORD + "?" * 520, ["abcd"], competing_score=-1.6)
        before = rows.copy()
        same = Mock(return_value=verify(Mock(start=0., end=1., keep_ids=(0,)), ownership={}, review=True))
        checks = select_paths(rows, *args, same)
        self.assertTrue(checks)
        self.assertEqual(rows, before)

    def test_short_dispute_is_verified_even_below_warning_threshold(self):
        rows, *args = song(WORD + "?" * 50, ["abcd"], competing_score=-1.6)
        self.assertAlmostEqual(rows[0].end, 1.8)

        def check(window, **kwargs):
            hits, phones, agreement, extra = verify(window, **kwargs)
            if window.end > 1.5:
                hits[0].acoustic_score = .05
            return hits, phones, agreement, extra

        checks = select_paths(rows, *args, check)
        self.assertTrue(any(c["applied"] for c in checks))
        self.assertAlmostEqual(rows[0].end, .8)

    def test_repair_does_not_regroup_distant_lyrics(self):
        rows = [LineSpan(i, i * 6., i * 6. + 5., "coarse") for i in range(16)]
        rows[2] = LineSpan(2, 12., 27., "coarse")
        for row in rows[3:]:
            row.start += 10
            row.end += 10
        original = _refinement_windows(rows, 110, [])
        check = dict(applied=True, reason="compact_phrases", original=[rows[2].record()])
        rows[2] = LineSpan(2, 12., 17., "coarse")
        updated = _refinement_windows(rows, 110, [check])
        self.assertEqual(sorted(i for w in updated for i in w.keep_ids), list(range(len(rows))))
        for window in original:
            if 2 not in window.context_ids:
                self.assertIn(window, updated)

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
            checks = select_paths(rows, *args, verifier)
            self.assertTrue(checks)
            for check in checks:
                self.assertFalse(check["applied"])
                self.assertIn(check["reason"], {"verification_failed", "unconfirmed_phrases",
                                                "unconfirmed_compact_path"})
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
                                           ("ja-mms-frame-background-fp32-v4", [], False),
                                           ("ja-mms-frame-background-fp32-v5", [], False),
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
