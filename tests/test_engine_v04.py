import json
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from lyric_alignment import backend
from lyric_alignment.core import LineSpan
from lyric_alignment.endpoint_search import VocalEvidence, endpoint_windows, merge_acoustic_edges
from lyric_alignment.phrase_search import Candidate, joint_paths, review_repeated_phrases


def mms_vocabulary():
    return {key: index for index, key in enumerate(["|", *"abcdefghijklmnopqrstuvwxyz'", "[UNK]", "[PAD]"])}


def edge(phone, start, end, *, word="test"):
    return {"line_id": 0, "word": word, "phone": phone, "start": start, "end": end,
            "score": .6, "margin": .3, "missing": end <= start}


def attempts(start, end):
    return [{"start": edge("a", start + delta, start + .1 + delta),
             "end": edge("t", end - .1 + delta, end + delta),
             "start_time": 8., "end_time": 14., "coverage": .9} for delta in (0, .01)]


class EndpointTests(unittest.TestCase):
    def test_complete_word_can_replace_clipped_onsets_but_not_credible_audio(self):
        base = LineSpan(0, 9., 13., "coarse")
        phones = [dict(edge("a", 10.1, 10.15), score=.21),
                  edge("t", 10.15, 10.3), edge("s", 12.9, 13., word="last")]
        views = attempts(9., 13.)
        for view, mode in zip(views, ("isolated", "wider_context")):
            view.update(mode=mode, ownership=[8.8, 13.5],
                        start=dict(edge("a", 8.79, 8.8), score=-.2, margin=.05))
        evidence = Mock()
        def counts(a, b, letters):
            return dict(frames=55, voiced_frames=18, edge_letter_frames=2)
        evidence.interval.side_effect = counts
        line, report = self.merge(base, phones, views, evidence)
        self.assertEqual(line.start, 10.1)
        self.assertEqual(report["start"]["alternatives"][0]["outweighed"],
                         ["insufficient_contraction_support"])
        for change in (dict(ownership=[8.1, 13.5]), dict(start=edge("a", 9., 9.08))):
            self.assertEqual(self.merge(base, phones, [views[0], {**views[1], **change}], evidence)[0].start, 9.)
        evidence.interval.side_effect = None
        evidence.interval.return_value = dict(frames=55, voiced_frames=40, edge_letter_frames=20)
        self.assertEqual(self.merge(base, phones, views, evidence)[0].start, 9.)

    def merge(self, coarse, original, views, evidence=None, *, neighbors=(), overlap=()):
        lines, reports = merge_acoustic_edges(
            [*neighbors, coarse], [LineSpan(coarse.line_id, None, None, "unresolved", .95)],
            {coarse.line_id: original}, ["at"] * (len(neighbors) + 1), 14., evidence,
            {coarse.line_id: views}, overlap_candidates=overlap,
        )
        return lines[-1], reports[-1]

    def test_supported_onset_is_applied_when_unsupported_tail_would_consume_an_interlude(self):
        coarse = LineSpan(0, 10., 12., "coarse")
        original = [edge("a", 10.35, 10.45), edge("t", 12.5, 12.6)]
        evidence = Mock()
        evidence.interval.return_value = {"frames": 10, "voiced_frames": 0, "edge_letter_frames": 0}
        final, report = self.merge(coarse, original, attempts(10.35, 12.6), evidence)
        self.assertEqual(report["start"]["status"], "applied")
        self.assertEqual(report["end"]["status"], "rejected")
        self.assertIn("interlude_protection", report["end"]["reasons"])
        self.assertEqual((final.start, final.end), (10.35, 12.))
        self.assertTrue(report["combined_candidate"]["applied"])
        self.assertIn("partial_tifa_refinement", final.flags)
        self.assertEqual((coarse.start, coarse.end), (10., 12.))

    def test_partial_refinement_keeps_valid_tail_when_opening_phone_is_missing(self):
        coarse = LineSpan(0, 10., 12., "coarse")
        final, report = self.merge(coarse, [edge("a", 10.25, 10.25), edge("t", 11.82, 11.98)], [])
        self.assertTrue(report["start"]["edge_phone"]["missing"])
        self.assertEqual((final.start, final.end), (10., 11.98))
        self.assertEqual(report["end"]["source"], "grouped")

    def test_each_endpoint_can_come_from_a_different_window(self):
        coarse = LineSpan(0, 10., 12., "coarse")
        original = [edge("a", 10.14, 10.26, word="head"), edge("t", 11.99, 11.99, word="tail")]
        views = attempts(10.13, 12.12)
        for mode, view in zip(("isolated", "wider_context"), views, strict=True):
            view.update(mode=mode, start=dict(view["start"], word="head", score=.03),
                        end=dict(view["end"], word="tail"))
        evidence = Mock()
        evidence.interval.side_effect = lambda start, end, letters: {
            "frames": 6, "voiced_frames": int(start > 11.) * 5, "edge_letter_frames": int(start > 11.) * 3,
        }
        result, report = self.merge(coarse, original, views, evidence)
        self.assertEqual(result.start, 10.14)
        self.assertGreater(result.end, 12.)
        self.assertEqual(report["start"]["source"], "grouped")
        self.assertIn(report["end"]["source"], ("isolated", "wider_context"))

    def test_independent_context_can_recover_missing_phone_despite_more_than_80ms_drift(self):
        coarse = LineSpan(0, 10., 12., "coarse")
        original = [edge("a", 10.25, 10.25), edge("t", 11.9, 12.)]
        evidence = Mock()
        evidence.interval.return_value = {"frames": 7, "voiced_frames": 6, "edge_letter_frames": 3}
        views = attempts(9.88, 12.)
        views[0].update(mode="isolated", start=edge("a", 9.88, 10.05))
        views[1].update(mode="wider_context", start=edge("a", 9.97, 10.12))
        final, report = self.merge(coarse, original, views, evidence)
        self.assertIn(final.start, (9.88, 9.97))
        self.assertTrue(report["start"]["applied"])
        self.assertGreater(report["start"]["context_positions"][1] - report["start"]["context_positions"][0], .08)

    def test_conflicting_onset_and_weak_full_context_can_be_reviewed_without_moving_neighbors(self):
        coarse = LineSpan(1, 10., 12., "coarse")
        neighbors = [LineSpan(0, 8., 9.98, "coarse")]
        original = [edge("a", 10.25, 10.25), edge("t", 11.9, 12.)]
        views = attempts(9.88, 12.12)
        views[0].update(mode="isolated", start=dict(views[0]["start"], score=.02), end=edge("t", 12.15, 12.30))
        views[1].update(mode="wider_context")
        evidence = Mock()
        evidence.interval.return_value = {"frames": 7, "voiced_frames": 6, "edge_letter_frames": 3}
        final, report = self.merge(coarse, original, views, evidence, neighbors=neighbors)
        self.assertEqual(final.start, 10.)
        self.assertEqual(report["start"]["status"], "possible_acoustic_overlap")
        self.assertTrue(any(candidate["source"] == "isolated" and
                            "weak_edge_phoneme_support" in candidate["reasons"] and candidate["start"] == 9.88
                            for candidate in report["review_candidates"]))

    def test_collapsed_and_boundary_limited_paths_do_not_create_combined_cues(self):
        coarse = LineSpan(0, 10., 12., "coarse")
        evidence = Mock()
        evidence.interval.return_value = {"frames": 10, "voiced_frames": 0, "edge_letter_frames": 0}
        views = attempts(11.5, 11.65)
        views[0]["mode"], views[1]["mode"] = "isolated", "wider_context"
        final, report = self.merge(coarse, [], views, evidence)
        self.assertGreater(final.end - final.start, 1.)
        self.assertIn("large_phrase_contraction", report["start"]["reasons"])
        for view in views:
            view["start_time"] = 11.48
        final, report = self.merge(coarse, [], views, evidence)
        self.assertIn("candidate_at_crop_limit", report["start"]["reasons"])

    def test_identical_crop_with_no_extra_context_is_not_two_views(self):
        self.assertEqual(endpoint_windows([LineSpan(0, .1, .6, "coarse")], 0, 1.), [])


class RepeatTests(unittest.TestCase):
    def test_two_paths_keep_skip_and_allow_overlapping_distinct_responses(self):
        first = Candidate(3, 18, .85)
        response = Candidate(14, 26, .7)
        later = Candidate(37, 55, .8)
        ranked = joint_paths([[first], [response], [later]], [1., 1., 1.], ["ab", "ac", "ab"], .05)
        self.assertEqual(ranked[0][1], (first, response, later))
        self.assertIn(None, ranked[1][1])
        same_phrase = joint_paths([[first], [response]], [1., 1.], ["ab", "ab"], .05)
        self.assertIn(None, same_phrase[0][1])

    def test_repeats_and_distinctive_tail_respect_anchors_and_do_not_consume_interlude(self):
        vocabulary = mms_vocabulary()
        step = .02
        frames = np.full((600, len(vocabulary)), -10., np.float32)
        frames[:, vocabulary["[PAD]"]] = 0.
        for start, text in [(60, "ab"), (125, "ab"), (172, "ac"), (460, "ab")]:
            for index, char in enumerate(text):
                positions = slice(start + index * 4, start + (index + 1) * 4)
                frames[positions, vocabulary[char]] = 0.
                frames[positions, vocabulary["[PAD]"]] = -8.
        evidence = VocalEvidence(frames, np.arange(len(frames)) * step, step, vocabulary)
        roman = ["intro", "ab", "ab", "ac", "ab", "finish"]
        coarse = [LineSpan(i, start, end, "coarse", 1., .6) for i, (start, end) in
                  enumerate([(.2, 1.), (1.1, 1.4), (2.4, 2.65), (3.3, 3.7), (4., 9.4), (10., 11.)])]
        report, = review_repeated_phrases(roman, coarse, 12., evidence)
        self.assertEqual(report["line_ids"], [1, 2, 3, 4])
        self.assertEqual(report["anchors"], {"left_line_id": 0, "right_line_id": 5, "start": 1., "end": 10.,
                                             "end_source": "neighbor"})
        self.assertIsNotNone(report["alternate"])
        chosen = report["best"]["lines"]
        self.assertAlmostEqual(chosen[2]["start"], 3.44, delta=.12)
        self.assertGreater(chosen[3]["start"], 9.)
        self.assertTrue(all(item["start"] is None or item["end"] - item["start"] < .35 for item in chosen))


class CacheIntegrationTests(unittest.TestCase):
    def setUp(self):
        from g2pflow import G2PGroup, G2PReading, G2PWord

        self.addCleanup(self._stop)
        self.stack = ExitStack()
        self.folder = Path(self.stack.enter_context(TemporaryDirectory()))
        self.audio = self.folder / "audio.wav"
        self.audio.write_bytes(b"track-a")
        self.cache = self.folder / "cache"
        vocabulary = mms_vocabulary()
        (self.folder / "vocab.json").write_text(json.dumps(vocabulary), encoding="utf-8")
        self.lyrics = ["aye", "bay", "cay"]
        self.word = lambda text: G2PWord(text, "en", [G2PReading([[G2PGroup(text, ["a"])]])])
        self.coarse = [LineSpan(i, start, start + 1., "coarse", 1., .7) for i, start in enumerate([5., 37., 69.])]
        for name in ("check_runtime", "_load_tifa_config", "_pipeline", "decode_frames"):
            self.stack.enter_context(patch.object(backend, name))
        backend._load_tifa_config.return_value = ({}, Mock())
        self.stack.enter_context(patch.object(backend, "prepare_mms", return_value=self.folder))
        self.stack.enter_context(patch.object(backend, "prepare_tifa", return_value=(self.folder, self.folder)))
        self.stack.enter_context(patch.object(backend, "coarse_lines", side_effect=lambda *_: self.coarse))
        self.stack.enter_context(patch("importlib.metadata.version", return_value="test"))
        self.load_tifa = self.stack.enter_context(patch.object(backend, "_load_tifa", return_value=(Mock(sample_rate=48000), {}, {})))
        self.read_audio = self.stack.enter_context(patch.object(backend, "read_audio", side_effect=lambda p, rate: np.zeros(rate * 80, np.float32)))
        self.stack.enter_context(patch.object(backend, "prepare_pronunciations",
                                              side_effect=lambda pipeline, text, **kwargs: ([[self.word(item)] for item in text], text)))
        times = np.arange(3999, dtype=np.float64) * .02 + .0025
        # The pinned MMS head has two columns without vocabulary entries.
        frames = np.zeros((len(times), 32), np.float32)
        self.mms = self.stack.enter_context(patch.object(backend, "_mms_probabilities", return_value=(frames, times, .02)))

        def refine(_, __, audio, words, window, coarse, **kwargs):
            row, = (coarse[i] for i in window.keep_ids)
            line = LineSpan(row.line_id, row.start + .1, row.end - .1, "refined", 1., .5)
            phones = [{**edge("a", line.start, line.end, word=words[row.line_id][0].text), "line_id": row.line_id}]
            return [line], phones, .9

        self.refine = self.stack.enter_context(patch.object(backend, "_refine_window", side_effect=refine))

    def _stop(self):
        self.stack.close()

    def align(self, **kwargs):
        return backend.align_audio(self.audio, self.lyrics, progress=lambda *_: None, cache_dir=self.cache, **kwargs)

    def test_frames_repeat_across_text_and_only_changed_or_requested_windows_recompute(self):
        cold = self.align()
        self.assertEqual(cold["cache_stats"]["mms_frames"], "miss")
        self.assertEqual(cold["cache_stats"]["tifa_windows"]["misses"], 3)
        self.assertEqual(cold["cache_stats"]["endpoint_windows"]["misses"], 6)
        self.assertEqual(self.load_tifa.call_count, 1)
        hit = self.align(coarse_cache=cold)
        self.assertEqual(hit["lines"], cold["lines"])
        self.assertEqual(hit["cache_stats"]["tifa_windows"]["hits"], 3)
        self.assertEqual(hit["cache_stats"]["endpoint_windows"]["hits"], 6)
        self.assertEqual(hit["cache_stats"]["mms_frames"], "hit")
        self.assertEqual(self.load_tifa.call_count, 1)
        self.assertEqual(self.read_audio.call_count, 3)
        self.lyrics[1] = "day"
        changed = self.align()
        self.assertEqual(changed["cache_stats"]["tifa_windows"]["hits"], 2)
        self.assertEqual(self.refine.call_args.args[4].keep_ids, (1,))
        self.assertEqual(self.mms.call_count, 1)
        requested = self.align(recompute=(2, 2))
        self.assertEqual(requested["cache_stats"]["tifa_windows"]["hits"], 2)
        self.assertEqual(self.refine.call_args.args[4].keep_ids, (2,))
        self.coarse[0].end = 6.1
        constraint = self.align()
        self.assertEqual(constraint["cache_stats"]["tifa_windows"]["hits"], 1)

    def test_different_waveform_and_refresh_bypass_old_entries_and_bad_frames_recover(self):
        first = self.align()
        self.audio.write_bytes(b"track-b")
        other = self.align(coarse_cache=first)
        self.assertNotEqual(first["audio_sha256"], other["audio_sha256"])
        self.assertEqual(other["cache_stats"]["mms_frames"], "miss")
        self.assertEqual(other["cache_stats"]["tifa_windows"]["hits"], 0)
        self.assertEqual(backend.decode_frames.call_count, 2)
        refreshed = self.align(refresh=True, coarse_cache=other)
        self.assertEqual(refreshed["cache_stats"]["mms_frames"], "refreshed")
        self.assertEqual(refreshed["cache_stats"]["tifa_windows"]["hits"], 0)
        for entry in (self.cache / "mms").glob("*.npz"):
            entry.write_bytes(b"corrupt")
        repaired = self.align()
        self.assertEqual(repaired["cache_stats"]["mms_frames"], "miss")
        self.assertEqual(repaired["cache_stats"]["tifa_windows"]["hits"], 3)

    def test_failed_window_retries_and_experiments_keep_the_same_acoustic_lines(self):
        normal = self.refine.side_effect

        def fail_middle(*args, **kwargs):
            if args[4].keep_ids == (1,):
                raise ValueError("synthetic decoding failure")
            return normal(*args, **kwargs)

        self.refine.side_effect = fail_middle
        failed = self.align()
        self.assertEqual(failed["cache_stats"]["tifa_windows"]["errors"], 1)
        self.assertIn("error", failed["windows"][1])
        self.refine.side_effect = normal
        recovered = self.align()
        self.assertEqual(recovered["cache_stats"]["tifa_windows"]["hits"], 2)
        experiment = self.align(experimental=True)
        self.assertEqual(recovered["lines"], experiment["lines"])
        self.assertEqual(experiment["cache_stats"]["tifa_windows"]["hits"], 3)
        self.assertGreater(recovered["cache_stats"]["endpoint_windows"]["misses"], 0)
        replay = self.align(experimental=True)
        self.assertEqual(replay["endpoint_checks"], experiment["endpoint_checks"])
        self.assertGreater(replay["cache_stats"]["endpoint_windows"]["hits"], 0)

    def test_batch_reuses_warm_resources_and_releases_tifa_before_loading_mms(self):
        from lyric_alignment.kanjidic2 import KanjiFallbackConverter, KanjiFallbackPipeline

        converter = object.__new__(KanjiFallbackConverter)
        converter.fallback_words = {"previous song"}
        backend._pipeline.return_value = KanjiFallbackPipeline(converters=[converter])
        pronunciation = backend.prepare_pronunciations.side_effect
        fallback_at_start, tifa_at_mms_load = [], []
        emissions = self.mms.return_value

        def prepare(*args, **kwargs):
            fallback_at_start.append(set(converter.fallback_words))
            converter.fallback_words.add("current song")
            return pronunciation(*args, **kwargs)

        def mms(*args):
            current = backend._batch_models.get()
            tifa_at_mms_load.append(current.refiner if current is not None else None)
            return emissions

        backend.prepare_pronunciations.side_effect = prepare
        self.mms.side_effect = mms
        with backend.batch_session():
            resources = backend._batch_models.get()
            first = self.align()
            self.lyrics[1] = "day"
            second = self.align()
            self.assertEqual(second["cache_stats"]["mms_frames"], "hit")
            self.assertEqual(second["cache_stats"]["tifa_windows"]["misses"], 1)
            self.assertEqual(self.mms.call_count, 1)
            self.assertEqual(self.load_tifa.call_count, 1)
            self.assertEqual(backend._pipeline.call_count, 1)
            self.audio.write_bytes(b"track-b")
            third = self.align()
            self.assertNotEqual(third["audio_sha256"], first["audio_sha256"])
            self.assertEqual(self.load_tifa.call_count, 2)
            self.assertEqual(tifa_at_mms_load, [None, None])
            self.assertEqual(fallback_at_start, [set(), set(), set()])
        self.assertIsNone(backend._batch_models.get())
        self.assertIsNone(resources.refiner)
        self.assertIsNone(resources.resources)

    def test_batch_can_reuse_only_pronunciation_resources(self):
        with backend.batch_session(reuse_tifa=False):
            self.align()
            self.lyrics[1] = "day"
            self.align()
            self.assertEqual(backend._pipeline.call_count, 1)
            self.assertEqual(self.load_tifa.call_count, 2)
            self.assertIsNone(backend._batch_models.get().refiner)


if __name__ == "__main__":
    unittest.main()
