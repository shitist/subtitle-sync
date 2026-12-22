import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import alignment_cache as cache
from backend_manifest import manifest, verify_bundle, MANIFEST
from lyric_alignment import PROFILE
from lyric_alignment.workflow import valid_result, process_known_lyrics
import review_project as rp
import subtitle_sync as sync
from tools.evaluate_review import evaluate, template


class ProjectTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.lyrics = self.root / "lyrics.txt"
        self.video = self.root / "video.webm"
        self.video.write_bytes(b"mock video")
        self.output = self.root / "out.mp4"
        self.report = sync.plan_output(self.video, self.output).report
        self.lyrics.write_text("あ|甲\nい|乙\nあ|丙", encoding="utf8")
        env = patch.dict(os.environ, SUBTITLE_WORK_CACHE=str(self.root/"cache"), SUBTITLE_CACHE_MB="100")
        env.start()
        self.addCleanup(env.stop)

    def project(self):
        return rp.open_project(self.lyrics, self.output)

    def test_input_formats_and_physical_lines(self):
        self.lyrics.write_text("中文一\n\n中文二\n\n\n英語\nEnglish", encoding="utf16")
        self.assertEqual([r["physical"] for r in self.project()["rows"]], [[6, 1], [7, 3]])
        self.lyrics.write_text("あ|甲\nい\nう|丙", encoding="utf-8-sig")
        with self.assertRaisesRegex(ValueError, "第 2 行"):
            self.project()
        self.lyrics = self.lyrics.with_suffix(".lrc")
        self.lyrics.write_text("[ar:x]\n[01:22.03]あ|甲", encoding="utf8")
        self.assertEqual(self.project()["rows"][0]["source"], "あ")
        self.lyrics.write_text("[00:00.1][00:10.1]あ|甲", encoding="utf8")
        with self.assertRaisesRegex(ValueError, "多个时间"):
            self.project()

    def test_import_is_transactional_and_repeat_identity_is_stable(self):
        project = self.project()
        self.assertNotEqual(project["rows"][0]["id"], project["rows"][2]["id"])
        srt = self.root / "edit.srt"
        srt.write_text("1\n00:00:01,000 --> 00:00:01,500\n甲\n\n2\n00:00:02,000 --> 00:00:02,100\n乙\n\n"
                       "3\n00:00:03,125 --> 00:00:03,300\n丙\n", encoding="utf-8-sig")
        imported = rp.import_srt(project, srt)
        self.assertIsNone(project["rows"][0]["start"])
        rp.save_project(imported, self.output)
        self.lyrics.write_text("あ|新译文\nい|乙\nあ|丙", encoding="utf8")
        self.assertEqual(self.project()["rows"][2]["start"], 3.125)
        with self.assertRaisesRegex(ValueError, "文字"):
            rp.import_srt(self.project(), srt)
        self.lyrics.write_text("い|乙\nあ|甲\nあ|丙", encoding="utf8")
        with self.assertRaisesRegex(ValueError, "原词"):
            self.project()

    def test_repetition_or_short_rejected_candidate_alone_is_not_an_alert(self):
        rows = rp.review_rows(rp.parse_pairs(self.lyrics), {
            "lines": [{"line_id": i, "stage": "refined", "start": i, "end": i+.7} for i in range(3)],
            "coarse": [{"line_id": 1, "start": 1, "end": 2}],
            "refinement": [{"line_id": 1, "start": 1.3, "end": 1.36}]})
        self.assertEqual([row["risk"] for row in rows], [0, 0, 0])
        self.assertEqual(self.project()["rows"][1]["risk"], 0)

    def test_only_triggering_lines_in_repeat_passage_are_alerted(self):
        pairs = [{"source": "同一句", "text": "副歌"} for _ in range(9)]
        lines = [dict(line_id=i, start=i, end=i + .7) for i in range(8)]
        for i in (2, 5):
            lines[i].update(end=i + .2, flags=["missing_edge_phoneme"])
        lines.append(dict(line_id=8, start=None, end=None))
        rows = rp.review_rows(pairs, dict(lines=lines, repeat_line_ids=list(range(8))))
        self.assertEqual([(r["line"], r["risk"]) for r in rows if r["risk"]], [(3, 2), (6, 2), (9, 3)])
        self.assertTrue(all("group" not in row for row in rows))

    def test_reject_out_of_order_and_rounded_empty_cues(self):
        for t in ([(6, 7), (2, 3)], [(1, 1.0003), (2, 3)]):
            result = {"duration": 10, "lines": [dict(line_id=i, start=a, end=b, stage="refined")
                                               for i, (a, b) in enumerate(t)]}
            self.assertFalse(valid_result(result, 2))

    def test_export_fits_legacy_manual_edges_and_expires_old_confirmation(self):
        from lyric_alignment.workflow import _assemble
        pairs = rp.parse_pairs(self.lyrics)
        ids = rp.source_ids([p["source"] for p in pairs])
        result = dict(duration=4, lines=[dict(line_id=i, start=i, end=i+1, stage="refined")
                                         for i in range(3)])
        result["lines"][0].update(end=.3, flags=["missing_edge_phoneme"])
        edits = {ids[0]: dict(confirmed_ms=[0, 300]), ids[1]: dict(start=.4, end=2.2)}
        display, aligned, summary = _assemble(pairs, result, edits, sync)
        self.assertEqual(summary["review_lines"], [])
        self.assertEqual(summary["locked_lines"], [2])
        self.assertEqual(summary["timeline_warnings"], [])
        self.assertEqual((aligned[0].end, aligned[2].start), (.3, 2.2))
        self.assertEqual(display[2]["time_sources"]["start"], "neighbor")
        edits[ids[1]]["start"] = .24
        display, aligned, summary = _assemble(pairs, result, edits, sync)
        self.assertEqual(summary["review_lines"], [1])
        self.assertEqual(aligned[0].end, .24)
        self.assertEqual(result["lines"][0]["end"], .3)

    def test_fit_skips_missing_lines_and_rejects_collapsed_hard_subtitle(self):
        rows = [dict(line=1, start=0, end=1), dict(line=2, start=None, end=None),
                dict(line=3, start=2, end=3)]
        rp.edit_timing(rows, 3, start=.75)
        self.assertEqual(rows[0]["end"], .75)
        self.assertIsNone(rows[1]["start"])
        with self.assertRaisesRegex(ValueError, "第 1 句将无法显示"):
            rp.edit_timing(rows, 3, start=.002)

    def test_shifted_unique_lock_survives_but_changed_repeat_is_not_reassigned(self):
        project = self.project()
        for i in (1, 2):
            project["rows"][i].update(lock_start=True, start=i+.1)
        rp.save_project(project, self.output)
        self.lyrics.write_text("新|新增\nあ|甲\nい|乙\nあ|丙\nあ|丁", encoding="utf8")
        conflicts = []
        new = rp.open_project(self.lyrics, self.output, conflicts=conflicts)
        self.assertEqual(conflicts, [3])
        self.assertEqual(new["rows"][2]["start"], 1.1)
        self.assertFalse(any(r["lock_start"] for r in new["rows"] if r["source"] == "あ"))

    def test_fresh_export_ignores_history_and_rotates_only_on_success(self):
        project = self.project()
        project["rows"][0].update(start=.1, lock_start=True, override="き")
        project["aliases"] = {"い": "う"}
        path = rp.save_project(project, self.output)
        previous = path.read_bytes()

        def run():
            return process_known_lyrics(self.video, self.lyrics, self.output, audio_source="original",
                                        no_burn=True, refresh=False, helpers=sync, project_options={"fresh": True})

        result = dict(duration=5, profile=PROFILE, lines=[
            dict(line_id=i, start=i, end=i+.8, stage="refined") for i in range(3)])
        with patch("lyric_alignment.workflow._infer", return_value=result) as infer, \
                patch.object(rp, "load_edits", side_effect=AssertionError("history read")), \
                patch("lyric_alignment.workflow.load_cache", side_effect=AssertionError("cache read")):
            with patch.object(sync, "generate_srt", side_effect=OSError("full disk")):
                with self.assertRaisesRegex(OSError, "full disk"):
                    run()
            self.assertEqual(path.read_bytes(), previous)
            self.assertEqual(run().status, "success")
            self.assertEqual(infer.call_args.args[2], ["あ", "い", "あ"])
            self.assertTrue(infer.call_args.args[5])
        self.assertEqual((path.parent / "backup" / path.name).read_bytes(), previous)
        self.assertFalse(self.project()["rows"][0]["lock_start"])
        self.assertFalse(self.project()["aliases"])

    def test_locked_export_and_recomputation(self):
        def infer(audio, sources, **kwargs):
            shift = .1 if kwargs.get("recompute") else 0
            return {"duration": 10, "profile": PROFILE, "lines": [
                dict(line_id=i, start=i+shift, end=i+.8, stage="refined") for i in range(3)]}

        def run(**opts):
            return process_known_lyrics(self.video, self.lyrics, self.output, audio_source="vocals", no_burn=True,
                                        refresh=False, helpers=sync, project_options=opts)

        with patch("lyric_alignment.backend.check_runtime"), \
                patch("lyric_alignment.backend.align_audio", side_effect=infer) as align, \
                patch("lyric_alignment.workflow.extract_timeline_audio",
                      side_effect=lambda video, out, _: out.write_bytes(b"mix"*40)), \
                patch.object(sync, "separate_vocals", side_effect=self._vocals) as separate:
            self.assertEqual(run().status, "success")
            project = self.project()
            project["rows"][0].update(start=.05, lock_start=True)
            rp.save_project(project, self.output)
            run()
            self.assertEqual(align.call_count, 1)
            project["rows"][1]["override"] = "いえ"
            rp.save_project(project, self.output)
            run()
            self.assertEqual(align.call_args.args[1], ["あ", "いえ", "あ"])
            self.assertEqual(align.call_args.kwargs["recompute"], (1, 1))
            self.assertEqual(separate.call_count, 1)
            self.assertTrue(separate.call_args.kwargs["deterministic"])
            report = json.loads(self.report.read_text(encoding="utf8"))
            self.assertEqual([r["start"] for r in report["subtitles"]], [.05, 1.1, 2])
            self.assertEqual(report["acoustic_alignment"]["lines"][0]["start"], 0)
            self.assertTrue(report["acoustic_alignment"]["cache_stats"]["vocals_hit"])
            labels = template(report)
            self.assertEqual(evaluate(report, labels)["listened"], 0)
            labels["labels"][0].update(listened=True, start=[.04,.06], end=[.7,.8])
            self.assertEqual(evaluate(report, labels)["start"]["median_ms"], 0)
            labels["labels"][0]["start"] = [1.2, 1.3]
            self.assertEqual(evaluate(report, labels)["severe_lines"], [1])

    @staticmethod
    def _vocals(mix, folder, *, deterministic):
        out = folder / "split.wav"
        out.write_bytes(b"vocals" * 30)
        return out

    def test_cleanup_respects_active_work_and_unowned_files(self):
        with cache.working_cache("a"*64) as bucket:
            (bucket/"data").write_bytes(b"cache")
            self.assertEqual(rp.clear_cache(), 0)
        marker = cache.root()/"mine"
        marker.write_bytes(b"private")
        self.assertGreaterEqual(rp.clear_cache(), 5)
        self.assertTrue(marker.is_file())
        self.assertFalse(bucket.exists())

    def test_manifest_has_all_runtime_files_and_missing_entry_rejected(self):
        data = manifest(Path(__file__).resolve().parents[1])
        self.assertIn("lyric_alignment/endpoint_search.py", data["files"])
        self.assertNotIn("lyric_alignment/conditioned_search.py", data["files"])
        (self.root/MANIFEST).write_text(json.dumps(data), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "缺少文件"):
            verify_bundle(self.root)


if __name__ == "__main__":
    unittest.main()
