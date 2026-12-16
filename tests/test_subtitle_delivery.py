"""Delivery, cancellation and real FFmpeg time-axis regressions."""

import array
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import subtitle_delivery as delivery
import subtitle_sync as sync


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        self.video = self.root / "in.mp4"
        self.video.write_bytes(b"original-video")
        self.plan = delivery.plan_output(self.video, self.root / "out.mp4")

    def test_commit_failure_rolls_back_all_artifacts_and_keeps_new_subtitle(self):
        self.plan.prepare()
        for suffix, data in (("srt", b"old srt"), ("report", b"old report"), ("video", b"old video")):
            getattr(self.plan, suffix).write_bytes(data)
        self.plan.manifest.write_bytes(b'{"run_id":"old"}')
        replace = os.replace

        def fail_report(source, target):
            if Path(source).parent.name == "promotion" and Path(target) == self.plan.report:
                raise PermissionError("report is in use")
            return replace(source, target)

        with delivery.OutputRun(self.plan, inputs=(self.video,)) as run:
            for suffix in ("srt", "report", "video"):
                getattr(run, suffix).write_text(f"new {suffix}", encoding="utf-8")
            with patch.object(delivery.os, "replace", side_effect=fail_report):
                with self.assertRaisesRegex(PermissionError, "report is in use"):
                    run.commit()
            self.assertEqual(run.srt.read_bytes(), b"new srt")
            self.assertEqual(run.report.read_bytes(), b"new report")
            self.assertFalse(run.pending.exists())
        self.assertEqual(self.plan.srt.read_bytes(), b"old srt")
        self.assertEqual(self.plan.report.read_bytes(), b"old report")
        self.assertEqual(self.plan.video.read_bytes(), b"old video")
        self.assertEqual(json.loads(self.plan.manifest.read_bytes())["run_id"], "old")

    def test_output_conflicts_and_manual_srt_replacement(self):
        plan = delivery.plan_output(self.video, self.video)
        with self.assertRaisesRegex(ValueError, "输出路径与输入冲突"):
            with delivery.OutputRun(plan, inputs=(self.video,)):
                self.fail("input would be overwritten")
        self.plan.srt.write_bytes(b"manual timing")
        with delivery.OutputRun(self.plan, inputs=(self.video,)) as run:
            run.srt.write_bytes(b"replacement timing")
            run.report.write_bytes(b"replacement report")
            self.plan.srt.write_bytes(b"changed externally during processing")
            with self.assertRaisesRegex(OSError, "处理期间文件已修改"):
                run.commit(artifacts=("srt", "report"))
        self.assertEqual(self.plan.srt.read_bytes(), b"changed externally during processing")

    def test_interrupted_export_recovers_before_next_srt_only_job(self):
        self.plan.prepare()
        self.plan.report.write_bytes(b"old report")
        self.plan.video.write_bytes(b"old video")
        self.plan.srt.write_bytes(b"old srt")
        with delivery.OutputRun(self.plan, (self.video,)) as run:
            for path in (run.report, run.srt, run.video):
                path.write_bytes(b"new")
            replace = os.replace

            def interrupt(source, target):
                if Path(target) == self.plan.manifest:
                    raise PermissionError("interrupted")
                return replace(source, target)

            with patch.object(delivery.os, "replace", side_effect=interrupt), patch.object(run, "_recover"):
                with self.assertRaises(PermissionError):
                    run.commit()
        self.assertTrue(run.pending.is_file())
        with delivery.OutputRun(delivery.OutputPlan(self.plan.video, True), (self.video,)):
            self.assertEqual(self.plan.report.read_bytes(), b"old report")
            self.assertEqual(self.plan.video.read_bytes(), b"old video")
            self.assertEqual(self.plan.srt.read_bytes(), b"old srt")
            self.assertFalse(run.pending.exists())

    def test_legacy_report_and_failure_are_cleaned_only_after_success(self):
        old_report = self.plan.video.with_suffix(".alignment.json")
        payload = dict(summary={}, subtitles=[], metadata={"video_sha256": "a"*64})
        delivery.atomic_json(old_report, payload)
        previous = self.plan.legacy_root / ("e"*32)
        previous.mkdir(parents=True)
        (previous / "error.log").touch()
        (previous / self.plan.video.name).write_bytes(b"unfinished")
        delivery.atomic_json(previous / old_report.name, payload)
        (previous / "keep.txt").touch()
        self.assertEqual(self.plan.current_report(self.video), old_report)
        with delivery.OutputRun(self.plan, (self.video,)) as run:
            self.assertTrue((previous / "error.log").exists())
            delivery.atomic_json(run.report, payload)
            run.srt.write_bytes(b"updated")
            run.commit(artifacts=("srt","report"))
        self.assertEqual(self.plan.current_report(self.video), self.plan.report)
        self.assertFalse(old_report.exists())
        self.assertEqual([p.name for p in previous.iterdir()], ["keep.txt"])

    def test_draft_keeps_previous_complete_export(self):
        self.plan.srt.write_bytes(b"previous full output")
        with delivery.OutputRun(self.plan, inputs=(self.video,)) as run:
            run.srt.write_bytes(b"draft subtitle")
            run.report.write_bytes(b"draft report")
            outputs = run.publish_draft()
        self.assertEqual(self.plan.srt.read_bytes(), b"previous full output")
        self.assertEqual(Path(outputs["srt"]).read_bytes(), b"draft subtitle")
        self.assertEqual(json.loads(Path(outputs["manifest"]).read_bytes())["status"], "draft")
        self.assertEqual(self.plan.current_report(self.video), Path(outputs["report"]))

    def test_one_backup_cleanup_only_owned_work_and_draft(self):
        with delivery.OutputRun(self.plan, inputs=(self.video,)) as failed:
            failed.video.write_bytes(b"incomplete")
        keep = self.plan.root / ("a"*32)
        keep.mkdir()
        (keep / "notes.txt").touch()
        for i in range(3):
            with delivery.OutputRun(self.plan, inputs=(self.video,)) as run:
                for p in (run.video, run.srt, run.report):
                    p.write_bytes(str(i).encode())
                run.commit()
            if i == 1:
                with delivery.OutputRun(self.plan, inputs=(self.video,)) as partial:
                    partial.srt.write_bytes(b"draft")
                    partial.report.write_bytes(b"draft")
                    partial.publish_draft()
                self.assertEqual(self.plan.current_report(self.video).read_bytes(), b"draft")
        self.assertFalse(failed.folder.exists())
        self.assertTrue((keep / "notes.txt").is_file())
        self.assertFalse((self.plan.root / "draft").exists())
        self.assertEqual(self.plan.current_report(self.video).read_bytes(), b"2")
        self.assertEqual((self.plan.root / "backup" / "alignment.json").read_bytes(), b"1")
        self.assertEqual((self.plan.root / "backup" / "out.mp4").read_bytes(), b"1")
        self.assertEqual(list(self.root.glob("*.json")), [])
        self.assertEqual([p for p, _ in delivery.batch_plans(self.root)], [self.video])
        if os.name == "nt":
            self.assertTrue(self.plan.root.parent.stat().st_file_attributes & 2)

    def test_batch_exit_codes_collisions_and_retry(self):
        other = self.root / "in.webm"
        other.touch()
        (self.root / "in.txt").write_text("あ|甲", encoding="utf-8")

        def process(video, _lyrics, output, **_options):
            if video.suffix == ".mp4":
                sync._run([sys.executable, "-c", "raise SystemExit(17)"], "test child")
            return delivery.ItemResult(str(video), "success", outputs={"srt": str(output.with_suffix(".srt"))})

        with patch.object(sync, "process_single", side_effect=process) as call:
            result = sync.process_batch(self.root, self.root, no_burn=True)
        self.assertEqual(result["counts"], {"success": 1, "draft": 0, "failed": 1, "skipped": 0, "cancelled": 0})
        self.assertEqual(result["exit_code"], 1)
        self.assertEqual(result["items"][0]["exit_code"], 17)
        self.assertEqual({invocation.args[2].stem for invocation in call.call_args_list}, {"in.mp4_subtitled", "in.webm_subtitled"})
        retry = self.root / "previous.json"
        delivery.atomic_json(retry, result)
        with patch.object(sync, "process_single", side_effect=process) as call:
            sync.process_batch(self.root, self.root, no_burn=True, retry_results=retry)
        self.assertEqual(call.call_args.args[0], self.video)
        self.assertEqual(call.call_count, 1)

    def test_empty_skipped_cancelled_and_timeline_statuses(self):
        self.assertEqual(sync.process_batch(self.root / ".." / self.root.name, self.root, no_burn=True)["counts"]["skipped"], 1)
        empty = self.root / "empty"
        empty.mkdir()
        self.assertEqual(sync.process_batch(empty, empty, no_burn=True)["exit_code"], 1)
        marker = self.root / "cancel"
        marker.touch()
        item = delivery.run_item(self.video, lambda: self.fail("cancel action ran"), cancel_file=marker)
        self.assertEqual(item.status, "cancelled")
        short = sync.AlignmentItem(0.0001, 0.0004, "甲")
        overlap = sync.AlignmentItem(0.0003, 1, "乙")
        warnings = delivery.timeline_warnings([short, overlap])
        self.assertEqual([row["type"] for row in warnings], ["rounded_minimum_duration", "overlapping_cues"])
        with self.assertRaisesRegex(ValueError, "早于前一条"):
            delivery.timeline_warnings([overlap, short])

    def test_timeline_statuses_touching_after_srt_rounding(self):
        first = sync.AlignmentItem(0, 1.00004, "甲")
        second = sync.AlignmentItem(1, 2, "乙")
        self.assertEqual(delivery.timeline_warnings([first, second]), [])


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg and FFprobe required")
class MediaTimelineTests(unittest.TestCase):
    def test_delayed_first_audio_uses_container_origin_in_both_wav_formats(self):
        from lyric_alignment.workflow import extract_timeline_audio

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "delayed.mkv"
            ffmpeg = sync._get_ffmpeg_path()
            subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i", "color=black:s=160x120:r=10:d=1",
                            "-itsoffset", "0.35", "-f", "lavfi", "-i", "sine=frequency=400:duration=0.6",
                            "-f", "lavfi", "-i", "sine=frequency=1000:duration=1", "-map", "0:v:0", "-map", "1:a:0",
                            "-map", "2:a:0", "-c:v", "libx264", "-c:a", "pcm_s16le", "-output_ts_offset", "2",
                            str(video)], capture_output=True, check=True)
            paths = (root / "acoustic.wav", root / "whisperx.wav")
            extract_timeline_audio(video, paths[0], sync)
            sync.extract_audio(video, paths[1], sample_rate=16000, channels=1)
            for path, expected in zip(paths, ((44100, 2), (16000, 1))):
                with self.subTest(format=expected), wave.open(str(path), "rb") as wav:
                    rate, channels = wav.getframerate(), wav.getnchannels()
                    self.assertEqual((rate, channels), expected)
                    samples = array.array("h", wav.readframes(wav.getnframes()))
                    onset = next(index for index, value in enumerate(samples) if abs(value) > 500)
                    self.assertAlmostEqual(onset / (rate * channels), 0.35, delta=0.015)

    def test_mp4_mkv_and_webm_encoders_keep_a_decodable_audio_and_video_stream(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video, srt = root / "source.mkv", root / "caption.srt"
            ffmpeg = sync._get_ffmpeg_path()
            subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i", "color=black:s=160x120:r=10:d=0.4",
                            "-f", "lavfi", "-i", "sine=frequency=400:duration=0.4", "-c:v", "libx264", "-c:a",
                            "pcm_s16le", str(video)], capture_output=True, check=True)
            srt.write_text("1\n00:00:00,000 --> 00:00:00,400\n字幕\n\n", encoding="utf-8")
            for suffix, expected in ((".mp4", {"h264", "aac"}), (".mkv", {"h264", "aac"}), (".webm", {"vp9", "opus"})):
                with self.subTest(container=suffix):
                    output = root / ("subtitled" + suffix)
                    sync.preflight_burn(video, output, "noto-sc", None)
                    sync.burn_subtitles(video, srt, output)
                    report = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_name", "-of",
                                             "json", str(output)], capture_output=True, check=True)
                    self.assertEqual({line["codec_name"] for line in json.loads(report.stdout)["streams"]}, expected)
                    subprocess.run([ffmpeg, "-v", "error", "-i", str(output), "-f", "null", "-"],
                                   capture_output=True, check=True)
