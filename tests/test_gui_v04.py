import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from time import monotonic, sleep
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QSettings, QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

import subtitle_sync_gui as gui
from review_audio import ReviewAudio, _ffmpeg_path
from review_project import import_srt, open_project, save_project
from subtitle_delivery import plan_output
from subtitle_review_gui import ReviewDialog, VideoPreview, time_choices, _parse_time


class GuiV04Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.video = self.root / "试听.webm"
        self.video.touch()
        self.lyrics = self.root / "歌词.txt"
        self.lyrics.write_text("はじめ|开头\n歌う|歌唱\nまたね|再见\n", encoding="utf-8")
        self.plan = plan_output(self.video)
        self.config = {
            "video": str(self.video), "lyrics": str(self.lyrics), "output": str(self.plan.video),
            "report": str(self.plan.report),
        }
        settings = QSettings(str(self.root / "settings.ini"), QSettings.Format.IniFormat)
        patcher = patch.object(gui, "QSettings", return_value=settings)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_webm_selection_and_desktop_tools(self):
        app = gui.App()
        self.addCleanup(app.close)
        app._on_video_selected(self.video)
        self.assertEqual(Path(app.output_edit.text()), self.plan.video)
        self.assertEqual(gui._default_output(self.video).suffix, ".mp4")
        self.assertEqual(app.review_btn.text(), "歌词校对")
        self.assertFalse(hasattr(app, "preflight_btn"))
        self.assertTrue(app.review_btn.isEnabled())
        self.assertTrue(app.doctor_action.isEnabled())
        self.assertTrue(app.cache_action.isEnabled())
        app.task_combo.setCurrentIndex(app.task_combo.findData("speech"))
        self.assertTrue(app.review_btn.isHidden())

    def test_processing_allows_appearance_and_fresh_is_one_shot(self):
        app = gui.App()
        self.addCleanup(app.close)
        app.video_edit.setText(str(self.video))
        app.lyrics_edit.setText(str(self.lyrics))
        app._apply_running_state(True)
        try:
            self.assertTrue(app.tools_btn.isEnabled())
            app.theme_actions["light"].trigger()
            self.assertEqual(app._theme_mode, "light")
            self.assertFalse(app.doctor_action.isEnabled())
            self.assertFalse(app.retry_action.isEnabled())
            self.assertFalse(app.fresh_cb.isEnabled())
        finally:
            app._apply_running_state(False)
        app.refresh_cb.click()
        app.fresh_cb.click()
        self.assertFalse(app.refresh_cb.isChecked())
        with patch.object(app, "_start_processing") as start, patch.object(
                gui.QMessageBox, "question", return_value=gui.QMessageBox.StandardButton.Yes):
            app.start_btn.click()
            config, = start.call_args.args
            self.assertTrue(config["refresh"])
            self.assertTrue(config["project_options"]["fresh"])
            self.assertFalse(app.fresh_cb.isChecked())
            self.assertNotIn("fresh", app._collect_config()["project_options"])

    def test_changed_lyrics_can_release_one_conflict_from_review(self):
        app = gui.App()
        self.addCleanup(app.close)
        app.video_edit.setText(str(self.video))
        app.lyrics_edit.setText(str(self.lyrics))
        app.output_edit.setText(str(self.plan.video))
        project = open_project(self.lyrics, self.plan.video)
        for i in (0, 1):
            project["rows"][i].update(start=i+.2, lock_start=True)
        path = save_project(project, self.plan.video)
        original = path.read_bytes()
        self.lyrics.write_text("新しい|新\n歌う|歌唱\nまたね|再见\n", encoding="utf8")
        with patch.object(gui.QMessageBox, "question", return_value=gui.QMessageBox.StandardButton.No):
            app.review_btn.click()
        self.assertEqual(path.read_bytes(), original)
        with patch.object(gui.QMessageBox, "question", return_value=gui.QMessageBox.StandardButton.Yes):
            app.review_btn.click()
        self.assertIsNotNone(app._review_window)
        self.addCleanup(app._review_window.close)
        restored = open_project(self.lyrics, self.plan.video)["rows"]
        self.assertFalse(restored[0]["lock_start"])
        self.assertEqual(restored[1]["start"], 1.2)
        self.assertEqual(json.loads(path.with_suffix(".previous.json").read_bytes()), json.loads(original))

    def test_original_order_filter_save_reset_and_undo(self):
        project = open_project(self.lyrics, self.plan.video)
        project["rows"][0].update(start=1.234428, end=2.2, acoustic=[1.234428, 2.2])
        project["rows"][1].update(risk=3, reasons=["未定位，缺少时间"])
        handlers = dict(save=lambda updated, cfg: save_project(updated, cfg["output"]),
                        readings=lambda window: None,
                        export=lambda window: None, **{"import": import_srt})
        dialog = ReviewDialog(project, self.config, handlers)
        self.addCleanup(dialog.close)
        self.assertEqual(dialog.table.item(0).data(Qt.UserRole), 1)
        self.assertEqual(dialog.table.item(0).data(Qt.UserRole+1)[:3], ("はじめ", "开头", 0))
        dialog.only_alerts.click()
        self.assertEqual(dialog.table.count(), 1)
        self.assertEqual(dialog.table.item(0).data(Qt.UserRole), 2)
        self.assertIn("未定位", dialog.reason_label.text())
        dialog.only_alerts.click()
        dialog.table.setCurrentRow(0)
        dialog.start_edit.setText("00:01.500")
        with patch.object(dialog.preview, "listen") as listen:
            dialog.listen_buttons["当前字幕"].click()
            listen.assert_called_once_with(1.5, 2.2)
        self.assertTrue(dialog._save_selected_row())
        saved = open_project(self.lyrics, self.plan.video)
        self.assertEqual(saved["rows"][0]["start"], 1.5)
        self.assertTrue(saved["rows"][0]["lock_start"])
        self.assertFalse(saved["rows"][0]["lock_end"])
        dialog._reset_selected_row()
        self.assertFalse(open_project(self.lyrics, self.plan.video)["rows"][0]["lock_start"])
        dialog._undo()
        self.assertTrue(open_project(self.lyrics, self.plan.video)["rows"][0]["lock_start"])
        dialog._redo()
        self.assertFalse(open_project(self.lyrics, self.plan.video)["rows"][0]["lock_start"])

    def test_candidates_are_merged_and_adopted_with_one_click(self):
        project = open_project(self.lyrics, self.plan.video)
        row = project["rows"][0]
        row.update(start=.5, end=1.5, acoustic=[.5,1.5], mms=[.5,1.5], tifa=[.42,1.38],
                   alternatives=[dict(label="段落候选", start=.3,end=1.4), dict(label="备选", start=.3,end=1.4)])
        self.assertEqual(len(time_choices(row)), 3)
        dialog = ReviewDialog(project, self.config, {"save": lambda p, c: save_project(p,c["output"])})
        self.addCleanup(dialog.close)
        for label, pair in (("TIFA", (.42,1.38)), ("段落候选", (.3,1.4)), ("MMS", (.5,1.5))):
            with patch.object(dialog.preview, "listen") as listen:
                dialog.listen_buttons[label].click()
                listen.assert_called_once_with(*pair)
            self.assertEqual(dialog.wave.candidate, tuple(round(v*1000) for v in pair))
            self.assertEqual(dialog.interval_pages.currentIndex(), 1)
            dialog.adopt_btn.click()
            self.assertIsNone(dialog.wave.candidate)
            r = open_project(self.lyrics,self.plan.video)["rows"][0]
            self.assertEqual((r["start"], r["end"]), pair)
        self.assertFalse(hasattr(dialog, "recompute_btn"))
        self.assertFalse(hasattr(dialog, "start_lock"))
        self.assertFalse(dialog.read_toggle.isChecked())

    def test_timeline_drag_sync_and_exact_listen(self):
        project = open_project(self.lyrics, self.plan.video)
        project["rows"][0].update(start=1, end=3, acoustic=[1, 3])
        project["duration"] = 5.0
        dialog = ReviewDialog(project, self.config, {"save": lambda p, c: None})
        self.addCleanup(dialog.close)
        wave = dialog.wave
        wave.resize(900, 110)

        def drag(begin, end):
            start = QPoint(wave.x(begin), 52)
            finish = QPoint(wave.x(end), 52)
            QTest.mousePress(wave, Qt.LeftButton, pos=start)
            QTest.mouseMove(wave, finish)
            QTest.mouseRelease(wave, Qt.LeftButton, pos=finish)

        drag(1000, 1250)
        self.assertEqual(dialog.start_edit.text(), "00:01.250")
        drag(3000, 2750)
        self.assertEqual(dialog.end_edit.text(), "00:02.750")
        drag(2000, 2250)
        self.assertEqual(wave.interval, (1500, 3000))
        dialog.start_edit.setText("00:01.501")
        self.assertEqual(wave.interval, (1501, 3000))
        with patch.object(dialog.preview, "listen") as listen:
            dialog.listen_buttons["当前字幕"].click()
            listen.assert_called_once_with(1.501, 3.0)
        dialog.save_btn.click()
        self.assertEqual(dialog.rows[1]["start"], 1.501)
        dialog._undo()
        self.assertEqual(wave.interval, (1000, 3000))

    def test_readings_are_started_as_a_backend_operation(self):
        app = gui.App()
        self.addCleanup(app.close)
        app.video_edit.setText(str(self.video))
        app.lyrics_edit.setText(str(self.lyrics))
        with patch.object(ReviewDialog, "show"):
            app.review_btn.click()
        review = app._review_window
        self.assertTrue(review.timing.isHidden())
        self.assertTrue(review.export_btn.isHidden())
        self.assertIn("1 / 1", review.table.item(0).toolTip())
        with patch.object(app, "_start_auxiliary") as start:
            review.read_btn.click()
        config = start.call_args.args[0]
        self.assertEqual(config["operation"], "readings")
        self.assertEqual(config["lyrics"], str(self.lyrics))

    def test_program_arguments_keep_task_results_and_cancellation_paths(self):
        command = gui._build_processing_command("python.exe", {
            "mode": "batch", "task": "speech", "video_dir": "videos", "model": "medium",
            "no_burn": True, "job_results": "results.json", "cancel_file": "task.cancel",
            "retry_results": "retry.json", "project_options_path": "options.json",
        })
        for flag, value in (("--job-results", "results.json"), ("--cancel-file", "task.cancel"),
                            ("--retry-results", "retry.json"), ("--project-options", "options.json")):
            self.assertEqual(command[command.index(flag) + 1], value)

    def test_result_status_distinguishes_partial_draft_and_missing_artifacts(self):
        self.plan.prepare()
        self.plan.srt.write_text("test", encoding="utf-8")
        self.plan.report.write_text("{}", encoding="utf-8")
        outputs = {"srt": str(self.plan.srt), "report": str(self.plan.report)}
        rows = [{"status": "success", "outputs": outputs}, {"status": "failed"}]
        validated = gui._validated_item(rows[0], no_burn=True)
        self.assertEqual(validated["status"], "success")
        self.assertEqual(gui._validated_item(rows[0], no_burn=False)["status"], "failed")
        self.assertEqual(gui._summarize_result(rows, 1, cancelled=False, strict=True, batch=True),
                         ("partial", "成功 1 · 失败 1", "warning"))
        self.assertEqual(gui._summarize_result([{"status": "draft"}], 2, cancelled=False,
                                              strict=True, batch=False)[0], "draft")
        self.assertEqual(gui._summarize_result([], 1, cancelled=False, strict=True, batch=True)[0], "failed")

    def test_draft_report_from_preserved_formal_output_can_be_reopened(self):
        self.plan.prepare()
        self.plan.report.write_text("{}", encoding="utf-8")
        folder = self.plan.legacy_root / ("a"*32)
        folder.mkdir(parents=True)
        report = folder / self.plan.video.with_suffix(".alignment.json").name
        report.write_text("{}", encoding="utf-8")
        draft = folder / self.plan.video.with_suffix(".delivery.json").name
        draft.write_text(json.dumps({"input": str(self.video), "status": "draft"}), encoding="utf-8")
        stamp = self.plan.report.stat().st_mtime_ns + 1_000_000_000
        os.utime(draft, ns=(stamp, stamp))
        self.assertEqual(gui._review_report_path(self.config), report)
        app = gui.App()
        self.addCleanup(app.close)
        app.video_edit.setText(str(self.video))
        with patch.object(gui, "DetailsDialog") as dialog:
            app.report_action.trigger()
            self.assertEqual(dialog.call_args.args[1], str(report))
            self.assertIn("草稿", dialog.call_args.args[0])

    def test_log_rotation_groups_finished_runs(self):
        for i in range(12):
            ident = f"20261216-091530-{i:06d}"
            data = dict(run_id=ident, status="completed", finished_at="done")
            (self.root/f"run-{ident}.json").write_text(json.dumps(data))
            (self.root/f"run-{ident}.log").touch()
            (self.root/f"run-{ident}.result.json").touch()
        keep = ["latest.log", "run-20251215-101010-111111.json", "notes.log"]
        for name in keep:
            (self.root/name).write_text("{}")
        gui._trim_task_logs(self.root)
        self.assertEqual(len(list(self.root.glob("run-*.log"))), 10)
        self.assertEqual(len(list(self.root.glob("run-*.result.json"))), 10)
        self.assertTrue(all((self.root/name).exists() for name in keep))

    def test_cancel_writes_backend_signal_and_leaves_window_open(self):
        app = gui.App()
        self.addCleanup(app.close)
        app._begin_task("工作中")
        app._cancel_path = self.root / "task.cancel"
        app.cancel_btn.click()
        self.assertTrue(app._cancel_path.exists())
        self.assertTrue(app.running)
        self.assertFalse(app.cancel_btn.isEnabled())
        self.assertEqual(app.status_label.text(), "正在取消")
        app._apply_running_state(False)

    def test_external_backend_needs_explicit_folder_and_manifest(self):
        override = str(self.root)
        with patch.object(gui, "FROZEN", True), patch.dict(os.environ, {"SUBTITLE_SYNC_BACKEND": ""}):
            self.assertEqual(gui._backend_script(), (gui.SYNC_SCRIPT, "内置后端"))
        with patch.object(gui, "FROZEN", True), patch.dict(os.environ, {"SUBTITLE_SYNC_BACKEND": override}):
            with self.assertRaisesRegex(ValueError, "外部后端"):
                gui._backend_script()
            with patch("backend_manifest.verify_bundle") as verify:
                self.assertEqual(gui._backend_script(), (self.root / "subtitle_sync.py", "外部后端"))
                verify.assert_called_once_with(self.root)

    def test_time_fields_accept_subtitle_timestamps(self):
        self.assertEqual(_parse_time("1:02:03,400"), 3723.4)
        self.assertEqual(_parse_time("00:35.050"), 35.05)
        self.assertIsNone(_parse_time(""))
        for bad in ("00:90", "nan", "-1"):
            with self.subTest(time=bad), self.assertRaises(ValueError):
                _parse_time(bad)

    def _preview_fixture(self):
        rate = 48_000
        signal = [index % 4093 - 2046 for index in range(rate)]
        audio = self.root / "原音轨.wav"
        with wave.open(str(audio), "wb") as output:
            output.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            output.writeframes(struct.pack(f"<{len(signal)}h", *signal))
        video = self.root / "原片.mkv"
        subprocess.run([
            _ffmpeg_path(), "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi",
            "-i", "color=black:s=64x48:r=25:d=2", "-itsoffset", "0.25", "-i", str(audio),
            "-map", "0:v:0", "-map", "1:a:0", "-c:v", "mpeg4", "-c:a", "copy", str(video),
        ], check=True, stderr=subprocess.PIPE)
        return video, signal, rate

    def _wait_until(self, condition, preview=None):
        deadline = monotonic() + 5
        while monotonic() < deadline:
            if condition():
                return
            self.application.processEvents()
            sleep(.02)
        details = None
        if preview is not None:
            details = (preview.position_label.text(), preview._work, preview.player.mediaStatus(),
                       preview.clip_player.mediaStatus(), preview.clip_player.errorString())
        self.assertTrue(condition(), details)

    def test_preview_extracts_half_open_original_sample_range(self):
        video, signal, rate = self._preview_fixture()
        audio = ReviewAudio(video)
        self.addCleanup(audio.close)
        clip = audio.prepare(.24995, .30001).result(timeout=10)
        with wave.open(str(clip.path), "rb") as source:
            self.assertEqual(source.getframerate(), rate)
            self.assertEqual(source.getnframes(), 2403)
            samples = struct.unpack("<2403h", source.readframes(2403))
        self.assertEqual(samples, (0, 0, *signal[:2401]))
        self.assertEqual(clip.start, 11998 / rate)

    def test_preview_rapid_switch_and_replay_use_only_latest_clip(self):
        video, signal, _ = self._preview_fixture()
        preview = VideoPreview(video)
        self.addCleanup(preview.close)
        preview._load_player()
        preview.audio.setMuted(True)
        self.assertIsNone(preview.player.audioOutput())
        preview.listen(.30, .90)
        preview.listen(.50001, .85001)
        self._wait_until(lambda: preview.clip_player.isPlaying(), preview)
        self.assertTrue(preview.player.isPlaying())
        self.assertGreaterEqual(preview.player.position(), 500)
        clip_path = Path(preview.clip_player.source().toLocalFile())
        with wave.open(str(clip_path), "rb") as source:
            self.assertEqual(source.getnframes(), 16800)
            samples = struct.unpack("<16800h", source.readframes(16800))
        self.assertEqual(samples, tuple(signal[12001:28801]))
        self.assertEqual(preview._video_position(0), 500)
        status = preview.clip_player.MediaStatus.EndOfMedia
        self._wait_until(lambda: preview.clip_player.mediaStatus() == status, preview)
        self.assertFalse(preview.player.isPlaying())
        preview.play_button.click()
        self._wait_until(lambda: preview.clip_player.isPlaying(), preview)
        self.assertEqual(Path(preview.clip_player.source().toLocalFile()), clip_path)
        self._wait_until(lambda: preview.clip_player.mediaStatus() == status, preview)
        preview.close()
        self._wait_until(lambda: not clip_path.parent.exists())

    def test_preview_waits_for_requested_frame_and_never_seeks_while_playing(self):
        video, _, _ = self._preview_fixture()
        frames = []

        class DelayedPreview(VideoPreview):
            def _frame_ready(self, frame):
                if frame.isValid():
                    frames.append(frame)

        preview = DelayedPreview(video)
        self.addCleanup(preview.close)
        preview._load_player()
        preview.audio.setMuted(True)
        preview._video_timeout.setInterval(10_000)
        preview.listen(.30, .90)
        self._wait_until(lambda: any(f.startTime() <= 300000 <= f.endTime() for f in frames), preview)
        old = next(f for f in frames if f.startTime() <= 300000 <= f.endTime())
        preview.listen(.80, 1.40)
        self._wait_until(lambda: any(f.startTime() <= 800000 <= f.endTime() for f in frames)
                         and preview.clip_player.mediaStatus() == preview.clip_player.MediaStatus.LoadedMedia,
                         preview)
        VideoPreview._frame_ready(preview, old)
        self.assertFalse(preview.clip_player.isPlaying())
        self.assertFalse(preview.player.isPlaying())
        current = next(f for f in frames if f.startTime() <= 800000 <= f.endTime())
        with patch.object(preview.player, "setPosition", wraps=preview.player.setPosition) as seek:
            VideoPreview._frame_ready(preview, current)
            self._wait_until(lambda: preview.clip_player.isPlaying(), preview)
            self.assertTrue(preview.player.isPlaying())
            self.assertFalse(preview._video_timeout.isActive())
            preview._position_changed(500)
            preview.play_button.click()
            self.assertFalse(preview.player.isPlaying())
            preview.play_button.click()
            self.assertTrue(preview.player.isPlaying())
            seek.assert_not_called()

    def test_preview_video_timeout_keeps_exact_audio_and_cancels_cleanly(self):
        video, _, _ = self._preview_fixture()
        class MissingFramePreview(VideoPreview):
            def _frame_ready(self, frame):
                pass

        preview = MissingFramePreview(video)
        self.addCleanup(preview.close)
        preview._load_player()
        preview.audio.setMuted(True)
        preview._video_timeout.setInterval(80)
        preview.listen(.3, .9)
        self._wait_until(lambda: preview.clip_player.isPlaying(), preview)
        self.assertIn("仅音频", preview.position_label.text())
        self.assertFalse(preview.player.isPlaying())
        with wave.open(str(preview._clip.path), "rb") as source:
            self.assertEqual(source.getnframes(), 28800)
        preview.listen(.5, 1.2)
        preview.pause()
        self._wait_until(lambda: preview._work is None, preview)
        self.assertFalse(preview._video_timeout.isActive())
        self.assertFalse(preview.clip_player.isPlaying())


if __name__ == "__main__":
    unittest.main()
