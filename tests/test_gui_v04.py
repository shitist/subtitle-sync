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
from review_audio import _ffmpeg_path
import managed_runtime as runtime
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

    def test_review_count_tracks_saved_changes_only_for_current_result(self):
        app = gui.App()
        self.addCleanup(app.close)
        app.video_edit.setText(str(self.video))
        app.lyrics_edit.setText(str(self.lyrics))
        app.output_edit.setText(str(self.plan.video))
        self.plan.prepare()
        self.plan.srt.touch()
        rows = open_project(self.lyrics, self.plan.video)["rows"]
        lines = [dict(line_id=i, start=i, end=i+.2, flags=["missing_edge_phoneme"]) for i in range(3)]
        self.plan.report.write_text(json.dumps(dict(subtitles=rows, acoustic_alignment=dict(lines=lines))),
                                    encoding="utf-8")
        app._show_output(dict(status="success", outputs=dict(srt=self.plan.srt, report=self.plan.report)),
                         dict(self.config, status="completed"))
        def check(count):
            self.assertIn(f"{count} 句待检查", app.status_label.text())
        check(3)
        app.review_btn.click()
        dialog = app._review_window
        self.addCleanup(dialog.close)
        dialog.table.setCurrentRow(0)
        dialog.save_btn.click()
        check(2)
        dialog.undo_btn.click()
        check(3)
        dialog.redo_btn.click()
        check(2)
        dialog.only_alerts.setChecked(True)
        dialog.table.setCurrentRow(0)
        dialog.end_edit.setText("00:01.400")
        dialog.save_btn.click()
        check(1)
        dialog.table.setCurrentRow(0)
        dialog._adopt(dict(start=2., end=2.4, label="TIFA"))
        check(0)
        app.output_edit.setText(str(self.root / "other.mp4"))
        dialog.undo_btn.click()
        self.assertNotIn("待检查", app.status_label.text())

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

    def test_preview_ignores_obsolete_seek_and_never_plays_if_trim_failed(self):
        preview = VideoPreview(self.video)
        self.addCleanup(preview.close)
        preview.serial = 4
        preview.selection = (1500, 2200)
        with patch.object(preview, "_send") as send:
            preview._apply()
            commands = [c.args for c in send.call_args_list]
            self.assertIn(("set_property", "end", "2.200"), commands)
            self.assertIn(("seek", 1.5, "absolute+exact"), commands)
            self.assertTrue(any("atrim=start=1.500:end=2.200" in str(c) for c in commands))
            preview._message({"request_id": 31, "error": "success"})
            preview._message({"request_id": 45, "error": "error setting option"})
            preview._message({"request_id": 41, "error": "success"})
            self.assertTrue(preview.failed)
            self.assertNotIn(("set_property", "pause", False), [c.args for c in send.call_args_list])
            with patch.object(preview, "_select") as select:
                preview.play_button.click()
                select.assert_called_once_with(1.5, 2.2, True)

    def test_preview_timeout_releases_player_and_allows_next_line(self):
        from unittest.mock import Mock
        preview = VideoPreview(self.video)
        self.addCleanup(preview.close)
        preview.move(-3000, 0)
        preview.player = Mock()
        preview.player.poll.return_value = None
        preview.guard = Mock()
        preview.guard.excessive.return_value = False
        preview.selection = (400, 800)
        preview.deadline = 0
        preview._poll()
        self.assertTrue(preview.failed)
        self.assertIsNone(preview.player)
        with patch("review_video.threading.Thread") as worker:
            preview.show_still(1.2)
            worker.return_value.start.assert_called_once()
            self.assertEqual(preview.selection, (1200, None))
            self.assertFalse(preview.failed)

    def test_preview_memory_guard_stops_child(self):
        from unittest.mock import Mock
        preview = VideoPreview(self.video)
        self.addCleanup(preview.close)
        proc = preview.player = Mock()
        proc.poll.return_value = None
        guard = preview.guard = Mock()
        guard.excessive.return_value = True
        preview._poll()
        guard.close.assert_called_once()
        proc.kill.assert_called_once()
        self.assertTrue(preview.failed)
        self.assertIsNone(preview.player)
        preview.move(-3000, 0)
        with patch("review_video.threading.Thread") as worker:
            preview.show_still(.5)
            preview.listen(.5, .8)
            worker.assert_not_called()
            self.assertFalse(preview.play_button.isEnabled())

    @unittest.skipUnless(os.getenv("SUBTITLE_TEST_MPV"), "requires a verified local mpv and Windows desktop")
    def test_preview_audio_boundaries_and_process_exit(self):
        import review_video
        video, signal, rate = self._preview_fixture()
        output = self.root / "captured.wav"
        popen = subprocess.Popen
        def start(args, **kwargs):
            return popen([*args, "--ao=pcm", "--audio-format=s16", "--ao-pcm-file="+str(output)], **kwargs)
        preview = VideoPreview(video)
        self.addCleanup(preview.close)
        def wait(condition):
            deadline = monotonic()+10
            while not condition() and monotonic()<deadline:
                self.application.processEvents()
                sleep(.01)
            self.assertTrue(condition(), preview.position_label.text())
        with patch.object(review_video, "ensure_tool", return_value=os.environ["SUBTITLE_TEST_MPV"]), \
                patch.object(review_video.subprocess, "Popen", side_effect=start):
            preview.move(-3000,0)
            preview.show_still(.325, "歌词")
            wait(lambda: preview.last_ms is not None)
            proc = preview.player
            preview.listen(.20,.40)
            preview.listen(.325,.893)
            wait(lambda: preview.finished)
            self.assertIs(proc, preview.player)
            preview._send("quit")
            wait(lambda: proc.poll() is not None)
            preview.close()
        with wave.open(str(output),"rb") as source:
            n=source.getnframes()
            self.assertLessEqual(abs(n-round(.568*rate)), 1)
            self.assertEqual(struct.unpack("<8h",source.readframes(8)), tuple(signal[3600:3608]))

    def test_install_decline_and_resume(self):
        import threading
        from concurrent.futures import CancelledError
        from unittest.mock import Mock
        dummy = Mock()
        dummy._cancel_requested = threading.Event()
        config = dict(operation="process")
        probe = dict(path="private", version=[3,12,0], modules={"g2pflow":True})
        def answer(request):
            request["approved"] = approve
            request["ready"].set()
        dummy._signals = gui.AppSignals()
        dummy._signals.installRequested.connect(answer)
        with patch.object(gui, "_find_python", side_effect=RuntimeError), \
                patch.object(runtime, "install", return_value="private") as install, \
                patch.object(gui, "_probe_python", return_value=probe), patch.object(gui.sys, "platform", "win32"):
            approve=False
            with self.assertRaises(CancelledError):
                gui.App._ensure_python(dummy,config,{"g2pflow"})
            install.assert_not_called()
            approve=True
            self.assertEqual(gui.App._ensure_python(dummy,config,{"g2pflow"})[0],probe)
            self.assertEqual(install.call_args.args[0],"align")

    def test_component_bad_digest_is_not_published(self):
        import io, threading
        with patch.object(runtime, "ROOT", self.root), \
                patch.object(runtime.urllib.request, "urlopen", return_value=io.BytesIO(b"broken")):
            with self.assertRaisesRegex(RuntimeError,"校验失败"):
                runtime.ensure_tool(runtime.MPV,threading.Event(),lambda s:None)
            self.assertFalse(runtime.tool_path(runtime.MPV).exists())


if __name__ == "__main__":
    unittest.main()
