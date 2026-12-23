"""One isolated mpv instance for a review window. Positions on the wire are seconds."""
from __future__ import annotations

import ctypes
import json
import math
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtNetwork import QLocalSocket
from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QSizePolicy

from managed_runtime import ensure_tool, MPV, FLAGS
from subtitle_style import DEFAULT_FONT, FONT_DIR, font_settings


class PlayerGuard:
    """Kill the owned process on parent exit; cap private commit and watch shared commit."""
    def __init__(self, proc):
        self.job = None
        if sys.platform != "win32":
            return
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.CreateJobObjectW.restype = ctypes.c_void_p
        self.kernel = k
        self.job = ctypes.c_void_p(k.CreateJobObjectW(None, None))
        self.process = ctypes.c_void_p(int(proc._handle))
        # JOBOBJECT_EXTENDED_LIMIT_INFORMATION (Win64).
        info = (ctypes.c_uint64 * 18)()
        info[2] = 0x2000 | 0x100  # KILL_ON_JOB_CLOSE | PROCESS_MEMORY
        info[14] = 2 * 1024**3
        if (not self.job or not k.SetInformationJobObject(self.job, 9, ctypes.byref(info), ctypes.sizeof(info))
                or not k.AssignProcessToJobObject(self.job, self.process)):
            error = ctypes.WinError(ctypes.get_last_error())
            self.close()
            raise error

    def excessive(self):
        if not self.job:
            return False
        counters = (ctypes.c_uint64 * 12)()
        counters[0] = ctypes.sizeof(counters)
        if self.kernel.K32GetProcessMemoryInfo(self.process, ctypes.byref(counters), counters[0]):
            return counters[11] > 2 * 1024**3
        return False

    def close(self):
        if self.job:
            self.kernel.CloseHandle(self.job)
            self.job = None


def _download(state, cancel):
    try:
        state["path"] = ensure_tool(MPV, cancel, lambda text: state.update(message=text))
    except Exception as exc:
        state["error"] = str(exc) or "播放组件准备失败"


class VideoPreview(QWidget):
    position = Signal(int)

    def __init__(self, path: Path, parent=None, *, font=DEFAULT_FONT):
        super().__init__(parent)
        self.path = path.resolve()
        self.player = self.guard = self.socket = None
        self.download = None
        self.loaded = self.playing = self.finished = False
        self.failed = False
        self.memory_blocked = False
        self.manual_retry = False
        self.retry_span = None
        self.has_audio = True
        self.selection = None
        self.serial = 0
        self.caption = ""
        self.font_family, self.default_size = font_settings(font or DEFAULT_FONT)
        self.size_hint = self.default_size
        self.tick = QTimer(self, interval=50)
        self.tick.timeout.connect(self._poll)
        self.pending = self.awaiting = False
        self.last_ms = None
        self.video_widget = QWidget(self)
        self.video_widget.setAttribute(Qt.WA_NativeWindow)
        self.video_widget.setMinimumSize(100, 120)
        self.video_widget.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        self.video_widget.setStyleSheet("background:#0d0e13")
        self.play_button = QPushButton("播放 / 暂停", objectName="quietButton")
        self.play_button.setAutoDefault(False)
        self.play_button.setEnabled(False)
        self.play_button.clicked.connect(self._toggle_playing)
        self.position_label = QLabel()
        self.position_label.setTextFormat(Qt.PlainText)
        self.position_label.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.video_widget, 1)
        actions = QHBoxLayout()
        actions.addWidget(self.play_button)
        actions.addWidget(self.position_label, 1)
        layout.addLayout(actions)
        self.hide()

    def show_still(self, start, caption="", size=None, end=None):
        self.caption, self.size_hint = caption, size or self.default_size
        self._select(start or 0, end, False)

    def listen(self, start, end):
        self._select(start, end, True)

    def _select(self, start, end, play):
        if not math.isfinite(start) or start < 0 or (play and
                (end is None or not math.isfinite(end) or round(end*1000) <= round(start*1000))):
            self.pause()
            self.position_label.setText("请选择有效的开始和结束时间。")
            return
        self.show()
        if self.memory_blocked:
            return
        if self.manual_retry and not play:
            self.retry_span = (round(start*1000), None)
            self.play_button.setText("重新获取")
            self.play_button.setEnabled(True)
            return
        if self.player is not None and self.player.poll() is not None:
            self._stop()
        self.failed = self.manual_retry = False
        self.pause()
        self.last_ms = None
        self.selection = (round(start*1000), round(end*1000) if play else None)
        self.pending = True
        self.position_label.setText("正在准备预览…")
        if self.player is None and self.download is None:
            self.download = {}
            self.cancel = threading.Event()
            threading.Thread(target=_download, args=(self.download, self.cancel), daemon=True).start()
        self.tick.start()

    def _launch(self, path):
        self.pipe = "subtitle-sync-" + uuid.uuid4().hex
        args = [str(path), "--no-config", "--load-scripts=no", "--ytdl=no", "--idle=yes",
                "--keep-open=yes", "--pause", "--hwdec=no", "--hr-seek=yes", "--initial-audio-sync=no",
                "--input-default-bindings=no", "--input-vo-keyboard=no", "--osc=no",
                "--sub-auto=no", "--sid=no", "--audio-file-auto=no",
                "--osd-fonts-dir=" + str(FONT_DIR), "--osd-font=" + self.font_family,
                "--osd-level=1", "--osd-align-x=center", "--osd-on-seek=no", "--osd-align-y=bottom", "--osd-margin-y=12",
                "--demuxer-max-bytes=32MiB", "--demuxer-max-back-bytes=8MiB",
                "--input-ipc-server=" + self.pipe, "--wid=" + str(int(self.video_widget.winId()))]
        self.player = subprocess.Popen(args, creationflags=FLAGS, stdin=subprocess.DEVNULL,
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.guard = PlayerGuard(self.player)
        self.socket = QLocalSocket(self)
        self.connected = False
        self.deadline = time.monotonic() + 12

    def _send(self, *command, request=0):
        payload = json.dumps(dict(command=command, request_id=request), ensure_ascii=False)
        self.socket.write((payload + "\n").encode("utf8"))

    def _apply(self):
        start, end = self.selection
        self.pending = False
        self.playing = end is not None
        self.last_ms = None
        self.deadline = time.monotonic() + 6
        self._send("set_property", "pause", True)
        # mpv normally snaps the audio start to the first video frame. Trim
        # decoded audio on the source clock instead, before it reaches the device.
        self._send("set_property", "end", "none" if end is None else f"{end/1000:.3f}",
                   request=self.serial*10+4)
        trim = f"lavfi=[atrim=start={start/1000:.3f}:end={end/1000:.3f}]" if end is not None else ""
        if self.has_audio:
            self._send("set_property", "af", trim, request=self.serial*10+5)
        self._send("set_property", "osd-font-size", round(self.size_hint*720/288))
        self.awaiting = True
        self._send("seek", start/1000, "absolute+exact", request=self.serial*10+1)
        self.play_button.setEnabled(False)

    def _message(self, data):
        if data.get("event") == "playback-restart" and self.selection and not self.pending:
            self.awaiting = False
            self._send("show-text", self.caption, 86400000)
            self._send("get_property", "time-pos", request=self.serial*10+2)
            return
        if data.get("event") == "file-loaded":
            # One file per process. Let mpv select the default audio stream.
            self._send("get_property", "track-list", request=9)
            return
        if data.get("request_id") == 9:
            tracks = data.get("data")
            self.has_audio = not isinstance(tracks, list) or any(
                t.get("type") == "audio" and t.get("selected") for t in tracks)
            self.loaded = True
            return
        if data.get("event") == "end-file" and data.get("reason") == "error":
            self._fail("无法解码原片")
            return
        rid = data.get("request_id") or 0
        if not rid or rid//10 != self.serial or not self.selection or self.pending:
            return
        if rid%10 in (1, 4, 5) and data.get("error") != "success":
            self._fail("无法设置试听区间", request_only=True)
        elif rid%10 == 1 and self.playing:
            # Synchronous IPC replies arrive in order. Never unpause an old seek.
            self._send("set_property", "pause", False)
            self.play_button.setEnabled(True)
        elif rid%10 == 2 and not self.awaiting and isinstance(data.get("data"), (float, int)):
            ms = round(data["data"] * 1000)
            if self.last_ms != ms:
                self.last_ms = ms
                self.deadline = time.monotonic() + 6
                self.position.emit(ms)
                prefix = "" if self.has_audio else "无可用音轨 · "
                self.position_label.setText(f"{prefix}{ms//60000:02d}:{ms%60000/1000:06.3f}")
        elif rid%10 == 3 and not self.awaiting and data.get("data") and self.playing:
            self.playing = False
            self.finished = True
            self._send("set_property", "pause", True)

    def _poll(self):
        try:
            self._update_player()
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
            self._fail(str(exc))

    def _update_player(self):
        if self.download is not None:
            if "error" in self.download:
                self._fail(self.download["error"], component=True)
                return
            if "path" not in self.download:
                self.position_label.setText(self.download.get("message", "正在准备播放器…"))
                return
            try:
                self._launch(self.download["path"])
            except OSError as exc:
                self._fail(f"播放器启动失败：{exc}", component=True)
                return
            self.download = None
        if self.player.poll() is not None:
            self._fail(f"播放器退出（{self.player.returncode}）")
            return
        if self.guard.excessive():
            self.memory_blocked = True
            self._fail("播放器内存占用异常，已停止预览")
            return
        if (not self.loaded or self.playing or (self.selection and self.last_ms is None and not self.pending)) and time.monotonic() > self.deadline:
            self._fail("播放器未响应，已停止预览")
            return
        if self.socket.state() == QLocalSocket.UnconnectedState:
            if self.connected:
                self._fail("播放器连接中断")
                return
            self.socket.connectToServer(self.pipe)
            return
        if self.socket.state() != QLocalSocket.ConnectedState:
            return
        if not self.connected:
            self.connected = True
            self._send("loadfile", str(self.path))
        while self.socket and self.socket.canReadLine():
            self._message(json.loads(bytes(self.socket.readLine())))
        if self.loaded and self.selection:
            if self.pending:
                self._apply()
            if not self.awaiting and (self.playing or self.last_ms is None):
                self._send("get_property", "time-pos", request=self.serial*10+2)
                self._send("get_property", "eof-reached", request=self.serial*10+3)

    def _toggle_playing(self):
        if self.retry_span is not None:
            start, end = self.retry_span
            self.manual_retry = False
            self._select(start/1000, None if end is None else end/1000, end is not None)
            return
        if not self.selection or not self.loaded:
            return
        if self.finished:
            self._select(self.selection[0]/1000, self.selection[1]/1000, True)
        else:
            self.playing = not self.playing
            self.deadline = time.monotonic() + 6
            self._send("set_property", "pause", not self.playing)

    def pause(self):
        self.serial += 1
        self.retry_span = None
        self.play_button.setText("播放 / 暂停")
        self.selection = None
        self.pending = self.awaiting = self.playing = self.finished = False
        self.play_button.setEnabled(False)
        if self.loaded:
            self._send("set_property", "pause", True)

    def _fail(self, message, *, request_only=False, component=False):
        span = self.selection
        # Invalidate all outstanding replies before another selection can play.
        if request_only:
            self.pause()
        else:
            self._stop()
        self.failed = True
        self.manual_retry = component
        if self.memory_blocked:
            self.position_label.setText(message + "。请重新打开校对。")
            return
        self.retry_span = span
        self.play_button.setText("重新获取" if component else "重试")
        self.play_button.setEnabled(span is not None)
        self.position_label.setText(message)

    def _stop(self):
        self.tick.stop()
        self.pause()
        if self.download is not None:
            self.cancel.set()
            self.download = None
        if self.socket:
            self.socket.abort()
            self.socket.deleteLater()
            self.socket = None
        if self.guard:
            self.guard.close()
            self.guard = None
        if self.player and self.player.poll() is None:
            try:
                self.player.kill()
            except OSError:
                pass
        self.player = None
        self.loaded = False

    def hideEvent(self, event):
        self._stop()
        self.failed = self.memory_blocked = self.manual_retry = False
        super().hideEvent(event)
