"""单文件 MV 歌词校对与原片试听。"""

from __future__ import annotations

import math
from copy import deepcopy
from pathlib import Path

from PySide6.QtCore import QTimer, QUrl, Qt, QSignalBlocker, Signal
from PySide6.QtGui import QShortcut, QKeySequence
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QListWidget, QListWidgetItem, QSizePolicy, QFrame, QDialog, QDialogButtonBox, QFileDialog,
    QGridLayout, QHBoxLayout, QLabel, QLineEdit, QMenu, QMessageBox, QPlainTextEdit,
    QPushButton, QScrollArea, QStackedWidget, QToolButton, QSplitter, QVBoxLayout, QWidget,
)
from studio_ui import LyricDelegate, MenuButton, VideoCanvas, decorate
from studio_waveform import Waveform, timestamp
from review_audio import ReviewAudio
from subtitle_delivery import OutputPlan
from review_project import edit_timing, fit_neighbors, interval_ms, pronunciation_lines, update_alerts


RISK_LABELS = {2: "疑似错位", 3: "未定位"}


def _display_time(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    minutes, remainder = divmod(round(float(seconds) * 1000), 60_000)
    return f"{minutes:02d}:{remainder / 1000:06.3f}"


def _parse_time(value: str) -> float | None:
    value = value.strip()
    if not value:
        return None
    try:
        components = value.replace(",", ".").split(":")
        if len(components) > 3:
            raise ValueError
        units = [int(component) for component in components[:-1]]
        last = float(components[-1])
        if any(unit < 0 for unit in units) or not math.isfinite(last) or last < 0:
            raise ValueError
        if units and (last >= 60 or any(unit >= 60 for unit in units[1:])):
            raise ValueError
        return sum(unit * 60 ** exponent for exponent, unit in enumerate(reversed([*units, last])))
    except ValueError:
        raise ValueError("时间请填写秒数或分:秒.毫秒，例如 28.262 或 00:28.262。") from None


def _text_label(initial: str = "") -> QLabel:
    label = QLabel(initial)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    label.setWordWrap(True)
    return label


class DetailsDialog(QDialog):
    def __init__(self, title: str, message: str, details: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(680, 430)
        layout = QVBoxLayout(self)
        if message:
            layout.addWidget(_text_label(message))
        self.text = QPlainTextEdit(details)
        self.text.setReadOnly(True)
        self.text.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        layout.addWidget(self.text, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.addButton("复制详情", QDialogButtonBox.ButtonRole.ActionRole).clicked.connect(
            lambda: QApplication.clipboard().setText(details))
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)


class VideoPreview(QWidget):
    """只播放截取的音轨，原片播放器用于同步画面。"""

    position = Signal(int)

    def __init__(self, path: Path, parent=None):
        super().__init__(parent)
        self.path = path
        self.player = None
        self.still = None
        self._review_audio = None
        self._work = None
        self._request = None
        self._clip = None
        self._autoplay = False
        self._target_ms = None
        self._seeking = False
        self._audio_only = False
        self._video_timeout = QTimer(self)
        self._video_timeout.setSingleShot(True)
        self._video_timeout.setInterval(3000)
        self._video_timeout.timeout.connect(self._use_audio_only)
        self._poll = QTimer(self)
        self._poll.setInterval(20)
        self._poll.timeout.connect(self._collect_clip)
        self.layout_box = QVBoxLayout(self)
        self.layout_box.setContentsMargins(0, 0, 0, 0)
        self.hide()

    def _load_player(self) -> None:
        from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer

        self.video_widget = VideoCanvas(self)
        self.video_widget.setMinimumSize(100, 120)
        self.video_widget.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        self.layout_box.addWidget(self.video_widget, 1)
        actions = QHBoxLayout()
        self.play_button = QPushButton("播放 / 暂停")
        self.play_button.setObjectName("quietButton")
        self.play_button.setAutoDefault(False)
        self.play_button.setEnabled(False)
        self.play_button.clicked.connect(self._toggle_playing)
        actions.addWidget(self.play_button)
        self.position_label = _text_label()
        actions.addWidget(self.position_label, 1)
        self.layout_box.addLayout(actions)
        self.player = QMediaPlayer(self)
        self.clip_player = QMediaPlayer(self)
        self.audio = QAudioOutput(self)
        self.clip_player.setAudioOutput(self.audio)
        self.player.setVideoSink(self.video_widget.sink)
        self.video_widget.sink.videoFrameChanged.connect(
            self._frame_ready, Qt.ConnectionType.QueuedConnection)
        self.player.mediaStatusChanged.connect(self._start_when_ready, Qt.ConnectionType.QueuedConnection)
        self.player.seekableChanged.connect(self._start_when_ready, Qt.ConnectionType.QueuedConnection)
        self.clip_player.mediaStatusChanged.connect(self._start_when_ready, Qt.ConnectionType.QueuedConnection)
        self.clip_player.playbackStateChanged.connect(self._sync_video)
        self.clip_player.positionChanged.connect(self._position_changed)
        self.clip_player.errorOccurred.connect(self._clip_error)

    def show_still(self, start, caption="", size=None):
        self.pause()
        if self.player is None:
            self._load_player()
        self.show()
        self.video_widget.show()
        self.video_widget.caption = caption
        self.video_widget.relative_size = size or 17.6
        self.video_widget.update()
        self.still = round((start or 0)*1000)
        if self.player.source().isEmpty():
            self.player.setSource(QUrl.fromLocalFile(str(self.path.resolve())))
        self._start_when_ready()

    def listen(self, start: float, end: float) -> None:
        if self.player is None:
            self._load_player()
        self.show()
        self.pause()
        if end is None or not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
            self.position_label.setText("请选择有效的开始和结束时间。")
            return
        if self._review_audio is None:
            self._review_audio = ReviewAudio(self.path)
        if self.player.source().isEmpty():
            self.player.setSource(QUrl.fromLocalFile(str(self.path.resolve())))
        self._request = (start, end)
        self._prepare_clip()
        self._prime_video(round(start * 1000))

    def _prepare_clip(self) -> None:
        if self._work is None and self._request is not None:
            self._work = (self._request, self._review_audio.prepare(*self._request))
            self._poll.start()

    def _collect_clip(self) -> None:
        if self._work is None:
            return
        requested, future = self._work
        if not future.done():
            return
        self._work = None
        self._poll.stop()
        try:
            clip = future.result()
        except (OSError, ValueError, RuntimeError) as error:
            if self._request == requested:
                self._clip_error(None, str(error))
        else:
            if self._request == requested:
                self._request = None
                self._clip = clip
                self.clip_player.setSource(QUrl.fromLocalFile(str(clip.path)))
            else:
                self._review_audio.discard(clip)
        self._prepare_clip()

    def _prime_video(self, target_ms: int) -> None:
        self._autoplay = True
        self._target_ms = target_ms
        self._seeking = False
        self._audio_only = False
        self.video_widget.show()
        self.play_button.setEnabled(False)
        self.position_label.setText("正在准备试听…")
        self._video_timeout.start()
        self._start_when_ready()

    def _start_when_ready(self, *_args) -> None:
        if not self._autoplay:
            if self.still is not None and self.player.isSeekable():
                target, self.still = self.still, None
                self.player.setPosition(target)
                self.player.pause()
            return
        status = self.clip_player.MediaStatus
        if self._target_ms is not None:
            video_status = self.player.mediaStatus()
            if video_status in (status.NoMedia, status.LoadingMedia):
                return
            if video_status == status.InvalidMedia or not self.player.hasVideo():
                self._use_audio_only()
            elif not self._seeking and self.player.isSeekable():
                # position() changes immediately. A decoded frame is the readiness signal.
                self._seeking = True
                self.player.setPosition(self._target_ms)
                self.player.pause()
            return
        if self._clip is not None and self.clip_player.mediaStatus() in (status.LoadedMedia, status.BufferedMedia):
            self._autoplay = False
            self.play_button.setEnabled(True)
            self._position_changed(self.clip_player.position())
            self.clip_player.play()

    def _frame_ready(self, frame) -> None:
        if self._target_ms is None or not self._seeking or not frame.isValid():
            return
        # Ignore queued frames from a previous selection. Qt timestamps are in microseconds.
        target = self._target_ms * 1000
        start, end = frame.startTime(), frame.endTime()
        if end <= start:
            end = start + 50_000
        if start < 0 or not start - 1000 <= target <= end + 1000:
            return
        self._video_timeout.stop()
        self._target_ms = None
        self._seeking = False
        self._start_when_ready()

    def _use_audio_only(self) -> None:
        if self._target_ms is None:
            return
        self._video_timeout.stop()
        self._target_ms = None
        self._seeking = False
        self._audio_only = True
        self.video_widget.hide()
        self._start_when_ready()

    def _sync_video(self, *_args) -> None:
        if self._clip is not None and self.clip_player.isPlaying() and not self._audio_only:
            self.player.play()
        elif self.player.isPlaying():
            self.player.pause()

    def _video_position(self, clip_position: int) -> int:
        return round(self._clip.start * 1000) + clip_position

    def _position_changed(self, position: int) -> None:
        if self._clip is not None:
            target = self._video_position(position)
            self.position.emit(target)
            prefix = "仅音频  " if self._audio_only else ""
            self.position_label.setText(prefix + _display_time(target / 1000.0))

    def _clip_error(self, _error, message: str) -> None:
        self._request = None
        self._autoplay = False
        self._target_ms = None
        self._video_timeout.stop()
        self.play_button.setEnabled(False)
        self.position_label.setText(message)

    def _toggle_playing(self) -> None:
        if self._clip is None:
            return
        if self.clip_player.isPlaying():
            self.clip_player.pause()
        elif self.clip_player.mediaStatus() == self.clip_player.MediaStatus.EndOfMedia:
            self.clip_player.setPosition(0)
            self._prime_video(self._video_position(0))
        else:
            self.clip_player.play()

    def pause(self) -> None:
        self.still = None
        if self.player is not None:
            self._request = None
            self._autoplay = False
            self._target_ms = None
            self._seeking = False
            self._video_timeout.stop()
            clip, self._clip = self._clip, None
            self.clip_player.stop()
            self.clip_player.setSource(QUrl())
            if self.player.isPlaying():
                self.player.pause()
            self.play_button.setEnabled(False)
            self.position_label.clear()
            if clip is not None:
                self._review_audio.discard(clip)

    def hideEvent(self, event) -> None:
        self.pause()
        if self._review_audio is not None:
            self._poll.stop()
            self._work = None
            self._review_audio.close()
            self._review_audio = None
        if self.player is not None:
            self.player.setSource(QUrl())
        super().hideEvent(event)


def time_choices(row):
    """One row per distinct SRT interval. Preserve sub-millisecond precision on adoption."""
    choices = row.get("alternatives", [])
    options = [("当前字幕", [row.get("start"), row.get("end")])]
    options.extend((choice["label"], (choice["start"], choice["end"]))
                   for choice in choices if choice.get("endpoint"))
    options.extend((("MMS", row.get("mms")), ("TIFA", row.get("tifa"))))
    if row.get("lock_start") or row.get("lock_end"):
        options.append(("自动结果", row.get("acoustic")))
    options.extend((choice["label"], (choice["start"], choice["end"]))
                   for choice in choices if not choice.get("endpoint"))
    distinct = {}
    for label, span in options:
        if not span or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in span):
            continue
        key = tuple(round(v * 1000) for v in span)
        if not 0 <= key[0] < key[1]:
            continue
        choice = distinct.setdefault(key, dict(label=label, start=span[0], end=span[1],
                                                current=label == "当前字幕", sources=[]))
        if label not in ("当前字幕", "备选", "自动结果") and label not in choice["sources"]:
            choice["sources"].append(label)
    used = set()
    for choice in distinct.values():
        name = choice["label"]
        number = 2
        while choice["label"] in used:
            choice["label"] = f"{name} {number}"
            number += 1
        used.add(choice["label"])
    return list(distinct.values())


class ReviewDialog(QDialog):
    def __init__(self, project: dict, config: dict, handlers: dict, *, parent=None):
        super().__init__(parent)
        self.config = config
        self.handlers = handlers
        self._editing_line = None
        self._loaded_fields = ()
        self.history = []
        self.future = []
        self.busy = False
        self.setWindowTitle("歌词校对")
        screen = (parent.screen() if parent else QApplication.primaryScreen()).availableGeometry()
        self.resize(min(1170, screen.width()-24), min(814, screen.height()-55))
        self.setMinimumSize(800, 560)
        self.selected_choice = None
        self._loading = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 10, 16, 12)
        layout.setSpacing(10)
        heading = QHBoxLayout()
        title = QLabel(Path(config["video"]).stem, objectName="appTitle")
        title.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        title.setToolTip(str(config["video"]))
        heading.addWidget(title, 1)
        self.undo_btn = self._button(heading, "", self._undo)
        self.redo_btn = self._button(heading, "", self._redo)
        for btn, glyph, label, key in ((self.undo_btn, "undo", "撤销", "Ctrl+Z"),
                                      (self.redo_btn, "redo", "重做", "Ctrl+Y")):
            btn.setObjectName("quietButton")
            btn.setAccessibleName(label)
            decorate(btn, glyph)
            btn.setToolTip(f"{label}  {key}")
            QShortcut(key, self, activated=btn.click)
        self.more_btn = MenuButton("更多", objectName="toolbarAction", autoDefault=False)
        self.more_btn.setCursor(Qt.PointingHandCursor)
        heading.addWidget(self.more_btn)
        menu = QMenu(self.more_btn)
        self.import_btn = menu.addAction("导入 SRT", self._import_srt)
        self.aliases_action = menu.addAction("歌曲读音词表", self._edit_aliases)
        self.more_btn.setMenu(menu)
        self.export_btn = self._button(heading, "重新导出", lambda: handlers["export"](self))
        self.export_btn.setObjectName("primaryButton")
        decorate(self.export_btn, "export")
        layout.addLayout(heading)
        self.warning = _text_label()
        self.warning.setObjectName("statusLabel")
        self.warning.setProperty("kind", "warning")
        layout.addWidget(self.warning)

        panes = QSplitter(Qt.Horizontal)
        panes.setChildrenCollapsible(False)
        panes.setHandleWidth(12)
        sidebar = QFrame(objectName="panel")
        sidebar.setMinimumWidth(220)
        left = QVBoxLayout(sidebar)
        left.setContentsMargins(7, 8, 7, 7)
        filters = QHBoxLayout()
        filters.setContentsMargins(9, 0, 2, 0)
        self.summary = _text_label()
        self.summary.setObjectName("mutedLabel")
        filters.addWidget(self.summary, 1)
        self.only_alerts = QPushButton("仅异常", checkable=True, autoDefault=False, objectName="choice")
        self.only_alerts.toggled.connect(self._filter_changed)
        filters.addWidget(self.only_alerts)
        left.addLayout(filters)
        self.table = QListWidget()
        self.table.setFocusPolicy(Qt.StrongFocus)
        self.table.setItemDelegate(LyricDelegate(self.table))
        self.table.setMouseTracking(True)
        self.table.setUniformItemSizes(True)
        self.table.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.table.currentRowChanged.connect(self._selection_changed)
        left.addWidget(self.table)
        panes.addWidget(sidebar)

        self.editor = QFrame(objectName="panel")
        detail = QVBoxLayout(self.editor)
        detail.setContentsMargins(16, 12, 16, 10)
        detail.setSpacing(7)
        self.preview = VideoPreview(Path(config["video"]), self)
        detail.addWidget(self.preview, 1)
        self.context = _text_label()
        self.context.setObjectName("sectionTitle")
        self.translation = _text_label()
        self.translation.setObjectName("mutedLabel")
        self.reason_label = _text_label()
        self.reason_label.setObjectName("statusLabel")
        for widget in (self.context, self.translation, self.reason_label):
            widget.setAlignment(Qt.AlignCenter)
            detail.addWidget(widget)
        self.timing = QWidget()
        time_layout = QVBoxLayout(self.timing)
        time_layout.setContentsMargins(0, 4, 0, 0)
        time_layout.setSpacing(7)
        self.choice_grid = QGridLayout()
        self.choice_grid.setSpacing(5)
        time_layout.addLayout(self.choice_grid)
        self.interval_pages = QStackedWidget()
        self.edit_page = QWidget()
        candidate_page = QWidget()
        self.interval_pages.addWidget(self.edit_page)
        self.interval_pages.addWidget(candidate_page)
        candidate = QHBoxLayout(candidate_page)
        candidate.setContentsMargins(0, 0, 0, 0)
        self.range_label = QLabel(objectName="sectionTitle")
        self.range_label.setWordWrap(True)
        candidate.addWidget(self.range_label, 1)
        self.adopt_btn = self._button(candidate, "采用", self._adopt_selection)
        self.adopt_btn.setObjectName("primaryButton")
        self.adopt_btn.setToolTip("采用并保存这组时间，可撤销")
        fields = QHBoxLayout(self.edit_page)
        fields.setContentsMargins(0, 0, 0, 0)
        self.start_edit, self.end_edit = QLineEdit(), QLineEdit()
        for title, field in (("开始", self.start_edit), ("结束", self.end_edit)):
            field.setObjectName("time")
            field.setAccessibleName(title+"时间")
            field.setPlaceholderText("分:秒.毫秒")
            field.setMinimumWidth(92)
            fields.addWidget(QLabel(title))
            fields.addWidget(field, 1)
        self.preview_edit = self._button(fields, "试听修改", self._listen_edits)
        self.preview_edit.setToolTip("试听输入框中的时间，无需先保存")
        time_layout.addWidget(self.interval_pages)
        detail.addWidget(self.timing)

        self.read_toggle = QToolButton()
        self.read_toggle.setText("读音修正")
        self.read_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.read_toggle.setCheckable(True)
        self.read_toggle.setAutoRaise(True)
        self.read_toggle.setArrowType(Qt.ArrowType.RightArrow)
        self.read_toggle.toggled.connect(self._toggle_reading)

        actions = QHBoxLayout()
        self.read_toggle.setMinimumHeight(26)
        actions.addWidget(self.read_toggle)
        self.read_btn = self._button(actions, "查看读音", lambda: handlers["readings"](self))
        self.read_btn.setObjectName("toolbarAction")
        self.read_btn.setCursor(Qt.PointingHandCursor)
        self.read_btn.setToolTip("按当前歌词、读音修正和歌曲词表生成读音")
        actions.addStretch()
        self.reset_btn = self._button(actions, "恢复自动结果", self._reset_selected_row)
        self.save_btn = self._button(actions, "保存修改", self._save_selected_row)
        self.save_btn.setObjectName("primaryButton")
        detail.addLayout(actions)
        self.read_panel = QWidget()
        reading = QVBoxLayout(self.read_panel)
        reading.setContentsMargins(0, 0, 0, 0)
        reading.setSpacing(8)
        self.actual_reading = _text_label()
        reading.addWidget(self.actual_reading)
        self.reading_edit = QLineEdit()
        self.reading_edit.setPlaceholderText("填写整句实际唱法，留空用自动读音")
        self.reading_edit.setAccessibleName("整句读音修正")
        reading.addWidget(self.reading_edit)
        self.read_panel.hide()
        detail.addWidget(self.read_panel)
        for field in (self.start_edit, self.end_edit, self.reading_edit):
            field.textChanged.connect(self._update_save_label)
        self.feedback = _text_label()
        self.feedback.setObjectName("mutedLabel")
        detail.addWidget(self.feedback)
        self.reading_spacer = QWidget()
        detail.addWidget(self.reading_spacer, 1)
        scroll = QScrollArea()
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.editor)
        scroll.setMinimumWidth(474)
        panes.addWidget(scroll)
        panes.setSizes([405, 728])
        layout.addWidget(panes, 1)

        self.wave_panel = QFrame(objectName="panel")
        area = QVBoxLayout(self.wave_panel)
        area.setContentsMargins(12, 6, 12, 6)
        area.setSpacing(4)
        legend = QHBoxLayout()
        self.wave_source = QLabel(objectName="badge")
        legend.addWidget(self.wave_source)
        legend.addStretch()
        legend.addWidget(QLabel("拖动边界调整时间   ·   滚轮缩放   ·   双击复位", objectName="mutedLabel"))
        area.addLayout(legend)
        self.wave = Waveform(config["video"])
        self.wave.sourceChanged.connect(self.wave_source.setText)
        self.preview.position.connect(self.wave.set_position)
        self.wave.changed.connect(self._drag_interval)
        for field in (self.start_edit, self.end_edit):
            field.textChanged.connect(self._fields_changed)
        area.addWidget(self.wave)
        layout.addWidget(self.wave_panel)
        QShortcut(QKeySequence("Space"), self, activated=self._space)
        self._still_timer = QTimer(self, singleShot=True, interval=90)
        self._still_timer.timeout.connect(self._still)
        self.finished.connect(lambda _result: self.preview.pause())
        self.install_project(project)
        self.table.setFocus()

    def _button(self, layout, label, callback):
        button = QPushButton(label)
        button.setAutoDefault(False)
        if callback:
            button.clicked.connect(callback)
        layout.addWidget(button)
        return button

    def _toggle_reading(self, opened):
        self.read_toggle.setArrowType(Qt.ArrowType.DownArrow if opened else Qt.ArrowType.RightArrow)
        self.read_panel.setVisible(opened)

    def _filter_changed(self, checked):
        if not self.resolve_unsaved():
            with QSignalBlocker(self.only_alerts):
                self.only_alerts.setChecked(not checked)
            return
        self.install_project(self.project)

    def install_project(self, project: dict) -> None:
        previous = self._selected_line()
        self.project = project
        self.rows = {row["line"]: row for row in project["rows"]}
        self.has_report = any(row.get("has_audio") or row.get("acoustic") for row in self.rows.values())
        self.timing.setVisible(self.has_report)
        self.reading_spacer.setVisible(not self.has_report)
        self.wave_panel.setVisible(self.has_report)
        if not self.has_report:
            self.preview.hide()
            self.wave.stop()
        elif self.isVisible():
            self.wave.load(project.get("video_sha256"))
        self.export_btn.setVisible(self.has_report)
        if not self.has_report:
            self.read_toggle.setChecked(True)
        counts = {risk: sum(row["risk"] == risk for row in self.rows.values()) for risk in RISK_LABELS}
        if not any(counts.values()):
            with QSignalBlocker(self.only_alerts):
                self.only_alerts.setChecked(False)
        self.only_alerts.setEnabled(any(counts.values()))
        self.only_alerts.setVisible(self.has_report or any(counts.values()))
        visible = [r for r in self.rows.values() if not self.only_alerts.isChecked() or r["risk"] >= 2]
        selected = next((i for i,r in enumerate(visible) if r["line"] >= (previous or 1)), max(0, len(visible)-1))
        with QSignalBlocker(self.table):
            self.table.clear()
            for row in visible:
                physical = " / ".join(map(str, row.get("physical", [])))
                edited = bool(row.get("lock_start") or row.get("lock_end") or row.get("override"))
                item = QListWidgetItem(row["source"]+"  "+row["text"])
                item.setData(Qt.UserRole, row["line"])
                item.setData(Qt.UserRole+1, (row["source"], row["text"], row["risk"], edited))
                notes = [row["source"], row["text"], f"源文件行（日文 / 中文）  {physical}"]
                if edited:
                    notes.append("已手动修改")
                item.setToolTip("\n".join(notes+list(row.get("reasons", []))))
                self.table.addItem(item)
            if visible:
                self.table.setCurrentRow(selected)
        labels = [f"共 {len(self.rows)} 句"]
        if counts[3]:
            labels.append(f"{counts[3]} 句未定位")
        if counts[2]:
            labels.append(f"{counts[2]} 句疑似错位")
        self.summary.setText("  ·  ".join(labels))
        warnings = list(project.get("warnings", []))
        if OutputPlan(Path(self.config["output"]), True).is_draft(self.config["report"]):
            warnings.insert(0, "当前打开的是最新草稿。")
        self.warning.setText("\n".join(warnings))
        self.warning.setVisible(bool(warnings))
        self._show_selected_row()

    def _selected_line(self) -> int | None:
        current = self.table.currentItem()
        return current.data(Qt.ItemDataRole.UserRole) if current is not None else None

    def _select_line(self, line: int) -> None:
        with QSignalBlocker(self.table):
            for i in range(self.table.count()):
                if self.table.item(i).data(Qt.UserRole) == line:
                    self.table.setCurrentRow(i)
                    break

    def showEvent(self, event):
        super().showEvent(event)
        if self.has_report:
            self.wave.load(self.project.get("video_sha256"))
            self._still_timer.start()

    def hideEvent(self, event):
        self._still_timer.stop()
        self.wave.stop()
        super().hideEvent(event)

    def _still(self):
        if self.isVisible() and self.has_report and self._editing_line in self.rows:
            row = self.rows[self._editing_line]
            self.preview.show_still(row.get("start"), row["text"], self.config.get("subtitle_size"))

    def keyPressEvent(self, event):
        if (event.key() in (Qt.Key_Up, Qt.Key_Down) and not event.modifiers()
                and not isinstance(QApplication.focusWidget(), QLineEdit)):
            step = 1 if event.key() == Qt.Key_Down else -1
            idx = self.table.currentRow()+step
            if 0 <= idx < self.table.count():
                self.table.setCurrentRow(idx)
            return
        super().keyPressEvent(event)

    def _space(self):
        if not self.has_report or self.busy or isinstance(QApplication.focusWidget(), QLineEdit):
            return
        if self.preview.player and self.preview.play_button.isEnabled():
            self.preview.play_button.click()
        elif self.selected_choice:
            self._listen_choice(self.selected_choice)
        elif self._editing_line:
            self._listen_edits()

    def _field_values(self):
        return self.start_edit.text(), self.end_edit.text(), self.reading_edit.text()

    def _update_save_label(self):
        row = self.rows.get(self._editing_line, {})
        unchanged = self._field_values() == self._loaded_fields
        dismiss = row.get("risk") == 2 and unchanged
        self.save_btn.setText("标为正常" if dismiss else "保存修改")
        comparing = self.selected_choice and not self.selected_choice["current"]
        self.save_btn.setVisible(not comparing and (dismiss or not unchanged))
        has_current = "当前字幕" in getattr(self, "listen_buttons", {})
        self.preview_edit.setVisible(not has_current and self._field_values()[:2] != self._loaded_fields[:2])
        if has_current:
            edited = self._field_values()[:2] != self._loaded_fields[:2]
            current = self.listen_buttons["当前字幕"]
            current.setText("修改后" if edited else "当前")
            current.setAccessibleName("试听"+current.text())
            current.setToolTip("试听输入框中的时间" if edited else current.property("sourceTip"))
        self.save_btn.setToolTip("消除此句提示，保留自动时间。可撤销。" if dismiss else "")

    def _selection_changed(self, *_args) -> None:
        requested = self._selected_line()
        if requested == self._editing_line:
            return
        if self._editing_line is not None and self._loaded_fields != self._field_values():
            self._select_line(self._editing_line)
            if not self.resolve_unsaved():
                return
            self._select_line(requested)
        self._show_selected_row()

    def resolve_unsaved(self) -> bool:
        if self._editing_line is None or self._loaded_fields == self._field_values():
            return True
        dialog = QMessageBox(self)
        dialog.setWindowTitle("有未保存的修改")
        dialog.setText(f"保存第 {self._editing_line} 句的修改？")
        save = dialog.addButton("保存", QMessageBox.ButtonRole.AcceptRole)
        discard = dialog.addButton("放弃修改", QMessageBox.ButtonRole.DestructiveRole)
        cancel = dialog.addButton("继续编辑", QMessageBox.ButtonRole.RejectRole)
        dialog.setDefaultButton(save)
        dialog.setEscapeButton(cancel)
        dialog.exec()
        if dialog.clickedButton() is save:
            return self._save_selected_row()
        if dialog.clickedButton() is discard:
            self._show_selected_row()
            return True
        return False

    def done(self, result: int) -> None:
        if self.resolve_unsaved():
            super().done(result)

    def _show_selected_row(self, *_args):
        line = self._selected_line()
        row = self.rows.get(line)
        if row is None:
            self.editor.setEnabled(False)
            return
        self.editor.setEnabled(True)
        self._loading = True
        self.preview.pause()
        self.wave.set_row(row, (self.rows.get(line-1), self.rows.get(line+1)), self.project.get("duration"))
        if self.isVisible() and self.has_report:
            self._still_timer.start()
        self.context.setText(f"{line}　{row['source']}")
        self.translation.setText(row["text"])
        reasons = list(row.get("reasons", ()))
        self.reason_label.setText(" · ".join(reasons))
        self.reason_label.setVisible(bool(reasons))
        self.reason_label.setProperty("kind", "error" if row["risk"] == 3 else "warning")
        self.reason_label.style().unpolish(self.reason_label)
        self.reason_label.style().polish(self.reason_label)
        reading = row.get("reading") or ""
        if row.get("reading_issue"):
            reading = "\n".join(filter(None, (reading, row["reading_issue"])))
        self.actual_reading.setText(reading)
        self.actual_reading.setVisible(bool(reading))
        self.start_edit.setText(_display_time(row["start"]) if row.get("start") is not None else "")
        self.end_edit.setText(_display_time(row["end"]) if row.get("end") is not None else "")
        self.reading_edit.setText(row.get("override", ""))
        self._editing_line = line
        self._loaded_fields = self._field_values()
        self._loading = False
        self._render_choices(row)
        if row.get("trimmed"):
            self.feedback.setText("已自动避开相邻字幕")
        else:
            self.feedback.setText("已手动调整时间" if row.get("lock_start") or row.get("lock_end") else "")
        self.set_busy(self.busy)

    def _render_choices(self, row):
        grid = self.choice_grid
        while grid.count():
            widget = grid.takeAt(0).widget()
            widget.hide()
            widget.deleteLater()
        self.choices = time_choices(row)
        self.listen_buttons = {}
        columns = 4 if len(self.choices) == 4 else 3
        for index, choice in enumerate(self.choices):
            name = choice["label"]
            title = "当前" if choice["current"] else name
            if not choice["current"]:
                models = [m for m in ("MMS", "TIFA") if m in choice["sources"]]
                if models:
                    title = " / ".join(models)
            listen = QPushButton(title, objectName="choice", checkable=True, autoDefault=False)
            decorate(listen, "play")
            listen.setAccessibleName("试听"+title)
            listen.setToolTip(" / ".join(dict.fromkeys([name, *choice["sources"]])) +
                              "  " + _display_time(choice["start"])+" – "+_display_time(choice["end"]))
            listen.setProperty("sourceTip", listen.toolTip())
            listen.clicked.connect(lambda checked=False, c=choice: self._listen_choice(c))
            grid.addWidget(listen, index//columns, index%columns)
            self.listen_buttons[name] = listen
        if self.choices and not any(c["current"] for c in self.choices):
            back = QPushButton("手动填写", objectName="choice", autoDefault=False)
            back.clicked.connect(self._return_to_fields)
            grid.addWidget(back, len(self.choices)//columns, len(self.choices)%columns)
        self._select_choice(None)

    def _return_to_fields(self):
        self.preview.pause()
        self._select_choice(None)

    def _select_choice(self, choice):
        self.selected_choice = choice
        for name, button in self.listen_buttons.items():
            button.setChecked(choice is not None and name == choice["label"])
        candidate = bool(choice and not choice["current"])
        self.interval_pages.setCurrentIndex(int(candidate))
        self._update_save_label()
        if candidate:
            pair = tuple(round(choice[k]*1000) for k in ("start", "end"))
            name = self.listen_buttons[choice["label"]].text()
            self.range_label.setText(f"{name}    {timestamp(pair[0])}  –  {timestamp(pair[1])}")
            self.wave.set_candidate(pair)
        elif self.wave.candidate:
            self.wave.set_candidate(None)

    def _listen_choice(self, choice):
        if choice["current"] and self._field_values()[:2] != self._loaded_fields[:2]:
            self._listen_edits()
            return
        self._select_choice(choice)
        self._play(choice["start"], choice["end"])

    def _adopt_selection(self):
        if self.selected_choice and not self.selected_choice["current"]:
            self._adopt(self.selected_choice)

    def _drag_interval(self, start, end):
        self._still_timer.stop()
        self.preview.pause()
        with QSignalBlocker(self.start_edit), QSignalBlocker(self.end_edit):
            self.start_edit.setText(timestamp(start))
            self.end_edit.setText(timestamp(end))
        self._update_save_label()

    def _fields_changed(self):
        if self._loading:
            return
        self._still_timer.stop()
        self.preview.pause()
        self._select_choice(None)
        try:
            a, b = self._validated_interval()
        except ValueError:
            return
        self.wave.set_fields(round(a*1000), round(b*1000))

    def set_busy(self, busy):
        self.busy = busy
        row = self.rows.get(self._editing_line, {})
        for control in (self.start_edit, self.end_edit, self.reading_edit, self.save_btn,
                        self.import_btn, self.read_btn, self.more_btn, self.export_btn,
                        self.adopt_btn, self.wave):
            control.setEnabled(not busy)
        self.undo_btn.setEnabled(bool(self.history) and not busy)
        self.redo_btn.setEnabled(bool(self.future) and not busy)
        self.reset_btn.setVisible(any(row.get(k) for k in ("lock_start", "lock_end", "override")))
        self.reset_btn.setEnabled(not busy)
        self.export_btn.setText("处理中…" if busy else "重新导出")

    def _listen_edits(self):
        try:
            start, end = self._validated_interval()
            self._select_choice(None)
            self._play(start, end)
        except ValueError as error:
            QMessageBox.warning(self, "检查时间", str(error))

    def _validated_interval(self):
        a, b = _parse_time(self.start_edit.text()), _parse_time(self.end_edit.text())
        if a is None or b is None or round(b*1000) <= round(a*1000):
            raise ValueError("请填写开始和结束时间，结束时间须晚于开始时间。")
        if self.project.get("duration") and b > self.project["duration"] + .05:
            raise ValueError("结束时间超过原片时长。")
        return a, b

    def _adopt(self, choice):
        line = self._editing_line
        if not self.resolve_unsaved() or self._editing_line != line:
            return
        project = deepcopy(self.project)
        try:
            edit_timing(project["rows"], line, start=choice["start"], end=choice["end"])
            self._commit(project, f"第 {line} 句已采用 {choice['label']}，可撤销")
        except ValueError as error:
            self.feedback.setText(f"未采用。{error}")
        except OSError as error:
            QMessageBox.warning(self, "未采用时间", str(error))

    def _play(self, start, end) -> None:
        try:
            self._still_timer.stop()
            # Use exactly the same milliseconds as the visible interval and SRT.
            self.preview.listen(round(start * 1000) / 1000, round(end * 1000) / 1000)
            if self.preview.player:
                self.preview.video_widget.caption = self.rows[self._editing_line]["text"]
                self.preview.video_widget.relative_size = self.config.get("subtitle_size") or 17.6
        except (ImportError, OSError, RuntimeError) as error:
            QMessageBox.warning(self, "无法播放原片", str(error))

    def _save_selected_row(self):
        project = deepcopy(self.project)
        line = self._editing_line
        row = project["rows"][line-1]
        try:
            values = self._field_values()
            if values == self._loaded_fields and row["risk"] == 2:
                row["confirmed_ms"] = interval_ms(row)
                self._commit(project, f"第 {line} 句已标为正常，可撤销")
                return True
            if values[:2] != self._loaded_fields[:2]:
                changes = {edge: value for i, (edge, value) in enumerate(
                    zip(("start", "end"), self._validated_interval())) if values[i] != self._loaded_fields[i]}
                edit_timing(project["rows"], line, **changes)
            row["override"] = values[2].strip()
            self._commit(project, f"第 {line} 句已保存")
            return True
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "未保存修改", str(error))
            return False

    def _reset_selected_row(self):
        line = self._editing_line
        project = deepcopy(self.project)
        row = project["rows"][line-1]
        for key in ("trimmed", "edge_order", "confirmed_ms"):
            row.pop(key, None)
        for edge, time in zip(("start", "end"), row.get("acoustic") or (None, None)):
            row[edge] = time
            row["lock_"+edge] = False
        row["override"] = ""
        try:
            fit_neighbors(project["rows"])
            self._commit(project, f"第 {line} 句已恢复自动结果")
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "未恢复自动结果", str(error))

    def _commit(self, project, message="已保存修改"):
        selected = self._editing_line or 0
        if project != self.project:
            adjusted = [str(r["line"]) for r in project["rows"] if r["line"] != selected
                        and r.get("trimmed") and interval_ms(r) != interval_ms(self.rows[r["line"]])]
            if adjusted:
                message += f"，已自动调整第 {'、'.join(adjusted)} 句"
            update_alerts(project["rows"])
            self.handlers["save"](project, self.config)
            self.history.append(self.project)
            self.future.clear()
            self.install_project(project)
        else:
            self._show_selected_row()
        original = project.get("inference_sources")
        if original and original != pronunciation_lines(project["rows"], project.get("aliases", {})):
            message += "，重新导出时自动更新读音和时间"
        out_of_order = [current["line"] for previous, current in zip(project["rows"], project["rows"][1:])
                        if (previous["start"] is not None and current["start"] is not None
                            and current["start"] < previous["start"])]
        if out_of_order:
            line = next((line for line in out_of_order if line in (selected, selected + 1)), out_of_order[0])
            message += f"。第 {line} 句早于上句，请在导出前调整顺序。"
        self.feedback.setText(message)

    def _import_srt(self) -> None:
        if not self.resolve_unsaved():
            return
        path, _ = QFileDialog.getOpenFileName(self, "导入校对后的 SRT", "", "SRT 字幕 (*.srt)")
        if path:
            try:
                self._commit(self.handlers["import"](self.project, path))
            except (OSError, ValueError) as error:
                DetailsDialog("无法导入 SRT", "请核对字幕与歌词行。", str(error), self).exec()

    def _restore(self, source: list, target: list) -> None:
        if source:
            project = source[-1]
            try:
                self.handlers["save"](project, self.config)
            except (OSError, ValueError) as error:
                QMessageBox.warning(self, "未恢复修改", str(error))
                return
            target.append(self.project)
            self.install_project(source.pop())

    def _undo(self) -> None:
        if self.resolve_unsaved():
            self._restore(self.history, self.future)

    def _redo(self) -> None:
        if self.resolve_unsaved():
            self._restore(self.future, self.history)

    def _edit_aliases(self) -> None:
        if not self.resolve_unsaved():
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("歌曲读音词表")
        dialog.resize(420, 330)
        layout = QVBoxLayout(dialog)
        layout.addWidget(_text_label("每行填写一个词和读音，用等号分隔。单句读音覆盖优先。"))
        original = self.project.get("aliases", {})
        editor = QPlainTextEdit("\n".join(f"{term}={reading}" for term, reading in original.items()))
        editor.setPlaceholderText("目一杯=めいっぱい")
        layout.addWidget(editor, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)

        def save():
            aliases = {}
            try:
                for number, raw in enumerate(editor.toPlainText().splitlines(), 1):
                    if not raw.strip():
                        continue
                    term, separator, reading = (part.strip() for part in raw.partition("="))
                    if not separator or not term or not reading or term in aliases:
                        raise ValueError(f"请检查第 {number} 行的词语和读音，避免重复词语。")
                    aliases[term] = reading
                self._commit(dict(self.project, aliases=aliases))
            except (OSError, ValueError) as error:
                QMessageBox.warning(dialog, "未保存词表", str(error))
                return
            dialog.accept()

        buttons.accepted.connect(save)
        dialog.exec()


