"""Shared visual language for the two PySide6 workspaces."""
from pathlib import Path
import re
from PySide6.QtCore import Qt, QProcess, QTimer, Signal, QSize, QRectF
from PySide6.QtGui import (QColor, QPainter, QPixmap, QIcon, QLinearGradient, QPen,
                           QFont, QFontMetrics)
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (QAbstractButton, QApplication, QComboBox, QDoubleSpinBox,
                               QPushButton, QStyleOptionButton, QWidget, QTabBar,
                               QStyledItemDelegate, QStyle)
from review_audio import _ffmpeg_path

THEMES = {
    "light": dict(window="#f4f5f9", surface="#ffffff", surface_alt="#f0f1f6", border="#dfe1ea",
                  text="#1d2133", muted="#626b80", accent="#624ce1", accent_hover="#503ac7",
                  accent_soft="#eeebff", ink="#5842d3", success="#117956", warning="#a5570b",
                  error="#c3364b", selection="#e7e3ff"),
    "dark": dict(window="#14151a", surface="#1d1f27", surface_alt="#272a35", border="#353846",
                 text="#eff0f7", muted="#abb0c3", accent="#7057ed", accent_hover="#8068f8",
                 accent_soft="#322d51", ink="#b3a4ff", success="#58d6aa", warning="#ffb753",
                 error="#ff7985", selection="#403765"),
}


def colors():
    app = QApplication.instance()
    return THEMES[app.property("studioTheme") or "light"]


# Local stroke paths share a 24px view box.
PATHS = {
    "wave": "M2 10v4 M6 6v12 M10 2v20 M14 8v8 M18 4v16 M22 10v4",
    "play": "M6 4l13 8-13 8Z",
    "video": "M3 5h13v14H3z M16 10l6-4v12l-6-4",
    "lyrics": "M5 3h10l4 4v14H5z M14 3v5h5 M9 12h6 M9 16h4",
    "folder": "M2 19V5h7l2 3h11v11z M2 11h20",
    "sliders": "M3 6h5m4 0h9M3 18h10m4 0h4 M8 4h4v4H8z M13 16h4v4h-4z",
    "export": "M4 14v6h16v-6 M12 15V3 M7 8l5-5 5 5",
    "review": "M3 4h18v15H3z M7 10h2m4 0h4 M7 14h6m3 0h1",
    "logs": "M4 5h16M4 12h11M4 19h14",
    "undo": "M9 5L3 11l6 6 M3 11h11q7 0 7 8",
    "redo": "M15 5l6 6-6 6 M21 11H10q-7 0-7 8",
    "arrow": "M9 5l7 7-7 7",
    "down": "M5 9l7 7 7-7",
}


def icon(name, color=None, size=18):
    stroke = color or colors()["muted"]
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
           f'<path d="{PATHS[name]}" stroke="{stroke}" stroke-width="1.8" '
           'fill="none" stroke-linejoin="round" stroke-linecap="round"/></svg>')
    px = QPixmap(size * 3, size * 3)
    px.fill(Qt.transparent)
    painter = QPainter(px)
    QSvgRenderer(svg.encode()).render(painter)
    painter.end()
    px.setDevicePixelRatio(3)
    return QIcon(px)


def decorate(button, name, color=None):
    button.setProperty("glyph", name)
    button.setProperty("stroke", color)
    primary = button.objectName() == "primaryButton"
    size = 19 if primary else 16
    button.setIcon(icon(name, colors()["ink"] if primary else color, size))
    button.setIconSize(QSize(size, size))
    button.setCursor(Qt.PointingHandCursor)


class MenuButton(QPushButton):
    def initStyleOption(self, option):
        super().initStyleOption(option)
        # Retain native menu handling without reserving space for an invisible arrow.
        option.features &= ~QStyleOptionButton.HasMenu


class ClearPathButton(QAbstractButton):
    def __init__(self, edit):
        super().__init__(edit)
        self.setAccessibleName("清空路径")
        self.setToolTip("清空路径")
        self.setFocusPolicy(Qt.NoFocus)
        self.setCursor(Qt.PointingHandCursor)
        self.clicked.connect(edit.clear)
        self.hide()
        edit.textChanged.connect(lambda text: self.setVisible(bool(text)))

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.translate(self.width()/2, self.height()/2)
        p.setPen(QPen(QColor(colors()["ink" if self.underMouse() else "muted"]),
                      1.6, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(-4, -4, 4, 4)
        p.drawLine(4, -4, -4, 4)


def style(c):
    sheet = """
    QWidget { color: @text; font-size: 13px; }
    QMainWindow, QDialog, QWidget#central, QScrollArea { background: @window; }
    QFrame#header, QFrame#footer, QFrame#logPanel, QWidget#panel, QFrame#settings {
        background: @surface; border: none;
    }
    QFrame#header { border-bottom: 1px solid @border; }
    QFrame#footer, QFrame#logPanel { border-top: 1px solid @border; }
    QWidget#panel, QFrame#settings { border: 1px solid @border; border-radius: 10px; }
    QLabel { background: transparent; }
    QLabel#appTitle { font-size: 18px; font-weight: 650; }
    QLabel#badge { background: @accent_soft; color: @ink; border-radius: 5px;
                   padding: 3px 7px; font-size: 11px; font-weight: 650; }
    QLabel#sectionTitle { font-size: 15px; font-weight: 600; }
    QLabel#mutedLabel, QLabel#fieldLabel, QLabel#statusLabel[kind=idle] { color: @muted; }
    QLabel#fieldLabel { font-size: 12px; }
    QLabel#statusLabel[kind=working] { color: @ink; }
    QLabel#statusLabel[kind=error] { color: @error; }
    QLabel#statusLabel[kind=warning] { color: @warning; }
    QLabel#statusLabel[kind=success] { color: @success; }
    QTabBar { background: transparent; }
    QTabBar::tab { padding: 8px 15px; margin: 0px 2px; color: @muted; border-radius: 6px; }
    QTabBar::tab:hover { background: @surface_alt; color: @text; }
    QTabBar::tab:selected { color: @ink; background: @accent_soft; font-weight: 600; }
    QTabWidget::pane { border: none; background: transparent; }
    QTabWidget QTabBar::tab { border-radius: 0; border-bottom: 2px solid transparent; padding: 8px 12px; }
    QTabWidget QTabBar::tab:selected { border-bottom-color: @accent; color: @ink; background: transparent; }
    QLineEdit, QComboBox, QDoubleSpinBox, QPlainTextEdit {
        border: 1px solid @border; border-radius: 6px; padding: 6px 9px;
        background: @surface; min-height: 20px; selection-background-color: @selection;
    }
    QComboBox, QDoubleSpinBox, QLineEdit#time { background: @surface_alt; }
    QLineEdit#time { font-family: "Consolas"; font-size: 14px; }
    QComboBox { padding-right: 22px; }
    QComboBox::drop-down { width: 0px; border: none; }
    QDoubleSpinBox::up-button, QDoubleSpinBox::down-button { background: @border; width: 20px; }
    QDoubleSpinBox::up-button:hover, QDoubleSpinBox::down-button:hover { background: @selection; }
    QLineEdit:focus, QComboBox:focus, QDoubleSpinBox:focus { border: 1px solid @accent; }
    QMenu, QComboBox QAbstractItemView { background: @surface; border: 1px solid @border;
        padding: 5px; selection-background-color: @selection; selection-color: @text; }
    QMenu::item { padding: 7px 24px; border-radius: 4px; }
    QMenu::item:selected { background: @accent_soft; }
    QMenu::separator { height: 1px; background: @border; margin: 5px; }
    QPushButton, QToolButton { min-height: 20px; border: 1px solid @border;
        background: @surface; border-radius: 6px; padding: 6px 12px; }
    QPushButton#quietButton, QToolButton { background: transparent; border-color: transparent;
        color: @muted; padding: 5px 8px; }
    QPushButton#choice { padding: 4px 9px; }
    QPushButton:hover, QToolButton:hover { background: @surface_alt; color: @text; }
    QPushButton:focus { border-color: @ink; }
    QPushButton#quietButton:hover, QToolButton:hover { color: @ink; background: @accent_soft; }
    QPushButton:checked { background: @accent_soft; color: @ink; border-color: transparent; }
    QToolButton:checked { background: transparent; color: @ink; border-color: transparent; }
    QPushButton#primaryButton, QPushButton#toolbarAction {
        background: transparent; border: 0; border-bottom: 2px solid transparent;
        border-radius: 0; padding: 7px 9px 5px; color: @text; }
    QPushButton#primaryButton { color: @ink; font-size: 14px; font-weight: 600; }
    QPushButton#primaryButton:hover, QPushButton#toolbarAction:hover,
    QPushButton#primaryButton:focus, QPushButton#toolbarAction:focus {
        color: @ink; border-bottom-color: @ink; }
    QPushButton#primaryButton:pressed, QPushButton#toolbarAction:pressed { color: @muted; }
    QPushButton:pressed { background: @selection; }
    QWidget:disabled, QPushButton:disabled, QMenu::item:disabled, QTabBar::tab:disabled { color: @muted; }
    QPushButton:disabled { background: @surface_alt; border-color: @border; color: @muted; }
    QPushButton#primaryButton:disabled, QPushButton#toolbarAction:disabled,
    QPushButton#quietButton:disabled { background: transparent; border-color: transparent; color: @muted; }
    QProgressBar { background: @border; border: none; border-radius: 2px; }
    QProgressBar::chunk { background: @accent; border-radius: 2px; }
    QSplitter::handle { background: transparent; }
    QListWidget, QTreeWidget { background: @surface; border: 0; outline: none; }
    QTreeWidget::item { padding: 6px 0px; }
    QHeaderView::section { background: @surface_alt; padding: 7px; border: none; color: @muted; }
    QScrollBar:vertical { background: transparent; width: 9px; margin: 0; }
    QScrollBar::handle:vertical { background: @border; min-height: 30px; border-radius: 4px; }
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
    QToolTip { color: @text; background: @surface; border: 1px solid @border; padding: 4px; }
    """
    return re.sub(r"@(\w+)", lambda m: c[m[1]], sheet)


class Switch(QTabBar):
    """Compact keyboard-accessible selection with stable ids."""
    def __init__(self, *options):
        super().__init__()
        self.setDrawBase(False)
        self.setExpanding(False)
        for label, key in options:
            self.setTabData(self.addTab(label), key)

    def currentData(self):
        return self.tabData(self.currentIndex())

    def findData(self, value):
        return next((i for i in range(self.count()) if self.tabData(i) == value), -1)


class OutputSwitch(Switch):
    def __init__(self):
        super().__init__(("硬字幕视频", False), ("仅生成 SRT", True))
        self.setExpanding(True)

    def isChecked(self):
        return bool(self.currentData())

    def setChecked(self, checked):
        self.setCurrentIndex(int(checked))


class Selector(QComboBox):
    def paintEvent(self, event):
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(QColor(colors()["muted"]), 1.6, Qt.SolidLine, Qt.RoundCap))
        x, y = self.width()-16, self.height()//2
        p.drawLine(x-4, y-2, x, y+2)
        p.drawLine(x, y+2, x+4, y-2)


class SubtitleSize(QDoubleSpinBox):
    def paintEvent(self, event):
        super().paintEvent(event)
        p = QPainter(self)
        p.setPen(QPen(QColor(colors()["muted"]), 1.4))
        x, y = self.width()-11, self.height()//4
        p.drawLine(x-3, y, x+3, y)
        p.drawLine(x, y-3, x, y+3)
        p.drawLine(x-3, 3*y, x+3, 3*y)


class VideoCanvas(QWidget):
    """Paint the latest decoded frame and the selected translation together."""
    def __init__(self, parent):
        super().__init__(parent)
        from PySide6.QtMultimedia import QVideoSink
        self.sink = QVideoSink(self)
        self.sink.videoFrameChanged.connect(self.update_frame)
        self.caption = ""
        self.relative_size = 17.6

    def update_frame(self, _):
        self.update()

    def paintEvent(self, event):
        from PySide6.QtMultimedia import QVideoFrame
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#0d0e13"))
        frame = self.sink.videoFrame()
        if not frame.isValid():
            return
        options = QVideoFrame.PaintOptions()
        options.aspectRatioMode = Qt.KeepAspectRatio
        options.backgroundColor = QColor("#0d0e13")
        frame.paint(p, self.rect(), options)
        if not self.caption:
            return
        size = frame.size().scaled(self.size(), Qt.KeepAspectRatio)
        font = QFont(QApplication.font())
        font.setPixelSize(max(12, round(size.height()*self.relative_size/288)))
        font.setWeight(QFont.DemiBold)
        p.setFont(font)
        width = max(1, size.width()-20)
        rect = self.rect().adjusted((self.width()-width)//2, 0, -(self.width()-width)//2,
                                    -(self.height()-size.height())//2-10)
        flags = Qt.AlignBottom | Qt.AlignHCenter | Qt.TextWordWrap
        p.setPen(Qt.black)
        for x,y in ((-1,-1),(1,-1),(-1,1),(1,1),(0,2)):
            p.drawText(rect.translated(x,y), flags, self.caption)
        p.setPen(Qt.white)
        p.drawText(rect, flags, self.caption)


class Poster(QWidget):
    browse = Signal()
    dropped = Signal(list)
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(135)
        self.setAcceptDrops(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAccessibleName("选择视频或拖入视频和歌词")
        self.path = ""
        self.seek = 1.0
        self.speech = False
        self.image = QPixmap()
        self.meta = ""
        self.job = QProcess(self)
        self.job.finished.connect(self._finish)
        self.job.errorOccurred.connect(self._error)
        self.timer = QTimer(self, singleShot=True, interval=260)
        self.timer.timeout.connect(self._start)

    def set_path(self, path):
        self.path = path.strip()
        self.seek = 1.0
        self.image = QPixmap()
        self.meta = ""
        self.timer.start(260)
        self.update()

    def _start(self):
        if self.job.state() != QProcess.NotRunning:
            self.job.kill()
            self.timer.start(260)
            return
        if not self.path or not Path(self.path).is_file():
            return
        try:
            ffmpeg = _ffmpeg_path()
        except RuntimeError:
            self._error()
            return
        self.loading = self.path
        self.job.start(ffmpeg, ["-hide_banner", "-nostdin", "-ss", str(self.seek),
            "-i", str(Path(self.path).absolute()), "-map", "0:v:0", "-frames:v", "1",
            "-vf", "scale=1280:720:force_original_aspect_ratio=decrease", "-c:v", "mjpeg",
            "-q:v", "3", "-f", "image2pipe", "-"])

    def _error(self, *_):
        self.meta = "无法读取缩略图"
        self.update()

    def _finish(self, code, *_):
        data = bytes(self.job.readAllStandardOutput())
        log = bytes(self.job.readAllStandardError()).decode(errors="replace")
        if self.loading != self.path or self.timer.isActive():
            return
        if code or not self.image.loadFromData(data):
            if not code and self.seek:
                self.seek = 0
                self.timer.start()
                return
            self._error()
            return
        duration = re.search(r"Duration: (\d+:\d+:\d+)", log)
        if duration and self.seek == 1:
            sample = self.image.scaled(16, 9, Qt.IgnoreAspectRatio, Qt.SmoothTransformation).toImage()
            if max(sample.pixelColor(x, y).value() for y in range(9) for x in range(16)) < 35:
                hours, minutes, seconds = map(int, duration[1].split(":"))
                length = hours*3600 + minutes*60 + seconds
                if length > 3:
                    self.seek = length * .35
                    self.timer.start(10)
                    return
        self.timer.setInterval(260)
        resolution = re.search(r"Video: .*?\b(\d{2,5})x(\d{2,5})\b", log)
        self.meta = "   ·   ".join(filter(None, [
            " × ".join(resolution.groups()) if resolution else "", duration[1] if duration else ""]))
        self.update()

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.dropped.emit([url.toLocalFile() for url in e.mimeData().urls() if url.isLocalFile()])
        e.acceptProposedAction()

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton and self.rect().contains(e.pos()):
            self.browse.emit()

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Return, Qt.Key_Space):
            self.browse.emit()
        else:
            super().keyPressEvent(e)

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        c = colors()
        box = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        w, h = self.width(), self.height()
        p.setPen(QPen(QColor(c["accent"] if self.hasFocus() else c["border"]), 1))
        if not self.image.isNull():
            p.setBrush(QColor("#101116"))
            p.drawRoundedRect(box, 10, 10)
            scale = min((w-4)/self.image.width(), (h-4)/self.image.height())
            iw, ih = self.image.width()*scale, self.image.height()*scale
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            p.drawPixmap(QRectF((w-iw)/2, (h-ih)/2, iw, ih), self.image, QRectF(self.image.rect()))
            shade = QLinearGradient(0, h-68, 0, h)
            shade.setColorAt(0, QColor(0, 0, 0, 0))
            shade.setColorAt(1, QColor(0, 0, 0, 210))
            p.fillRect(2, h-68, w-4, 66, shade)
            p.setPen(Qt.white)
            p.drawText(16, h-16, p.fontMetrics().elidedText(Path(self.path).name, Qt.ElideMiddle, w-240))
            p.drawText(0, h-36, w-16, 26, Qt.AlignRight | Qt.AlignVCenter, self.meta)
        else:
            grad = QLinearGradient(0, 0, w, h)
            grad.setColorAt(0, QColor(c["surface"]))
            grad.setColorAt(1, QColor(c["accent_soft"]))
            p.setBrush(grad)
            p.drawRoundedRect(box, 10, 10)
            mid = h//2
            p.setPen(QPen(QColor(c["ink"]), 4, Qt.SolidLine, Qt.RoundCap))
            for i, a in enumerate([4, 8, 16, 10, 22, 13, 6, 12, 5]):
                x = w//2 + (i-4)*8
                p.drawLine(x, mid-36-a, x, mid-36+a)
            p.setPen(QColor(c["text"]))
            f = p.font()
            f.setPixelSize(16)
            f.setWeight(QFont.DemiBold)
            p.setFont(f)
            p.drawText(0, mid, w, 26, Qt.AlignCenter, self.meta or ("拖入视频" if self.speech else "拖入视频和歌词"))
            f.setPixelSize(13)
            f.setWeight(QFont.Normal)
            p.setFont(f)
            p.setPen(QColor(c["muted"]))
            p.drawText(0, mid+28, w, 25, Qt.AlignCenter, "或点击此处选择视频")


class LyricDelegate(QStyledItemDelegate):
    def sizeHint(self, option, index):
        return QSize(100, 62)

    def paint(self, p, option, index):
        c = colors()
        r = option.rect
        selected = bool(option.state & QStyle.State_Selected)
        p.save()
        p.setRenderHint(QPainter.Antialiasing)
        if selected or option.state & QStyle.State_MouseOver:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(c["accent_soft" if selected else "surface_alt"]))
            p.drawRoundedRect(r.adjusted(3, 1, -4, -1), 7, 7)
        if selected:
            p.fillRect(r.left()+3, r.top()+11, 3, r.height()-22, QColor(c["accent"]))
        line = index.data(Qt.UserRole)
        source, translation, risk, edited = index.data(Qt.UserRole+1)
        p.setPen(QColor(c["ink" if selected else "muted"]))
        p.drawText(r.adjusted(8, 0, 42-r.width(), 0), Qt.AlignCenter, str(line))
        f = option.font
        for i, value in enumerate((source, translation)):
            f.setPixelSize(13 if i else 14)
            f.setWeight(QFont.DemiBold if selected and not i else QFont.Normal)
            p.setFont(f)
            p.setPen(QColor(c["muted" if i else "text"]))
            p.drawText(r.left()+48, r.top()+24+i*22, QFontMetrics(f).elidedText(value, Qt.ElideRight, max(1, r.width()-80)))
        if risk >= 2:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(c["warning" if risk == 2 else "error"]))
            p.drawEllipse(r.right()-21, r.center().y()-4, 8, 8)
        if edited:
            p.setPen(QPen(QColor(c["ink"]), 2))
            p.drawLine(r.right()-21, r.bottom()-13, r.right()-14, r.bottom()-20)
        p.restore()
