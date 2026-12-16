"""Media-time waveform. Only the displayed envelope uses downsampled PCM."""
from array import array
from pathlib import Path
import math
import re
from PySide6.QtCore import Qt, QProcess, Signal, QLine
from PySide6.QtGui import QPainter, QColor, QPen, QFont
from PySide6.QtWidgets import QWidget
from alignment_cache import root as cache_root
from review_audio import _ffmpeg_path
from studio_ui import colors


def timestamp(ms):
    minutes, rest = divmod(int(ms), 60000)
    return f"{minutes:02d}:{rest/1000:06.3f}"


class Waveform(QWidget):
    changed = Signal(int, int)
    sourceChanged = Signal(str)
    # 40 samples at 8 kHz per peak. Selection, ruler and player use milliseconds.
    step = 5

    def __init__(self, video):
        super().__init__()
        self.video = Path(video)
        self.setMinimumHeight(102)
        self.setMouseTracking(True)
        self.setToolTip("拖动两端调整时间，拖动中间平移。滚轮缩放，拖动空白处移动视野，双击复位。")
        self.setAccessibleName("字幕时间轴")
        self.peaks = bytearray()
        self.buffer = bytearray()
        self.left, self.span = 0, 8000
        self.interval = self.candidate = self.drag = self.playhead = None
        self.neighbors = []
        self.duration = None
        self.job = QProcess(self)
        self.job.readyReadStandardOutput.connect(self._read)
        self.job.finished.connect(self._finish)
        self.job.errorOccurred.connect(self._error)
        self.source = None
        self.complete = False
        self.hint = "正在读取波形…"
        self.stopping = False

    def load(self, digest):
        vocals = None
        if isinstance(digest, str) and re.fullmatch("[a-fA-F0-9]{64}", digest):
            vocals = cache_root() / digest / "vocals.wav"
        source = vocals if vocals and vocals.is_file() else self.video
        if self.source == source and (self.complete or self.job.state() != QProcess.NotRunning):
            return
        self._decode(source)

    def _decode(self, source):
        self.stop()
        self.source = source
        self.complete = False
        self.peaks.clear()
        self.buffer.clear()
        self.hint = "正在读取波形…"
        self.sourceChanged.emit("原片波形" if source == self.video else "人声波形  ·  试听原片")
        try:
            ffmpeg = _ffmpeg_path()
        except RuntimeError:
            self._error()
            return
        self.job.start(ffmpeg, ["-nostdin", "-hide_banner", "-loglevel", "error",
            "-copyts", "-start_at_zero", "-i", str(source.absolute()), "-map", "0:a:0",
            "-af", "aresample=8000:async=1:first_pts=0", "-ac", "1", "-f", "s16le", "-"])

    def _read(self):
        self.buffer.extend(bytes(self.job.readAllStandardOutput()))
        stride = self.step * 8
        size = len(self.buffer) // (stride*2) * (stride*2)
        samples = array("h", self.buffer[:size])
        del self.buffer[:size]
        for i in range(0, len(samples), stride):
            chunk = samples[i:i+stride]
            peak = max(abs(min(chunk)), max(chunk))
            self.peaks.append(round(255 * math.sqrt(peak / 32768)))
        self.update()

    def _finish(self, code, *_):
        if self.stopping:
            return
        self._read()
        self.complete = not code and bool(self.peaks)
        if not self.complete:
            if self.source != self.video:
                self._decode(self.video)
            else:
                self._error()

    def _error(self, *_):
        self.hint = "波形不可用，可直接输入时间"
        self.update()

    def stop(self):
        if self.job.state() != QProcess.NotRunning:
            self.stopping = True
            self.job.kill()
            self.job.waitForFinished(1000)
            self.stopping = False

    def set_row(self, row, neighbors, duration):
        self.duration = round(duration*1000) if duration else None
        self.neighbors = [(round(n["start"]*1000), round(n["end"]*1000), n["line"])
                          for n in neighbors if n and n.get("start") is not None and n.get("end") is not None]
        self.playhead = self.drag = self.candidate = None
        self.interval = ((round(row["start"]*1000), round(row["end"]*1000))
                         if row.get("start") is not None and row.get("end") is not None else None)
        self.fit()

    def fit(self):
        ends = [v for pair in (self.interval, self.candidate) if pair for v in pair]
        if not ends:
            ends = [self.neighbors[0][1] if self.neighbors else 0]
        a, b = min(ends), max(ends)
        self.span = max(4500, (b-a)*1.6, b-a+2600)
        self.left = self._clamp((a+b-self.span)/2)
        self.update()

    def _clamp(self, left):
        # Leave space beyond the media edges for grabbing a handle at zero/end.
        return max(-self.span*.06, min(left, self.duration-self.span*.94) if self.duration and self.duration>self.span else left)

    def x(self, ms):
        return round((ms-self.left)*self.width()/self.span)

    def set_position(self, ms):
        self.playhead = ms
        self.update()

    def set_candidate(self, pair):
        self.candidate = pair
        self.playhead = None
        self.fit()

    def set_fields(self, a, b):
        self.interval = (a, b)
        self.candidate = self.playhead = None
        if not self.drag and (self.x(a)<0 or self.x(b)>self.width()):
            self.fit()
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        c = colors()
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QColor(c["surface"]))
        p.setFont(QFont("Consolas", 9))
        center = (h+2)//2
        ticks = next((i for i in [10,20,50,100,200,500,1000,2000,5000,10000,30000,60000]
                      if i*w/self.span > 92), 120000)
        for ms in range(max(0, math.ceil(self.left/ticks)*ticks), int(self.left+self.span), ticks):
            x = self.x(ms)
            p.setPen(QColor(c["border"]))
            p.drawLine(x, 22, x, h-6)
            p.setPen(QColor(c["muted"]))
            p.drawText(x+3, 14, timestamp(ms))
        for a, b, line in self.neighbors:
            x, y = self.x(a), self.x(b)
            p.fillRect(x, 22, y-x, h-24, QColor(c["surface_alt"]))
            p.setPen(QColor(c["muted"]))
            if min(y, w)-max(0,x) > 40:
                p.drawText(max(x,0)+6, h-8, f"#{line}")
        pair = self.candidate or self.interval
        if pair:
            x, y = map(self.x, pair)
            p.fillRect(x, 22, y-x, h-24, QColor(c["accent_soft"]))
        p.setPen(QColor(c["border"]))
        p.drawLine(0, center, w, center)
        if self.peaks:
            lines = [[], []]
            for pos in range(0, w, 2):
                i = int((self.left+pos*self.span/w)/self.step)
                if 0 <= i < len(self.peaks):
                    j = int((self.left+(pos+2)*self.span/w)/self.step)
                    amplitude = max(self.peaks[i:max(i+1,j)])*(h-54)//510
                    lines[int(bool(pair and x<=pos<=y))].append(QLine(pos,center-amplitude,pos,center+amplitude))
            for batch, key in zip(lines, ("muted", "ink")):
                if batch:
                    p.setPen(QColor(c[key]))
                    p.drawLines(batch)
        else:
            p.setPen(QColor(c["muted"]))
            p.drawText(self.rect(), Qt.AlignCenter, self.hint)
        if self.candidate and self.interval:
            p.setPen(QPen(QColor(c["muted"]), 1, Qt.DashLine))
            for ms in self.interval:
                p.drawLine(self.x(ms), 23, self.x(ms), h-3)
        if pair:
            for i, ms in enumerate(pair):
                edge = self.x(ms)
                p.setPen(QPen(QColor(c["ink"]), 2))
                p.drawLine(edge, 22, edge, h-2)
                if not self.candidate:
                    p.fillRect(edge-4, center-11, 9, 22, QColor(c["accent"]))
                    p.setPen(Qt.white)
                    p.drawLine(edge, center-5, edge, center+5)
                if y-x>155:
                    p.setPen(QColor(c["ink"]))
                    p.drawText(edge-68 if i else edge+6, h-8, timestamp(ms))
        if self.playhead is not None:
            p.setPen(QPen(QColor(c["warning"]), 2))
            p.drawLine(self.x(self.playhead), 17, self.x(self.playhead), h-1)

    def _hit(self, pos):
        if self.interval and not self.candidate:
            x, y = map(self.x, self.interval)
            if min(abs(pos-x),abs(pos-y)) <= 9:
                return "start" if abs(pos-x)<abs(pos-y) else "end"
            if x < pos < y:
                return "move"
        return "pan"

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            x = event.position().x()
            self.drag = (self._hit(x), x, self.left, self.interval)

    def mouseMoveEvent(self, event):
        pos = event.position().x()
        if not self.drag:
            self.setCursor({"pan":Qt.OpenHandCursor, "move":Qt.SizeAllCursor}.get(self._hit(pos), Qt.SizeHorCursor))
            return
        action, x, left, interval = self.drag
        delta = round((pos-x)*self.span/self.width())
        if action == "pan":
            self.left = self._clamp(left-delta)
            self.update()
            return
        a, b = interval
        limit = self.duration or max(b+max(delta, 0), len(self.peaks)*self.step)
        if action == "start":
            a = max(0, min(a+delta, b-1))
        elif action == "end":
            b = min(limit, max(a+1, b+delta))
        else:
            delta = max(-a, min(delta, limit-b))
            a, b = a+delta, b+delta
        if 0 <= a < b and (a,b) != self.interval:
            self.set_fields(a,b)
            self.changed.emit(a,b)

    def mouseReleaseEvent(self, event):
        self.drag = None

    def mouseDoubleClickEvent(self, event):
        self.drag = None
        self.fit()

    def wheelEvent(self, event):
        if self.drag:
            return
        ratio = event.position().x()/self.width()
        anchor = self.left+ratio*self.span
        self.span = min(max(60000, self.duration or 0), max(200, self.span * .8**(event.angleDelta().y()/120)))
        self.left = self._clamp(anchor-ratio*self.span)
        self.update()
