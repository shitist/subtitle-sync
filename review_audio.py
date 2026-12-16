"""Prepare sample-bounded audio from the review video's first audio track."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import wave
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING
from itertools import count
from pathlib import Path
from threading import Event


def _ffmpeg_path() -> str:
    if path := shutil.which("ffmpeg"):
        return path
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError) as error:
        raise RuntimeError("未找到用于试听的 FFmpeg。") from error


def _sample_at_or_after(seconds: float, rate: int) -> int:
    # Sample timestamps in the half-open interval [start, end).
    return int((Decimal(str(seconds)) * rate).to_integral_value(rounding=ROUND_CEILING))


@dataclass(frozen=True)
class AudioClip:
    path: Path
    start: float


class ReviewAudio:
    def __init__(self, video: Path):
        self.video = video.resolve()
        self._directory = tempfile.TemporaryDirectory(prefix="subtitle-preview-", ignore_cleanup_errors=True)
        self._folder = Path(self._directory.name)
        self._source = self._folder / "source.wav"
        self._numbers = count()
        self._closed = Event()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="subtitle-preview")

    def prepare(self, start: float, end: float) -> Future[AudioClip]:
        destination = self._folder / f"clip-{next(self._numbers)}.wav"
        return self._executor.submit(self._prepare, destination, start, end)

    def discard(self, clip: AudioClip) -> None:
        def remove():
            try:
                clip.path.unlink(missing_ok=True)
            except PermissionError:
                # Windows may still be releasing the previous media source.
                # The directory is also removed when the review closes.
                pass

        self._executor.submit(remove)

    def close(self) -> None:
        self._closed.set()
        self._executor.submit(self._directory.cleanup)
        self._executor.shutdown(wait=False)

    def _prepare(self, destination: Path, start: float, end: float) -> AudioClip:
        if self._closed.is_set():
            raise CancelledError
        if not self._source.exists():
            self._decode()
        try:
            with wave.open(str(self._source), "rb") as source:
                rate = source.getframerate()
                first = _sample_at_or_after(start, rate)
                stop = min(_sample_at_or_after(end, rate), source.getnframes())
                if first >= stop:
                    raise ValueError("所选时间内没有可播放的音频采样。")
                source.setpos(first)
                with wave.open(str(destination), "wb") as clip:
                    clip.setparams(source.getparams())
                    clip.setnframes(stop - first)
                    remaining = stop - first
                    while remaining:
                        if self._closed.is_set():
                            raise CancelledError
                        frames = min(rate, remaining)
                        data = source.readframes(frames)
                        if len(data) != frames * source.getnchannels() * source.getsampwidth():
                            raise OSError("原片试听音频不完整。")
                        clip.writeframesraw(data)
                        remaining -= frames
        except wave.Error as error:
            destination.unlink(missing_ok=True)
            raise RuntimeError(f"无法读取试听音频。{error}") from error
        except (OSError, ValueError, CancelledError):
            destination.unlink(missing_ok=True)
            raise
        return AudioClip(destination, first / rate)

    def _decode(self) -> None:
        ffmpeg = _ffmpeg_path()
        # Use the same media time origin as alignment, at the original sample rate
        # and channel count. A late first audio packet is padded from media time zero.
        command = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                   "-copyts", "-start_at_zero", "-i", str(self.video), "-map", "0:a:0",
                   "-af", "aresample=async=1:first_pts=0", "-c:a", "pcm_s16le", str(self._source)]
        with subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        ) as process:
            while True:
                try:
                    _, stderr = process.communicate(timeout=0.2)
                    break
                except subprocess.TimeoutExpired:
                    if self._closed.is_set():
                        process.kill()
                        process.communicate()
                        raise CancelledError
        if process.returncode:
            self._source.unlink(missing_ok=True)
            details = stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"无法提取原片音轨（FFmpeg 退出码 {process.returncode}）。\n{details}")
