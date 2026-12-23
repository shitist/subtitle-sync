"""Shared FFmpeg executable for waveforms and thumbnails."""
import shutil
import sys
from pathlib import Path


def _ffmpeg_path() -> str:
    bundled = Path(getattr(sys, "_MEIPASS", Path(__file__).parent)) / "imageio_ffmpeg" / "binaries" / "ffmpeg.exe"
    if bundled.is_file():
        return str(bundled)
    if path := shutil.which("ffmpeg"):
        return path
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError) as error:
        raise RuntimeError("未找到用于试听的 FFmpeg。") from error
