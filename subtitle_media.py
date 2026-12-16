"""FFmpeg settings shared by the three alignment and export routes."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from subtitle_delivery import CommandError, check_cancelled


TIMELINE_PROFILE = "first-audio-copyts-start-at-zero-aresample-v2"


@dataclass(frozen=True)
class BurnProfile:
    video_encoder: str
    audio_encoder: str
    options: tuple[str, ...]


PROFILES = {
    ".mp4": BurnProfile("libx264", "aac", ("-crf", "18", "-preset", "fast", "-movflags", "+faststart")),
    ".mkv": BurnProfile("libx264", "aac", ("-crf", "18", "-preset", "fast")),
    ".webm": BurnProfile("libvpx-vp9", "libopus", ("-crf", "24", "-b:v", "0")),
}


def extract_command(ffmpeg, video, wav, sample_rate, channels):
    return [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-copyts", "-start_at_zero",
            "-i", str(video), "-map", "0:a:0", "-af", "aresample=async=1:first_pts=0",
            "-ar", str(sample_rate), "-ac", str(channels), "-c:a", "pcm_s16le", str(wav)]


def _first_audio(ffmpeg, video):
    sibling = Path(ffmpeg).with_name("ffprobe.exe" if Path(ffmpeg).suffix.lower() == ".exe" else "ffprobe")
    probe = str(sibling) if sibling.is_file() else shutil.which("ffprobe")
    if not probe:
        return {}
    try:
        result = subprocess.run([probe, "-v", "error", "-select_streams", "a:0", "-show_entries",
                                 "stream=codec_name,profile,channels,sample_rate", "-of", "json", str(video)],
                                capture_output=True, check=True, encoding="utf-8", errors="replace", timeout=20)
        streams = json.loads(result.stdout)["streams"]
        return streams[0] if streams else {}
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError):
        return {}


def audio_encoder(profile, ffmpeg, video):
    audio = _first_audio(ffmpeg, video)
    if profile.audio_encoder == "aac":
        if (audio.get("codec_name") == "aac" and audio.get("profile") == "LC"
                and audio.get("channels") in {1, 2} and audio.get("sample_rate") in {"44100", "48000"}):
            return "copy"
    elif audio.get("codec_name") in {"opus", "vorbis"}:
        return "copy"
    return profile.audio_encoder


def check_burn_runtime(ffmpeg, video, output, run):
    profile = PROFILES[output.suffix.lower()]
    filters = run([ffmpeg, "-hide_banner", "-filters"], "检查 FFmpeg 字幕滤镜").stdout
    if not any(line.split()[1:2] == ["subtitles"] for line in filters.splitlines()):
        raise CommandError("FFmpeg 缺少 subtitles 字幕滤镜", [ffmpeg], None)
    encoders = run([ffmpeg, "-hide_banner", "-encoders"], "检查 FFmpeg 编码器").stdout
    names = {line.split()[1] for line in encoders.splitlines() if len(line.split()) >= 2}
    audio = audio_encoder(profile, ffmpeg, video)
    missing = {profile.video_encoder, audio} - names - {"copy"}
    if missing:
        raise CommandError(f"FFmpeg 缺少编码器 {', '.join(sorted(missing))}", [ffmpeg], None)


def burn_command(ffmpeg, video, subtitle_filter, output):
    profile = PROFILES[output.suffix.lower()]
    audio = audio_encoder(profile, ffmpeg, video)
    audio_options = ("-b:a", "192k", "-ar:a", "48000", "-ac:a", "2") if audio == "aac" else ()
    check_cancelled()
    return [ffmpeg, "-nostdin", "-hide_banner", "-y", "-copyts", "-start_at_zero",
            "-i", str(video), "-map", "0:V:0", "-map", "0:a:0?",
            "-vf", f"pad=ceil(iw/2)*2:ceil(ih/2)*2,{subtitle_filter}", "-pix_fmt", "yuv420p",
            "-c:v", profile.video_encoder, *profile.options, "-c:a", audio, *audio_options, str(output)]
