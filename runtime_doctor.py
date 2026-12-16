"""Run import and FFmpeg checks in the actual worker interpreter, without downloads."""
from __future__ import annotations

import importlib
from importlib.metadata import version
import platform
import subprocess
import sys
import tempfile
from pathlib import Path


def diagnose(route):
    from subtitle_sync import _get_ffmpeg_path
    from backend_manifest import VERSION
    from alignment_cache import root
    messages = [f"SubtitleSync {VERSION} · {route}", f"Python {platform.python_version()} · {sys.executable}"]
    failures = []

    def probe(name, action):
        try:
            output = action()
            messages.append(f"✓ {name}  {output or ''}".rstrip())
        except Exception as error:
            failures.append(name)
            messages.append(f"× {name}  {error}")

    def media():
        cmd = _get_ffmpeg_path()
        def output(option):
            return subprocess.run([cmd, "-hide_banner", option], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, encoding="utf8", errors="replace", check=True, timeout=20).stdout
        filters, encoders = output("-filters"), output("-encoders")
        for name, listing in [("subtitles", filters), ("libx264", encoders), ("aac", encoders)]:
            if not any(line.split()[1:2] == [name] for line in listing.splitlines()):
                raise ValueError(f"缺少 {name}")
        return f"{cmd} · subtitles / libx264 / AAC"

    def storage():
        directory = root()
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=directory):
            pass
        return str(directory)

    def check_module(name, api, requirement):
        mod = importlib.import_module(name)
        value = version(name)
        if requirement and not value.startswith(requirement):
            raise ValueError(f"当前 {value}，需要 {requirement}")
        for attr in api:
            getattr(mod, attr)
        return value

    probe("FFmpeg", media)
    probe("缓存可写", storage)
    modules = [("torch", ["load"], None), ("soundfile", ["read"], None)]
    if route == "align":
        from lyric_alignment.backend import check_runtime
        from lyric_alignment.resources import cache_root, UNIDIC_VERSION, TIFA_COMMIT, _unidic_ready
        modules += [("g2pflow", ["G2PPipelineConfig", "build_converter_from_config"], "0.4.0"),
                    ("transformers", ["Wav2Vec2ForCTC"], "5.22.1"), ("demucs", [], None)]
        probe("歌词对齐依赖", check_runtime)
        def dictionary():
            import fugashi
            import unidic
            for path in (Path(unidic.DICDIR), cache_root() / "dictionaries" / UNIDIC_VERSION):
                if _unidic_ready(path):
                    tagger = fugashi.Tagger(f'-r "{path / "mecabrc"}" -d "{path}"')
                    if not tagger("目一杯"):
                        raise ValueError("词典未返回分词结果")
                    return str(path)
            return "尚未安装，首次使用时下载"
        probe("UniDic", dictionary)
        source = cache_root() / f"source-{TIFA_COMMIT}"
        required = [source / "inference/backend.py", cache_root() / "TIFA-1.0/model.pt"]
        messages.append("TIFA  " + ("本地已安装" if all(p.is_file() for p in required) else "资源未齐，首次使用时下载"))
    else:
        modules += [("whisperx", ["align", "load_align_model"], "3.8.6"),
                    ("faster_whisper", ["WhisperModel"], None), ("torchaudio", [], None),
                    ("transformers", [], "4.")]
        if route == "whisperx":
            modules += [("rapidfuzz", [], None), ("demucs", [], None)]
    for name, api, expected in modules:
        probe(name, lambda: check_module(name, api, expected))
    return {"ok": not failures, "text": "\n".join(messages), "failures": failures}
