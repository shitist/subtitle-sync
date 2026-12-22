"""One explicit runtime file list shared by build, verification and smoke tests."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

VERSION = "0.4.1"
MANIFEST = "backend-manifest.json"
BACKEND_FILES = (
    "subtitle_sync.py", "asr_models.py", "speech_catalog.py", "speech_subtitles.py",
    "mv_whisperx.py", "subtitle_style.py", "subtitle_media.py", "subtitle_delivery.py",
    "review_project.py", "runtime_doctor.py", "alignment_cache.py", "backend_manifest.py",
    "requirements-align.txt", "requirements-speech.txt",
    "assets/fonts/noto-cjk/NotoSansCJK-Regular.ttc", "assets/fonts/noto-cjk/NotoSansCJK-Bold.ttc",
    "assets/fonts/FONT-NOTICE.txt", "assets/fonts/OFL.txt",
    "assets/WHISPERX_LICENSE.txt", "THIRD_PARTY_NOTICES.md", "LICENSE",
    *(f"lyric_alignment/{name}.py" for name in (
        "__init__", "backend", "core", "kanjidic2", "numbers", "onset_levels", "resources",
        "workflow", "path_search", "overlap_onsets", "phrase_search", "inference_cache", "endpoint_search",
    )),
)


def manifest(root):
    files = {}
    for name in BACKEND_FILES:
        path = Path(root) / name
        if not path.is_file():
            raise ValueError(f"后端缺少文件：{name}")
        files[name] = sha256(path.read_bytes()).hexdigest()
    return {"version": VERSION, "files": files}


def verify_bundle(directory):
    root = Path(directory)
    try:
        expected = json.loads((root / MANIFEST).read_text(encoding="utf8"))
        if not isinstance(expected, dict) or expected.get("version") != VERSION:
            raise ValueError(f"外部后端版本不匹配，需要 {VERSION}")
        actual = manifest(root)
        if expected != actual:
            raise ValueError("外部后端清单与文件内容不一致")
    except OSError as error:
        raise ValueError(f"无法读取外部后端文件：{error}") from error
