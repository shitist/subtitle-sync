#!/usr/bin/env python3
"""Subtitle Sync 的 PySide6 桌面界面。"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
from concurrent.futures import CancelledError
import managed_runtime
import time
from datetime import datetime
from pathlib import Path
from asr_models import LYRIC_MODEL
from subtitle_style import DEFAULT_FONT, FONT_PRESETS
from speech_catalog import ALIGN_MODELS, LANGUAGE_CODES, LANGUAGE_NAMES
from subtitle_delivery import EVENT_PREFIX, plan_output

from PySide6.QtCore import QObject, QSettings, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QDragEnterEvent, QDropEvent, QFont, QFontDatabase, QIcon, QPalette
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QStyleFactory,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices, QActionGroup
from PySide6.QtWidgets import QHeaderView, QTreeWidget, QTreeWidgetItem, QSizePolicy
from studio_ui import (THEMES, ClearPathButton, MenuButton, Poster, Switch, Selector,
                       OutputSwitch, SubtitleSize, decorate, icon, style)
from subtitle_delivery import batch_plans
from subtitle_review_gui import DetailsDialog, ReviewDialog
from backend_manifest import VERSION


if sys.platform == "win32":
    for stream in (sys.stdout, sys.stderr):
        if stream is not None:
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


FROZEN = getattr(sys, "frozen", False)
if FROZEN:
    EXE_DIR = Path(sys.executable).parent
    APP_DIR = Path(getattr(sys, "_MEIPASS", EXE_DIR))
else:
    EXE_DIR = Path(__file__).parent
    APP_DIR = Path(__file__).parent

SYNC_SCRIPT = APP_DIR / "subtitle_sync.py"
LOG_DIR = EXE_DIR / "logs" if getattr(sys, "frozen", False) else APP_DIR / "logs"
LATEST_LOG = LOG_DIR / "latest.log"
LATEST_DIAGNOSTIC = LOG_DIR / "latest.json"

PYTHON_MODULES = (
    "faster_whisper",
    "demucs",
    "rapidfuzz",
    "rapidocr",
    "onnxruntime",
    "imageio_ffmpeg",
    "torch",
    "transformers",
    "librosa",
    "safetensors",
    "g2pflow", "fugashi", "unidic", "numba", "scipy", "soundfile",
    "omegaconf", "pydantic", "einops", "loguru", "num2words",
    "whisperx", "torchaudio", "pandas", "nltk",
)

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".avi", ".mov", ".flv", ".webm", ".m4v"}
LYRIC_EXTENSIONS = {".txt", ".lrc"}
STAGE_PROGRESS = {
    5: {1: 5, 2: 15, 3: 65, 4: 90, 5: 95},
    7: {1: 5, 2: 14, 3: 24, 4: 38, 5: 78, 6: 88, 7: 95},
    8: {1: 5, 2: 14, 3: 24, 4: 38, 5: 48, 6: 55, 7: 88, 8: 95},
}
MODEL_OPTIONS = (
    {
        "id": LYRIC_MODEL,
        "label": "MMS + TIFA 声学对齐（推荐）",
        "description": "",
    },
    {
        "id": "large-v3",
        "label": "Large v3 — 日语歌曲、复杂音频",
        "description": "WhisperX 路线：识别后用日文原词声学对齐，再映射中文字幕。精度优先。",
    },
    {
        "id": "large-v3-turbo",
        "label": "Large v3 Turbo — 访谈、解说、一般视频",
        "description": "WhisperX 路线：识别后用日文原词声学对齐。处理速度更快。",
    },
    {
        "id": "medium",
        "label": "Medium — 清晰语音、低配置",
        "description": "WhisperX 路线：识别后用日文原词声学对齐。速度与精度折中。",
    },
    {
        "id": "small",
        "label": "Small — 快速草稿、CPU",
        "description": "WhisperX 路线：识别后用日文原词声学对齐。识别模型较小。",
    },
)

class _MessageBoxAdapter:
    """保留简洁的调用接口，也方便无界面测试替换。"""

    @staticmethod
    def showinfo(title: str, text: str) -> None:
        QMessageBox.information(None, title, text)

    @staticmethod
    def showwarning(title: str, text: str) -> None:
        QMessageBox.warning(None, title, text)

    @staticmethod
    def showerror(title: str, text: str) -> None:
        QMessageBox.critical(None, title, text)


messagebox = _MessageBoxAdapter()


def _required_modules(config: dict) -> set[str]:
    if config.get("task") == "speech":
        return {"whisperx", "faster_whisper", "torch", "torchaudio", "transformers",
                "pandas", "nltk", "soundfile", "imageio_ffmpeg"}
    if config.get("model") == LYRIC_MODEL:
        required = {
            "torch", "transformers", "g2pflow", "fugashi", "unidic", "numba",
            "librosa", "soundfile", "scipy", "omegaconf", "pydantic", "einops",
            "loguru", "onnxruntime", "safetensors", "imageio_ffmpeg", "num2words",
        }
        if config["audio_source"] == "vocals":
            required.add("demucs")
        return required
    required = {"whisperx", "faster_whisper", "torch", "torchaudio", "transformers",
                "pandas", "nltk", "soundfile", "rapidfuzz", "imageio_ffmpeg"}
    if config["audio_source"] == "vocals":
        required.add("demucs")
    if config.get("ocr_assist"):
        required.update({"rapidocr", "onnxruntime"})
    return required


def _creation_flags() -> int:
    return subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0


def _default_output(video: Path) -> Path:
    return plan_output(video).video


def _review_report_path(config: dict) -> Path:
    plan = plan_output(config["video"], config["output"], no_burn=True)
    return plan.current_report(config["video"])


def _trim_task_logs(directory, retry=None):
    """Group by completed task, leaving live tasks, latest.* and unrelated files alone."""
    if not directory.is_dir() or directory.is_symlink() or directory.resolve() != directory.absolute():
        return
    completed = []
    for path in directory.glob("run-*.json"):
        if path.is_symlink() or not re.fullmatch(r"run-\d{8}-\d{6}(?:-\d{6})?", path.stem):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        if (isinstance(data, dict) and data.get("run_id") == path.stem[4:]
                and data.get("finished_at") and data.get("status") not in (None, "starting", "running")):
            completed.append(path)
    for path in sorted(completed, reverse=True)[10:]:
        for suffix in (".log", ".options.json", ".result.json", ".retry.json", ".cancel", ".json"):
            part = path.with_suffix(suffix)
            if part != retry and not part.is_symlink():
                part.unlink(missing_ok=True)


def _backend_script() -> tuple[Path, str]:
    external = os.environ.get("SUBTITLE_SYNC_BACKEND", "").strip()
    if not FROZEN or not external:
        return SYNC_SCRIPT, "内置后端" if FROZEN else "项目后端"
    from backend_manifest import verify_bundle

    directory = Path(external).expanduser().resolve()
    verify_bundle(directory)
    return directory / "subtitle_sync.py", "外部后端"


def _candidate_pythons(include_align: bool = False, include_speech: bool = False) -> list[tuple[str, str, int]]:
    """列出候选解释器；返回 (路径, 来源, 优先级)。"""
    candidates: list[tuple[str, str, int]] = []
    override = os.environ.get("SUBTITLE_SYNC_PYTHON", "").strip()
    if override:
        candidates.append((override, "SUBTITLE_SYNC_PYTHON", 100))

    if include_align or include_speech:
        route = "align" if include_align else "speech"
        candidates.append((str(managed_runtime.environment(route) / "Scripts" / "python.exe"), "自动安装环境", 95))
    external = os.environ.get("SUBTITLE_SYNC_BACKEND", "").strip() if FROZEN else ""
    project_roots = [APP_DIR, EXE_DIR]
    if external:
        project_roots.insert(0, Path(external).expanduser().resolve())
    project_roots = list(dict.fromkeys(project_roots))
    if EXE_DIR.name.lower() in {"release", "dist"}:
        project_roots.append(EXE_DIR.parent)
    for root in project_roots:
        if include_speech:
            executable = root / ".venv-whisperx" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
            candidates.append((str(executable), "视频字幕专用环境", 97))
        if include_align:
            align_executable = root / ".venv-align" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
            candidates.append((str(align_executable), "歌词对齐专用环境", 96))
        executable = (
            root / ".venv" / "Scripts" / "python.exe"
            if sys.platform == "win32"
            else root / ".venv" / "bin" / "python"
        )
        candidates.append((str(executable), "项目 .venv", 90))

    if not getattr(sys, "frozen", False):
        candidates.append((sys.executable, "当前 Python", 80))

    for name in ("python", "python3"):
        found = shutil.which(name)
        if found:
            candidates.append((found, f"PATH:{name}", 0))

    launcher = shutil.which("py") if sys.platform == "win32" else None
    if launcher:
        try:
            result = subprocess.run(
                [launcher, "-0p"],
                capture_output=True,
                text=True,
                timeout=8,
                creationflags=_creation_flags(),
            )
            for line in result.stdout.splitlines():
                match = re.search(r"([A-Za-z]:\\.*python\.exe)\s*$", line, re.IGNORECASE)
                if match:
                    candidates.append((match.group(1), "Python Launcher", 10))
        except Exception:
            pass

    deduplicated: list[tuple[str, str, int]] = []
    seen: set[str] = set()
    for raw_path, source, priority in candidates:
        path = Path(raw_path).expanduser()
        if not path.is_file():
            continue
        key = str(path.resolve()).casefold()
        if "windowsapps" in key or key in seen:
            continue
        seen.add(key)
        deduplicated.append((str(path.resolve()), source, priority))
    return deduplicated


def _probe_python(path: str, source: str, priority: int) -> dict:
    """在独立子进程中检查版本与本工具所需模块。"""
    code = f"""
import importlib.util, importlib.metadata, json, sys
names = {list(PYTHON_MODULES)!r}
modules = {{name: bool(importlib.util.find_spec(name)) for name in names}}
versions = {{}}
for name in ("transformers", "whisperx", "g2pflow"):
    if modules.get(name):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
print(json.dumps({{'version': list(sys.version_info[:3]), 'modules': modules, 'versions': versions}}))
"""
    record = {
        "path": path,
        "source": source,
        "priority": priority,
        "version": None,
        "modules": {name: False for name in PYTHON_MODULES},
        "error": None,
    }
    try:
        result = subprocess.run(
            [path, "-c", code],
            capture_output=True,
            text=True,
            timeout=8,
            creationflags=_creation_flags(),
        )
        if result.returncode != 0:
            record["error"] = (result.stderr or result.stdout).strip()[-500:]
            return record
        payload = json.loads(result.stdout.strip().splitlines()[-1])
        record["version"] = payload["version"]
        record["modules"] = payload["modules"]
        record["versions"] = payload["versions"]
    except Exception as error:
        record["error"] = str(error)
    return record


def _choose_python(probes: list[dict], required_modules: set[str]) -> dict | None:
    """选择满足必需模块且附加能力最完整的解释器。"""
    usable = []
    for probe in probes:
        version = probe.get("version") or [0, 0, 0]
        modules = probe.get("modules", {})
        if tuple(version[:2]) < (3, 10):
            continue
        if not all(modules.get(module, False) for module in required_modules):
            continue
        versions = probe.get("versions", {})
        if "g2pflow" in required_modules and versions and (
                versions.get("g2pflow") != "0.4.0" or
                ("transformers" in required_modules and versions.get("transformers") != "5.22.1")):
            continue
        if "whisperx" in required_modules and versions and (
                versions.get("whisperx") != "3.8.6" or not versions.get("transformers", "").startswith("4.")):
            continue
        optional_score = sum(bool(modules.get(module)) for module in PYTHON_MODULES)
        usable.append((probe.get("priority", 0), optional_score, tuple(version), probe))
    return max(usable, default=None, key=lambda item: item[:3])[3] if usable else None


def _requirements_path(align: bool = False, speech: bool = False) -> Path:
    filename = "requirements-speech.txt" if speech else "requirements-align.txt" if align else "requirements.txt"
    candidates = [APP_DIR / filename, EXE_DIR.parent / filename]
    if hasattr(sys, "_MEIPASS"):
        candidates.append(Path(sys._MEIPASS) / filename)
    return next((path for path in candidates if path.exists()), candidates[0])


def _find_python(required_modules: set[str]) -> tuple[dict, list[dict]]:
    """探测所有 Python，选择具备当前处理模式依赖的解释器。"""
    probes = [
        _probe_python(path, source, priority)
        for path, source, priority in _candidate_pythons(
            include_align="g2pflow" in required_modules,
            include_speech="whisperx" in required_modules,
        )
    ]
    selected = _choose_python(probes, required_modules)
    if selected:
        return selected, probes

    checked = []
    for probe in probes:
        missing = [
            module
            for module in sorted(required_modules)
            if not probe.get("modules", {}).get(module, False)
        ]
        version = ".".join(map(str, probe.get("version") or [])) or "不可用"
        checked.append(
            f"- {probe['path']}（Python {version}，缺少: {', '.join(missing) or '无'}）"
        )
    requirements = _requirements_path(align="g2pflow" in required_modules, speech="whisperx" in required_modules)
    best_path = probes[0]["path"] if probes else "python"
    raise RuntimeError(
        "没有找到可用的 Python 环境。\n\n"
        + ("已检查：\n" + "\n".join(checked) + "\n\n" if checked else "")
        + "安装所需组件：\n"
        + f'"{best_path}" -X utf8 -m pip install -r "{requirements}"'
    )


def _find_alignment_python() -> tuple[dict, list[dict]]:
    candidates = _candidate_pythons(include_align=True)
    if not candidates:
        raise RuntimeError(f"未找到歌词对齐环境。安装组件：{_requirements_path(align=True)}")
    probes = [_probe_python(path, source, priority) for path, source, priority in candidates]
    selected = _choose_python(probes, {"g2pflow", "fugashi", "unidic", "num2words"})
    if not selected:
        checked = "\n".join(probe["path"] for probe in probes)
        raise RuntimeError(f"歌词对齐专用环境缺少读音组件。\n{checked}\n{_requirements_path(align=True)}")
    return selected, probes


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    os.replace(temporary, path)


def _event_from_line(line: str) -> dict | None:
    if not line.startswith(EVENT_PREFIX):
        return None
    try:
        payload = json.loads(line[len(EVENT_PREFIX):])
    except ValueError:
        return None
    return payload if isinstance(payload, dict) else None


def _item_details(items: list[dict]) -> str:
    labels = {"success": "成功", "draft": "草稿", "failed": "失败", "skipped": "跳过", "cancelled": "取消"}
    lines = []
    for item in items:
        lines.append(f"{labels.get(item.get('status'), item.get('status', ''))} · {item.get('input', '')}")
        details = " · ".join(str(value) for value in (item.get("stage"), item.get("message")) if value)
        if details:
            lines.append(f"  {details}")
        for output in item.get("outputs", {}).values():
            if output:
                lines.append(f"  {output}")
        if item.get("error_log"):
            lines.append(f"  日志 {item['error_log']}")
    return "\n".join(lines)


def _validated_item(item: dict, no_burn: bool) -> dict:
    if item.get("status") not in {"success", "draft"}:
        return item
    outputs = item.get("outputs", {})
    expected = ("srt", "report") if no_burn or item["status"] == "draft" else ("srt", "report", "video")
    missing = [kind for kind in expected if not outputs.get(kind) or not Path(outputs[kind]).is_file()]
    if missing:
        return dict(item, status="failed", message=f"缺少成果文件：{'、'.join(missing)}")
    return item


def _summarize_result(items: list[dict], exit_code: int, *, cancelled: bool, strict: bool, batch: bool):
    counts = {status: sum(item.get("status") == status for item in items)
              for status in ("success", "draft", "failed", "skipped", "cancelled")}
    summary = " · ".join(f"{label} {counts[key]}" for key, label in
                         (("success", "成功"), ("draft", "草稿"), ("failed", "失败"),
                          ("skipped", "跳过"), ("cancelled", "取消")) if counts[key])
    if counts["cancelled"] or exit_code == 130 or cancelled:
        return "cancelled", summary or "已取消", "warning"
    if counts["failed"] or counts["skipped"]:
        if counts["success"] or counts["draft"]:
            return "partial", summary, "warning"
        return "failed", summary, "error"
    if exit_code == 2 or counts["draft"]:
        return "draft", summary or "已生成草稿", "warning"
    if exit_code != 0 or (strict and not items):
        return "failed", "没有可处理的视频" if batch and not items and exit_code == 1 else "处理失败", "error"
    return "completed", summary if batch and summary else "处理完成", "success"


def classify_dropped_paths(paths: list[str]) -> dict[str, str]:
    """从拖入的路径中找出第一个视频、歌词和目录。"""
    result: dict[str, str] = {}
    for raw_path in paths:
        path = Path(raw_path)
        if path.is_dir() and "directory" not in result:
            result["directory"] = str(path)
        elif path.suffix.casefold() in VIDEO_EXTENSIONS and "video" not in result:
            result["video"] = str(path)
        elif path.suffix.casefold() in LYRIC_EXTENSIONS and "lyrics" not in result:
            result["lyrics"] = str(path)
    return result


def parse_runtime_line(raw_line: str) -> dict | None:
    """把后端的详细输出压缩成界面需要的阶段和简短记录。"""
    line = raw_line.strip()
    if not line or not line.strip("─═-"):
        return None

    stage_match = re.match(r"^\[(\d+)/(\d+)\]\s*(.+?)(?:\.\.\.)?$", line)
    if stage_match:
        stage = int(stage_match.group(1))
        total = int(stage_match.group(2))
        return {
            "kind": "stage",
            "stage": stage,
            "total": total,
            "progress": STAGE_PROGRESS.get(total, {}).get(
                stage,
                round(stage / max(total, 1) * 95),
            ),
            "message": stage_match.group(3).strip(),
        }

    ocr_progress = re.match(r"^OCR 扫描进度:\s*(\d+)/(\d+)$", line)
    if ocr_progress:
        current = int(ocr_progress.group(1))
        total = max(1, int(ocr_progress.group(2)))
        return {
            "kind": "ocr_progress",
            "count": current,
            "total": total,
            "progress": 55 + round(current / total * 30),
        }

    lyric_progress = re.match(r"^歌词对齐进度:\s*(\S+)\s+(\d+)/(\d+)$", line)
    if lyric_progress:
        phase, current, total = lyric_progress.groups()
        low, high = (38, 59) if phase == "整曲定位" else (59, 62) if phase == "数字读音" else (62, 77)
        return {
            "kind": "lyric_progress", "phase": phase, "count": int(current), "total": int(total),
            "progress": low + round(int(current) / max(1, int(total)) * (high - low)),
        }

    speech_progress = re.match(r"^视频字幕进度:\s*(\S+)\s+(\d+)/(\d+)$", line)
    if speech_progress:
        phase, current, total = speech_progress.groups()
        low, high = (15, 64) if phase == "识别语音" else (65, 89)
        return {"kind": "speech_progress", "phase": phase, "count": int(current), "total": int(total),
                "progress": low + round(int(current) / max(1, int(total)) * (high - low))}

    mv_progress = re.match(r"^MV 对齐进度:\s*(\d+)/(\d+)$", line)
    if mv_progress:
        current, total = map(int, mv_progress.groups())
        return {"kind": "lyric_progress", "phase": "WhisperX 歌词对齐", "count": current, "total": total,
                "progress": 50 + round(current / max(1, total) * 27)}

    segment_match = re.match(r"^\[(\d{3})\]\s+\d+(?:\.\d+)?s\s*[→-]", line)
    if segment_match:
        return {"kind": "recognition", "count": int(segment_match.group(1))}

    if line.startswith("仍在处理") or "已运行" in line and line.startswith("⏳"):
        return None
    if line.startswith(("运行时间:", "Python:", "Python 来源:", "命令:")):
        return None

    replacements = {
        "▶": "",
        "✅": "",
        "❌": "错误：",
        "⚠️": "注意：",
        "♻️": "",
        "📄": "",
        "📊": "",
        "📁": "",
        "💡": "说明：",
        "⏳": "",
    }
    cleaned = line
    for source, target in replacements.items():
        cleaned = cleaned.replace(source, target)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if re.match(r"^第\s*[\d, ]+\s*行：", cleaned):
        return {"kind": "log", "message": cleaned}

    if cleaned.startswith("处理:"):
        return {"kind": "log", "message": "文件：" + cleaned.removeprefix("处理:").strip()}
    if cleaned.startswith("[") and "words:" in cleaned:
        return None

    useful_prefixes = (
        "检测到",
        "对齐模型:",
        "复用视频字幕缓存",
        "复用 WhisperX 歌词对齐缓存",
        "WhisperX 歌词对齐:",
        "复用 Whisper",
        "复用转录",
        "已有转录",
        "转录缓存",
        "正在加载歌词对齐模型",
        "下载对齐资源:",
        "歌词对齐完成:",
        "字幕生成：",
        "复用歌词对齐缓存",
        "复用整曲声学定位缓存",
        "精对齐窗口",
        "复用 OCR",
        "已有 Whisper",
        "Whisper 识别完成",
        "Whisper 转录缓存",
        "正在加载 Whisper 模型:",
        "使用设备:",
        "文本锚点:",
        "英文锚点",
        "OCR 画面锚点:",
        "OCR 修正明显错位边界:",
        "OCR 可靠锚点不足",
        "OCR 扫描缓存",
        "OCR 辅助覆盖率:",
        "对轴模式:",
        "SRT 文件",
        "对轴报告",
        "文本匹配覆盖率:",
        "英文锚点覆盖率:",
        "完成",
        "对轴完成",
        "字幕烧入完成",
        "错误：",
        "注意：",
    )
    useful_error_fragments = (
        "No module named",
        "ModuleNotFoundError",
        "FileNotFoundError",
        "CUDA out of memory",
        "memory allocation",
        "RuntimeError:",
        "ValueError:",
        "ImportError:",
    )
    if cleaned.startswith(useful_prefixes) or any(
        fragment in cleaned for fragment in useful_error_fragments
    ):
        return {"kind": "log", "message": cleaned}
    return None


def _build_processing_command(python_exe: str, config: dict) -> list[str]:
    """根据界面中有限的选项构建核心脚本命令。"""
    command = [python_exe, "-X", "utf8", "-u", str(config.get("backend_script", SYNC_SCRIPT))]
    speech = config.get("task") == "speech"
    if speech:
        command += ["--task", "speech", "--language", config.get("language", "auto")]
    if config["mode"] == "single":
        command += ["--video", config["video"]]
        if not speech:
            command += ["--lyrics", config["lyrics"]]
        if config.get("output"):
            command += ["--output", config["output"]]
    else:
        command += ["--batch", "--video-dir", config["video_dir"]]
        if not speech:
            command += ["--lyrics-dir", config["lyrics_dir"]]
        if config.get("output_dir"):
            command += ["--output-dir", config["output_dir"]]

    command += [
        "--audio-source",
        "original" if speech else config["audio_source"],
        "--model",
        config["model"],
    ]
    if config.get("no_vad") and config["model"] != LYRIC_MODEL:
        command.append("--no-vad")
    if config.get("no_burn"):
        command.append("--no-burn")
    else:
        font = config.get("subtitle_font", DEFAULT_FONT)
        command += ["--subtitle-font", font, "--subtitle-size",
                    str(config.get("subtitle_size", FONT_PRESETS[font]["size"]))]
    if config.get("refresh"):
        command.append("--refresh-transcript")
    if config.get("ocr_assist") and config["model"] != LYRIC_MODEL and not speech:
        command.append("--ocr-assist")
        if config.get("refresh"):
            command.append("--refresh-ocr")
    if config.get("project_options_path"):
        command += ["--project-options", str(config["project_options_path"])]
    for key, flag in (("cancel_file", "--cancel-file"), ("retry_results", "--retry-results"),
                      ("job_results", "--job-results")):
        if config.get(key):
            command += [flag, str(config[key])]
    return command


class PathLineEdit(QLineEdit):
    pathDropped = Signal(str)

    def __init__(self, *, directories: bool = False, parent: QWidget | None = None):
        super().__init__(parent)
        self.directories = directories
        self.setAcceptDrops(True)
        self.clear_path = ClearPathButton(self)
        self.setTextMargins(0, 0, 22, 0)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.clear_path.setGeometry(self.width()-32, 0, 30, self.height())

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        local_paths = [url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()]
        if len(local_paths) > 1 and not self.directories and hasattr(self.window(), "_on_files_dropped"):
            self.window()._on_files_dropped(local_paths)
            event.acceptProposedAction()
            return
        path = next(
            (
                value
                for value in local_paths
                if Path(value).is_dir() == self.directories
            ),
            "",
        )
        if path:
            self.setText(path)
            self.pathDropped.emit(path)
            event.acceptProposedAction()
        else:
            super().dropEvent(event)


class AppSignals(QObject):
    installRequested = Signal(object)  # Keep the shared response; Signal(dict) copies it.
    output = Signal(str)
    status = Signal(str, str)
    message = Signal(str, str, str)
    runningChanged = Signal(bool)
    result = Signal(dict)


class App(QMainWindow):
    def __init__(self, *, settings=None):
        super().__init__()
        self.setWindowTitle(f"Subtitle Sync {VERSION}")
        self.setMinimumSize(720, 560)
        self.resize(1060, 682)

        self.running = False
        self._cancel_requested = threading.Event()
        self._process_lock = threading.Lock()
        self._process = None
        self._cancel_path = None
        self._close_when_finished = False
        self._active_result_callback = None
        self._review_window = None
        self._review_result_key = None
        self._last_batch_config = None
        self._last_batch_results = None
        self._started_monotonic = 0.0
        self._phase_names = []
        self._stage_file = None
        self._theme_mode = "system"
        self._colors = THEMES["light"]
        self._settings = settings if settings is not None else QSettings("SubtitleSync", "SubtitleSync")
        self._active_task = None
        self._task_states = {}
        self._signals = AppSignals()
        self._signals.output.connect(self._receive_process_output)
        self._signals.status.connect(self._apply_status)
        self._signals.message.connect(self._display_message)
        self._signals.runningChanged.connect(self._apply_running_state)
        self._signals.result.connect(self._receive_result)
        self._signals.installRequested.connect(self._confirm_install)

        self._build_ui()
        saved_task = self._settings.value("processing/task", "lyrics")
        self.task_combo.setCurrentIndex(max(0, self.task_combo.findData(saved_task)))
        self._task_changed()

        self._elapsed_timer = QTimer(self)
        self._elapsed_timer.setInterval(1000)
        self._elapsed_timer.timeout.connect(self._update_elapsed)

        saved_theme = self._settings.value("appearance/theme", "system")
        self._theme_mode = saved_theme if saved_theme in self.theme_actions else "system"
        self.theme_actions[self._theme_mode].setChecked(True)
        self._apply_theme()

        hints = QApplication.styleHints()
        if hasattr(hints, "colorSchemeChanged"):
            hints.colorSchemeChanged.connect(self._on_system_theme_changed)

    def _build_ui(self) -> None:
        central = QWidget()
        central.setObjectName("central")
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        header = QFrame()
        header.setObjectName("header")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(24, 15, 24, 14)
        header_layout.setSpacing(16)

        logo = QLabel()
        logo.setPixmap(icon("wave", "#8975fa", 30).pixmap(30, 30))
        header_layout.addWidget(logo)
        header_layout.addWidget(QLabel("Subtitle Sync", objectName="appTitle"))
        header_layout.addWidget(QLabel(f"v{VERSION}", objectName="badge"))
        header_layout.addStretch()
        self.task_combo = Switch(("MV 歌词打轴", "lyrics"), ("视频自动字幕", "speech"))
        header_layout.addWidget(self.task_combo)
        header_layout.addStretch()
        self.tools_btn = MenuButton("设置", objectName="quietButton")
        decorate(self.tools_btn, "sliders")
        tools = QMenu(self.tools_btn)
        themes = tools.addMenu("外观")
        group = QActionGroup(themes)
        self.theme_actions = {}
        for label, key in (("跟随系统", "system"), ("浅色", "light"), ("深色", "dark")):
            action = themes.addAction(label)
            action.setCheckable(True)
            group.addAction(action)
            action.triggered.connect(lambda checked=False, mode=key: self._on_theme_selected(mode))
            self.theme_actions[key] = action
        self.report_action = tools.addAction("打开当前对齐报告", self._open_report)
        self.doctor_action = tools.addAction("检查当前环境", self._show_environment)
        self.cache_action = tools.addAction("管理缓存", self._show_cache)
        self.results_action = tools.addAction("查看本次结果", self._show_task_results)
        self.results_action.setEnabled(False)
        self.retry_action = tools.addAction("仅重试失败项", self._retry_failed)
        self.retry_action.setEnabled(False)
        tools.addSeparator()
        self.experimental_action = tools.addAction("启用实验对齐")
        self.experimental_action.setCheckable(True)
        self.experimental_action.setToolTip("额外计算重复段候选，试听后可手动采用。句首和句尾的独立判断默认启用。")
        self.allow_partial_action = tools.addAction("允许缺行时烧录草稿")
        self.allow_partial_action.setCheckable(True)
        self.tools_btn.setMenu(tools)
        header_layout.addWidget(self.tools_btn)
        root.addWidget(header)

        self.review_btn = QPushButton("歌词校对", objectName="toolbarAction")
        workspace = QHBoxLayout()
        workspace.setContentsMargins(22, 16, 22, 16)
        workspace.setSpacing(22)
        root.addLayout(workspace, 1)
        self.mode_tabs = QTabWidget()
        self.mode_tabs.tabBar().setDrawBase(False)
        self.mode_tabs.addTab(self._build_single_page(), "单文件")
        self.mode_tabs.addTab(self._build_batch_page(), "批量处理")
        self.mode_tabs.currentChanged.connect(self._update_project_controls)
        workspace.addWidget(self.mode_tabs, 5)
        scroll = QScrollArea()
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(self._build_options_card())
        scroll.setMinimumWidth(320)
        scroll.setMaximumWidth(414)
        workspace.addWidget(scroll, 3)
        self.log_panel = self._build_log_panel()
        self.log_panel.setFixedHeight(142)
        self.log_panel.hide()
        root.addWidget(self.log_panel)
        footer = QFrame()
        footer.setObjectName("footer")
        footer_layout = QVBoxLayout(footer)
        footer_layout.setContentsMargins(24, 11, 24, 13)
        footer_layout.setSpacing(8)

        self.stages = QLabel(objectName="mutedLabel")
        self.stages.hide()
        footer_layout.addWidget(self.stages)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(4)
        self.progress_bar.hide()
        footer_layout.addWidget(self.progress_bar)
        action_row = QHBoxLayout()
        self.status_label = QLabel("准备就绪", objectName="statusLabel")
        self.status_label.setProperty("kind", "idle")
        self.status_label.setWordWrap(True)
        self.status_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.elapsed_label = QLabel(objectName="mutedLabel")
        action_row.addWidget(self.status_label, 1)
        action_row.addWidget(self.elapsed_label)
        self.open_output = QPushButton("打开视频", objectName="toolbarAction")
        self.open_folder = QPushButton("打开目录", objectName="quietButton")
        for button in (self.open_output, self.open_folder):
            button.hide()
            button.clicked.connect(lambda checked=False, btn=button:
                                   QDesktopServices.openUrl(QUrl.fromLocalFile(btn.property("path"))))
            action_row.addWidget(button)
        self.log_toggle = QPushButton("运行记录", objectName="quietButton", checkable=True)
        decorate(self.log_toggle, "logs")
        self.log_toggle.toggled.connect(self.log_panel.setVisible)
        action_row.addWidget(self.log_toggle)
        decorate(self.review_btn, "review")
        self.review_btn.clicked.connect(self._show_review)
        action_row.addWidget(self.review_btn)
        self.cancel_btn = QPushButton("取消任务")
        self.cancel_btn.clicked.connect(self._cancel)
        self.cancel_btn.hide()
        action_row.addWidget(self.cancel_btn)
        self.start_btn = QPushButton("开始处理")
        self.start_btn.setObjectName("primaryButton")
        decorate(self.start_btn, "play")
        self.start_btn.clicked.connect(self._start)
        action_row.addWidget(self.start_btn)
        footer_layout.addLayout(action_row)
        root.addWidget(footer)
        self.task_combo.currentChanged.connect(self._task_changed)
        for edit in (self.video_edit, self.lyrics_edit, self.output_edit):
            edit.textChanged.connect(self._clear_result)
        self.mode_tabs.currentChanged.connect(self._clear_result)
        self.task_combo.currentChanged.connect(self._clear_result)

    def _build_single_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 10, 0, 4)
        layout.setSpacing(11)

        self.poster = Poster()
        self.poster.browse.connect(self._browse_video)
        self.poster.dropped.connect(self._on_files_dropped)
        layout.addWidget(self.poster, 1)
        file_row = QHBoxLayout()
        file_row.setSpacing(11)
        card = QFrame()
        card.setObjectName("card")
        grid = QGridLayout(card)
        grid.setContentsMargins(0, 2, 0, 0)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(10)
        grid.setColumnStretch(1, 1)

        self.video_edit = PathLineEdit()
        self.video_edit.textChanged.connect(self.poster.set_path)
        self.video_edit.setPlaceholderText("选择或拖入视频文件")
        self.video_edit.pathDropped.connect(lambda value: self._on_video_selected(Path(value)))
        self.lyrics_edit = PathLineEdit()
        self.lyrics_edit.setPlaceholderText("选择或拖入 UTF-8 歌词文本")
        self.lyrics_edit.setToolTip("也支持带 BOM 的 UTF-16 文本。")
        self.output_edit = PathLineEdit()
        self.output_edit.setPlaceholderText("不填写时自动命名")

        self._add_path_row(grid, 0, "视频", self.video_edit, self._browse_video)
        self.lyrics_row = self._add_path_row(grid, 1, "歌词", self.lyrics_edit, self._browse_lyrics)
        self._add_path_row(grid, 2, "输出", self.output_edit, self._browse_output)
        file_row.addWidget(card, 3)
        layout.addLayout(file_row)
        return page

    def _build_batch_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 10, 0, 4)
        layout.setSpacing(11)

        card = QFrame()
        card.setObjectName("card")
        grid = QGridLayout(card)
        grid.setContentsMargins(0, 2, 0, 0)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(10)
        grid.setColumnStretch(1, 1)

        self.video_dir_edit = PathLineEdit(directories=True)
        self.video_dir_edit.setPlaceholderText("选择或拖入视频目录")
        self.lyrics_dir_edit = PathLineEdit(directories=True)
        self.lyrics_dir_edit.setPlaceholderText("选择或拖入 UTF-8 歌词文本目录")
        self.lyrics_dir_edit.setToolTip("也支持带 BOM 的 UTF-16 文本。")
        self.output_dir_edit = PathLineEdit(directories=True)
        self.output_dir_edit.setPlaceholderText(self.output_edit.placeholderText())

        self._add_path_row(grid, 0, "视频", self.video_dir_edit, lambda: self._browse_dir(self.video_dir_edit))
        self.lyrics_dir_row = self._add_path_row(grid, 1, "歌词", self.lyrics_dir_edit, lambda: self._browse_dir(self.lyrics_dir_edit))
        self._add_path_row(grid, 2, "输出", self.output_dir_edit, lambda: self._browse_dir(self.output_dir_edit))
        self.queue = QTreeWidget()
        self.queue.setHeaderLabels(["文件", "状态", "耗时"])
        self.queue.setRootIsDecorated(False)
        self.queue.header().setStretchLastSection(False)
        self.queue.header().setSectionResizeMode(0, QHeaderView.Stretch)
        self.queue.header().setSectionResizeMode(1, QHeaderView.Stretch)
        self.queue.header().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.queue_rows = {}
        self.queue_times = {}
        self.video_dir_edit.textChanged.connect(self._populate_queue)
        layout.addWidget(self.queue, 1)
        layout.addWidget(card)
        return page

    def _add_path_row(self, grid: QGridLayout, row: int, label: str, edit: QLineEdit, callback) -> tuple:
        label_widget = QLabel(label)
        label_widget.setObjectName("fieldLabel")
        label_widget.setMinimumWidth(36)
        button = QPushButton()
        button.setAccessibleName("选择"+label)
        button.setToolTip("选择"+label)
        button.setFixedWidth(40)
        decorate(button, "folder")
        button.clicked.connect(callback)
        grid.addWidget(label_widget, row, 0)
        grid.addWidget(edit, row, 1)
        grid.addWidget(button, row, 2)
        return label_widget, edit, button

    def _build_options_card(self) -> QWidget:
        card = QFrame()
        card.setObjectName("settings")
        grid = self.options_grid = QGridLayout(card)
        grid.setContentsMargins(19, 18, 19, 16)
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(10)

        heading = QLabel("处理设置")
        heading.setObjectName("sectionTitle")
        grid.addWidget(heading, 0, 0, 1, 2)

        model_label = self.model_field_label = QLabel("打轴方式")
        model_label.setObjectName("fieldLabel")
        self.model_combo = Selector()
        for index, option in enumerate(MODEL_OPTIONS):
            self.model_combo.addItem(option["label"], option["id"])
            self.model_combo.setItemData(
                index,
                option["description"],
                Qt.ItemDataRole.ToolTipRole,
            )
        self.model_description = QLabel()
        self.model_description.setObjectName("mutedLabel")
        self.model_description.setWordWrap(True)
        self.model_description.setContentsMargins(0, 0, 0, 10)
        self.model_combo.currentIndexChanged.connect(self._update_model_description)
        self._update_model_description()
        grid.addWidget(model_label, 1, 0, 1, 2)
        grid.addWidget(self.model_combo, 2, 0, 1, 2)
        grid.addWidget(self.model_description, 3, 0, 1, 2)
        source_label = self.source_field_label = QLabel("识别音源")
        source_label.setObjectName("fieldLabel")
        self.audio_source_combo = Selector()
        self.audio_source_combo.addItem("分离人声（较慢）", "vocals")
        self.audio_source_combo.addItem("原始音频（较快）", "original")
        self.audio_source_combo.setToolTip(
            "分离人声：提取人声后打轴。\n"
            "原始音频：使用视频中的混合音频打轴。"
        )
        # Keep a single group in the grid when switching between lyrics and speech.
        input_options = QVBoxLayout()
        input_options.setSpacing(8)
        input_options.addWidget(source_label)
        input_options.addWidget(self.audio_source_combo)
        grid.addLayout(input_options, 4, 0, 1, 2)

        self.no_burn_cb = OutputSwitch()
        self.refresh_cb = QCheckBox("重新识别")
        self.fresh_cb = QCheckBox("全新对齐")
        self.fresh_cb.setToolTip("从原始歌词重新计算，忽略旧时间、读音和缓存。成功后旧校对记录转入备份。")
        self.fresh_cb.toggled.connect(lambda on: on and self.refresh_cb.setChecked(False))
        self.refresh_cb.toggled.connect(lambda on: on and self.fresh_cb.setChecked(False))
        self.ocr_assist_cb = QCheckBox("画面歌词辅助")
        self.ocr_assist_cb.setToolTip(
            "识别画面歌词并校正字幕时间。"
        )
        self.no_vad_cb = QCheckBox("禁用 VAD")
        self.no_vad_cb.setToolTip("保留所有音频区间。")
        self.option_checks = QWidget()
        grid.addWidget(QLabel("输出格式", objectName="fieldLabel"), 6, 0, 1, 2)
        grid.addWidget(self.no_burn_cb, 7, 0, 1, 2)
        self.advanced = QPushButton("高级设置", objectName="quietButton", checkable=True)
        decorate(self.advanced, "arrow")
        grid.addWidget(self.advanced, 10, 0, 1, 2, Qt.AlignLeft)
        checks_layout = QHBoxLayout(self.option_checks)
        checks_layout.setContentsMargins(0, 0, 0, 0)
        for checkbox in (self.no_vad_cb, self.ocr_assist_cb, self.refresh_cb, self.fresh_cb):
            checks_layout.addWidget(checkbox)
        checks_layout.addStretch()
        self.option_checks.hide()
        self.advanced.toggled.connect(self.option_checks.setVisible)
        self.advanced.toggled.connect(lambda on: decorate(self.advanced, "down" if on else "arrow"))
        grid.addWidget(self.option_checks, 11, 0, 1, 2)
        grid.setRowStretch(12, 1)
        self.subtitle_font_combo = Selector()
        installed = set(QFontDatabase.families())
        for key, preset in FONT_PRESETS.items():
            if key != "yahei" or preset["family"] in installed:
                self.subtitle_font_combo.addItem(preset["label"], key)
        saved_font = self._settings.value("subtitles/font", DEFAULT_FONT)
        saved_index = self.subtitle_font_combo.findData(saved_font)
        self.subtitle_font_combo.setCurrentIndex(max(0, saved_index))
        self.subtitle_size_spin = SubtitleSize()
        self.subtitle_size_spin.setRange(6, 96)
        self.subtitle_size_spin.setDecimals(1)
        self.subtitle_size_spin.setSingleStep(0.5)
        default_size = FONT_PRESETS[self.subtitle_font_combo.currentData()]["size"]
        self.subtitle_size_spin.setValue(float(self._settings.value("subtitles/size", default_size)))
        self.subtitle_size_spin.setToolTip("ASS 相对字号，与 FFmpeg 工具箱一致。")
        self.font_field_label = QLabel("字幕字体")
        self.size_field_label = QLabel("字号")
        self.font_field_label.setObjectName("fieldLabel")
        self.size_field_label.setObjectName("fieldLabel")
        grid.addWidget(self.font_field_label, 8, 0)
        grid.addWidget(self.subtitle_font_combo, 9, 0)
        grid.addWidget(self.size_field_label, 8, 1)
        grid.addWidget(self.subtitle_size_spin, 9, 1)
        self.language_label = QLabel("识别语言")
        self.language_combo = Selector()
        self.language_combo.addItem("自动检测", "auto")
        preferred = ["zh", "ja", "en", "ko", "yue"]
        for code in preferred + [c for c in LANGUAGE_CODES if c not in preferred]:
            self.language_combo.addItem(f"{LANGUAGE_NAMES.get(code, code)} · {code}", code)
        self.language_combo.currentIndexChanged.connect(self._update_language_hint)
        self.language_label.setObjectName("fieldLabel")
        input_options.addWidget(self.language_label)
        input_options.addWidget(self.language_combo)
        for combo in (self.subtitle_font_combo, self.language_combo, self.model_combo, self.audio_source_combo):
            combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(4)
        self.subtitle_font_combo.currentIndexChanged.connect(self._subtitle_font_changed)
        self.subtitle_size_spin.valueChanged.connect(self._remember_subtitle_style)
        self.no_burn_cb.currentChanged.connect(self._update_subtitle_controls)
        self._update_subtitle_controls()
        grid.setColumnStretch(0, 1)
        self._update_model_description()
        return card

    def _subtitle_font_changed(self) -> None:
        self.subtitle_size_spin.setValue(FONT_PRESETS[self.subtitle_font_combo.currentData()]["size"])
        self._remember_subtitle_style()

    def _remember_subtitle_style(self) -> None:
        self._settings.setValue("subtitles/font", self.subtitle_font_combo.currentData())
        self._settings.setValue("subtitles/size", self.subtitle_size_spin.value())

    def _update_subtitle_controls(self) -> None:
        enabled = not self.running and not self.no_burn_cb.isChecked()
        self.subtitle_font_combo.setEnabled(enabled)
        self.subtitle_size_spin.setEnabled(enabled)

    def _update_model_description(self) -> None:
        if not hasattr(self, "model_description"):
            return
        model_id = self.model_combo.currentData()
        option = next(item for item in MODEL_OPTIONS if item["id"] == model_id)
        description = option["description"]
        if hasattr(self, "task_combo") and self.task_combo.currentData() == "speech":
            description = {"large-v3": "识别准确度优先。", "large-v3-turbo": "处理更快，适合一般视频。",
                           "medium": "速度与准确度折中。", "small": "资源占用较低，适合清晰语音。"}[model_id]
        self.model_description.setText(description)
        self.model_description.setVisible(bool(description))
        self._update_engine_controls()

    def _update_engine_controls(self) -> None:
        if not hasattr(self, "no_vad_cb"):
            return
        acoustic = self.model_combo.currentData() == LYRIC_MODEL
        speech = self.task_combo.currentData() == "speech"
        self.no_vad_cb.setEnabled(not self.running and not acoustic)
        self.ocr_assist_cb.setEnabled(not self.running and not acoustic and not speech)
        self.ocr_assist_cb.setVisible(not speech and not acoustic)
        self.no_vad_cb.setVisible(not acoustic)
        self.no_vad_cb.setText("启用 VAD" if speech else "禁用 VAD")
        self.refresh_cb.setText("重新对齐" if acoustic else "重新识别")
        self.refresh_cb.setToolTip("重新计算，保留匹配的手动时间和读音。" if acoustic else "忽略已有转录缓存，重新提取音频并识别。")
        self.fresh_cb.setVisible(acoustic)
        if not acoustic:
            self.fresh_cb.setChecked(False)
        self.no_vad_cb.setToolTip("歌词声学对齐始终保留整曲音频，不使用 VAD 裁切。" if acoustic else "保留所有音频区间。")
        self.ocr_assist_cb.setToolTip("歌词声学对齐使用音频与日文原词。" if acoustic else "用画面中已有的歌词校正局部漂移。")
        self._update_project_controls()

    def _update_project_controls(self, *_args) -> None:
        acoustic = self.task_combo.currentData() == "lyrics" and self.model_combo.currentData() == LYRIC_MODEL
        self.review_btn.setVisible(acoustic and self.mode_tabs.currentIndex() == 0)
        self.review_btn.setEnabled(not self.running)
        self.experimental_action.setEnabled(acoustic and not self.running)
        self.allow_partial_action.setEnabled(self.task_combo.currentData() == "lyrics" and not self.running)

    def _update_language_hint(self) -> None:
        language = self.language_combo.currentData()
        self.language_combo.setToolTip(
            "该语言没有配置声学对齐模型。" if language != "auto" and language not in ALIGN_MODELS
            else "选择视频中的主要语言，或使用自动检测。"
        )

    def _task_changed(self) -> None:
        task = self.task_combo.currentData()
        if self._active_task == task:
            return
        if self._active_task is not None:
            state = {"model": self.model_combo.currentData(), "audio_source": self.audio_source_combo.currentData(),
                     "vad_checked": self.no_vad_cb.isChecked(), "language": self.language_combo.currentData()}
            self._task_states[self._active_task] = state
            self._settings.setValue(f"processing/{self._active_task}", state)
        speech = task == "speech"
        state = self._task_states.get(task) or self._settings.value(f"processing/{task}", {}) or {}
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        for option in MODEL_OPTIONS:
            if speech and option["id"] == LYRIC_MODEL:
                continue
            name = option["label"].split(" — ")[0]
            label = name if speech else option["label"] if option["id"] == LYRIC_MODEL else f"WhisperX · {name}"
            self.model_combo.addItem(label, option["id"])
        desired = state.get("model", "large-v3" if speech else LYRIC_MODEL)
        self.model_combo.setCurrentIndex(max(0, self.model_combo.findData(desired)))
        self.model_combo.blockSignals(False)
        source = state.get("audio_source", "original" if speech else "vocals")
        self.audio_source_combo.setCurrentIndex(max(0, self.audio_source_combo.findData(source)))
        self.no_vad_cb.setChecked(state.get("vad_checked", speech))
        self.language_combo.setCurrentIndex(max(0, self.language_combo.findData(state.get("language", "auto"))))
        for widget in (*self.lyrics_row, *self.lyrics_dir_row, self.source_field_label, self.audio_source_combo):
            widget.setVisible(not speech)
        for widget in (self.language_label, self.language_combo):
            widget.setVisible(speech)
        self.poster.speech = speech
        self.poster.update()
        self.model_field_label.setText("识别模型" if speech else "打轴方式")
        self._active_task = task
        self._settings.setValue("processing/task", task)
        self._update_model_description()
        self._update_language_hint()

    def closeEvent(self, event) -> None:
        if self.running:
            reply = QMessageBox.question(
                self, "任务正在运行", "取消当前任务并关闭窗口？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply == QMessageBox.StandardButton.Yes:
                self._close_when_finished = True
                self._cancel()
            event.ignore()
            return
        if self._review_window is not None and not self._review_window.resolve_unsaved():
            event.ignore()
            return
        task = self.task_combo.currentData()
        self._settings.setValue(f"processing/{task}", {
            "model": self.model_combo.currentData(), "audio_source": self.audio_source_combo.currentData(),
            "vad_checked": self.no_vad_cb.isChecked(), "language": self.language_combo.currentData(),
        })
        self.poster.timer.stop()
        if self.poster.job.state() != self.poster.job.ProcessState.NotRunning:
            self.poster.job.kill()
            self.poster.job.waitForFinished(1000)
        super().closeEvent(event)

    def _build_log_panel(self) -> QWidget:
        panel = QFrame()
        panel.setObjectName("logPanel")
        panel.setMinimumHeight(115)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(24, 10, 24, 12)
        layout.setSpacing(7)

        header = QHBoxLayout()
        title = QLabel("运行记录")
        title.setObjectName("sectionTitle")
        clear_btn = QPushButton("清空")
        clear_btn.setObjectName("quietButton")
        clear_btn.clicked.connect(self._clear_log)
        header.addWidget(title)
        header.addStretch()
        self.open_logs_btn = QPushButton("打开日志目录", objectName="quietButton")
        self.open_logs_btn.clicked.connect(self._open_log_directory)
        header.addWidget(self.open_logs_btn)
        header.addWidget(clear_btn)
        layout.addLayout(header)

        self.log_text = QPlainTextEdit()
        self.log_text.setObjectName("logText")
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumBlockCount(500)
        self.log_text.setPlaceholderText("处理阶段和输出文件会显示在这里")
        layout.addWidget(self.log_text, 1)
        return panel

    def _on_theme_selected(self, mode) -> None:
        self._theme_mode = mode
        self._settings.setValue("appearance/theme", self._theme_mode)
        self._apply_theme()

    def _on_system_theme_changed(self, _scheme) -> None:
        if self._theme_mode == "system":
            self._apply_theme()

    def _effective_theme(self) -> str:
        if self._theme_mode in {"light", "dark"}:
            return self._theme_mode
        scheme = QApplication.styleHints().colorScheme()
        return "dark" if scheme == Qt.ColorScheme.Dark else "light"

    def _apply_theme(self) -> None:
        application = QApplication.instance()
        if application is None:
            return
        colors = THEMES[self._effective_theme()]
        self._colors = colors

        palette = QPalette()
        palette.setColor(QPalette.ColorRole.Window, QColor(colors["window"]))
        palette.setColor(QPalette.ColorRole.WindowText, QColor(colors["text"]))
        palette.setColor(QPalette.ColorRole.Base, QColor(colors["surface_alt"]))
        palette.setColor(QPalette.ColorRole.AlternateBase, QColor(colors["surface"]))
        palette.setColor(QPalette.ColorRole.Text, QColor(colors["text"]))
        palette.setColor(QPalette.ColorRole.Button, QColor(colors["surface"]))
        palette.setColor(QPalette.ColorRole.ButtonText, QColor(colors["text"]))
        palette.setColor(QPalette.ColorRole.Highlight, QColor(colors["selection"]))
        palette.setColor(QPalette.ColorRole.HighlightedText, QColor(colors["text"]))
        application.setPalette(palette)
        application.setProperty("studioTheme", self._effective_theme())
        application.setStyleSheet(style(colors))
        for button in self.findChildren(QPushButton):
            if name := button.property("glyph"):
                decorate(button, name, button.property("stroke"))
        self.poster.update()

    def _browse_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择视频",
            "",
            "视频文件 (*.mp4 *.mkv *.avi *.mov *.flv *.webm *.m4v)",
        )
        if path:
            self.video_edit.setText(path)
            self._on_video_selected(Path(path))

    def _browse_lyrics(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择歌词", "", "歌词文本 (*.txt *.lrc)")
        if path:
            self.lyrics_edit.setText(path)

    def _browse_output(self) -> None:
        initial = self.output_edit.text().strip()
        path, _ = QFileDialog.getSaveFileName(self, "输出文件", initial, "MP4 视频 (*.mp4)")
        if path:
            self.output_edit.setText(path)

    def _browse_dir(self, target: QLineEdit) -> None:
        path = QFileDialog.getExistingDirectory(self, "选择目录", target.text().strip())
        if path:
            target.setText(path)

    def _on_files_dropped(self, paths: list[str]) -> None:
        classified = classify_dropped_paths(paths)
        if video := classified.get("video"):
            self.video_edit.setText(video)
            self._on_video_selected(Path(video))
        if lyrics := classified.get("lyrics"):
            self.lyrics_edit.setText(lyrics)
        if not {"video", "lyrics"}.intersection(classified):
            self._append_log("未找到支持的视频或歌词文件")

    def _on_video_selected(self, path: Path) -> None:
        self.output_edit.setText(str(_default_output(path)))
        if not self.lyrics_edit.text().strip():
            for suffix in (".txt", ".lrc"):
                candidate = path.with_suffix(suffix)
                if candidate.is_file():
                    self.lyrics_edit.setText(str(candidate))
                    break

    def _collect_config(self) -> dict:
        mode = "single" if self.mode_tabs.currentIndex() == 0 else "batch"
        speech = self.task_combo.currentData() == "speech"
        config = {
            "mode": mode,
            "task": self.task_combo.currentData(),
            "language": self.language_combo.currentData(),
            "audio_source": "original" if speech else self.audio_source_combo.currentData(),
            "model": self.model_combo.currentData(),
            "no_vad": (not self.no_vad_cb.isChecked() if speech else self.no_vad_cb.isChecked()) and self.model_combo.currentData() != LYRIC_MODEL,
            "no_burn": self.no_burn_cb.isChecked(),
            "refresh": self.refresh_cb.isChecked(),
            "ocr_assist": self.ocr_assist_cb.isChecked() and self.model_combo.currentData() != LYRIC_MODEL and not speech,
            "subtitle_font": self.subtitle_font_combo.currentData(),
            "subtitle_size": self.subtitle_size_spin.value(),
            "project_options": {},
        }
        if not speech and config["model"] == LYRIC_MODEL:
            if self.experimental_action.isChecked():
                config["project_options"]["experimental"] = True
        if not speech and self.allow_partial_action.isChecked():
            config["project_options"]["allow_partial"] = True

        if mode == "single":
            video = self.video_edit.text().strip()
            lyrics = self.lyrics_edit.text().strip()
            if not video:
                raise ValueError("请选择视频文件。")
            if not Path(video).is_file():
                raise ValueError(f"视频不存在：{video}")
            if not speech and not lyrics:
                raise ValueError("请选择歌词文件。")
            if not speech and not Path(lyrics).is_file():
                raise ValueError(f"歌词不存在：{lyrics}")
            plan = plan_output(video, self.output_edit.text().strip() or None, no_burn=config["no_burn"])
            config.update(
                video=str(Path(video).resolve()),
                lyrics=str(Path(lyrics).resolve()) if lyrics else "",
                output=str(plan.video),
                report=str(plan.report),
            )
        else:
            video_dir = self.video_dir_edit.text().strip()
            lyrics_dir = self.lyrics_dir_edit.text().strip()
            if not video_dir or not Path(video_dir).is_dir():
                raise ValueError("请选择包含视频的目录。")
            if not speech and (not lyrics_dir or not Path(lyrics_dir).is_dir()):
                raise ValueError("请选择包含歌词的目录。")
            config.update(
                video_dir=video_dir,
                lyrics_dir=lyrics_dir,
                output_dir=self.output_dir_edit.text().strip(),
            )
        return config

    def _start(self) -> None:
        if self.running:
            return
        if self._review_window is not None and not self._review_window.resolve_unsaved():
            return
        try:
            config = self._collect_config()
        except ValueError as error:
            messagebox.showwarning("检查输入", str(error))
            return
        if config["model"] == LYRIC_MODEL and self.fresh_cb.isChecked():
            scope = "本批次所有歌曲" if config["mode"] == "batch" else "这首歌"
            if QMessageBox.question(self, "全新对齐",
                    f"{scope}将忽略手动时间和读音，成功导出后旧校对记录转入备份。继续吗？",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
                return
            config["project_options"]["fresh"] = True
            config["refresh"] = True
            self.fresh_cb.setChecked(False)
            if self._review_window is not None:
                self._review_window.close()
                self._review_window.deleteLater()
                self._review_window = None
        self._start_processing(config)

    @staticmethod
    def _review_key(config):
        return tuple(Path(config[k]).absolute() for k in ("lyrics", "output"))

    def _show_review_count(self, rows):
        alerts = sum(r["risk"] >= 2 for r in rows)
        self.status_label.setText(f"已完成  ·  {len(rows)} 句  ·  {alerts} 句待检查")

    def _save_review(self, project, config):
        from review_project import save_project
        save_project(project, config["output"])
        if not self.running and self._review_result_key == self._review_key(config):
            self._show_review_count(project["rows"])

    def _show_review(self) -> None:
        if self.running:
            return
        from review_project import import_srt, open_project

        try:
            config = self._collect_config()
            if self._review_window is not None and not self._review_window.resolve_unsaved():
                return
            config["report"] = str(_review_report_path(config))
            conflicts = []
            project = open_project(config["lyrics"], config["output"], report_path=config["report"],
                                   conflicts=conflicts)
            if conflicts:
                numbers = "、".join(map(str, sorted(conflicts)))
                if QMessageBox.question(self, "原词已变更",
                        f"解除原第 {numbers} 句的冲突记录？其余匹配的修改会保留，原记录会备份。",
                        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                        QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
                    return
                self._save_review(project, config)
        except (OSError, ValueError) as error:
            DetailsDialog("歌词检查", "请核对歌词文件。", str(error), self).exec()
            return
        if self._review_window is not None:
            self._review_window.close()
            self._review_window.deleteLater()
        self._review_window = ReviewDialog(
            project, config,
            {
                "save": self._save_review,
                "import": import_srt,
                "readings": self._read_project_readings,
                "export": self._export_project,
            },
            parent=self,
        )
        self._review_window.show()

    def _open_report(self):
        try:
            if self.mode_tabs.currentIndex() == 1:
                row = self.queue.currentItem()
                if row is None:
                    raise ValueError("请先在批量列表中选中一个视频。")
                video = row.data(0, Qt.UserRole)
                output = next((p.video for v, p in batch_plans(
                    self.video_dir_edit.text(), self.output_dir_edit.text() or None) if v == Path(video)), None)
                if output is None:
                    raise ValueError("找不到所选视频的输出位置。")
            else:
                video = self.video_edit.text().strip()
                output = self.output_edit.text().strip()
                if not video and not output:
                    raise ValueError("请先选择视频或输出文件。")
                output = output or _default_output(Path(video))
            plan = plan_output(video, output, no_burn=True)
            path = plan.current_report(video)
            if not path.is_file():
                raise ValueError("当前输出还没有对齐报告。")
            title = "当前对齐报告" + ("（草稿）" if plan.is_draft(path) else "")
            dialog = DetailsDialog(title, str(path), path.read_text(encoding="utf-8-sig"), self)
            dialog.setAttribute(Qt.WA_DeleteOnClose)
            dialog.show()
        except (ValueError, OSError) as error:
            messagebox.showwarning("对齐报告", str(error))

    def _read_project_readings(self, dialog: ReviewDialog) -> None:
        if self.running or not dialog.resolve_unsaved():
            return
        config = dict(dialog.config, operation="readings")
        dialog.read_toggle.setChecked(True)
        self._start_auxiliary(config, "查看读音", dialog.install_project)

    def _export_project(self, dialog: ReviewDialog) -> None:
        if self.running or not dialog.resolve_unsaved():
            return
        config = dict(dialog.config, refresh=False)
        options = dict(config["project_options"], baseline_report=config["report"],
                       experimental=dialog.project.get("experimental", False))
        config["project_options"] = options
        if self.task_combo.currentData() == "lyrics":
            config.update(subtitle_font=self.subtitle_font_combo.currentData(),
                          subtitle_size=self.subtitle_size_spin.value(), no_burn=self.no_burn_cb.isChecked())
        self._start_processing(config, lambda _data: self._reload_review(dialog))

    def _reload_review(self, dialog: ReviewDialog) -> None:
        from review_project import open_project

        try:
            dialog.config["report"] = str(_review_report_path(dialog.config))
            dialog.install_project(open_project(dialog.config["lyrics"], dialog.config["output"],
                                                report_path=dialog.config["report"]))
            dialog.feedback.setText("已重新导出" if not dialog.project.get("warnings") else "已更新校对结果")
        except (ValueError, OSError) as error:
            self._display_message("warning", "校对数据未加载", str(error))

    def _show_environment(self) -> None:
        speech = self.task_combo.currentData() == "speech"
        model = self.model_combo.currentData()
        route = "speech" if speech else "align" if model == LYRIC_MODEL else "whisperx"
        config = dict(
            operation="doctor", mode="single", model=model, route=route,
            task="speech" if speech else "lyrics",
            audio_source="original" if speech else self.audio_source_combo.currentData(),
            ocr_assist=self.ocr_assist_cb.isChecked() and route == "whisperx",
        )
        self._start_auxiliary(config, "检查运行环境", self._show_environment_details)

    def _show_environment_details(self, data: dict) -> None:
        dialog = DetailsDialog("运行环境检查", "", str(data["text"]), self)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.show()

    def _start_auxiliary(self, config: dict, status: str, callback) -> None:
        if self.running:
            return
        self._begin_task(status, callback)
        threading.Thread(target=self._prepare_and_run, args=(config,), daemon=True).start()

    def _show_cache(self) -> None:
        from review_project import cache_info, clear_cache

        try:
            info = cache_info()
            size = f"{info['bytes'] / 1024 ** 2:,.1f} MiB"
            limit = f"{info['limit'] / 1024 ** 3:,.1f} GiB"
            dialog = QMessageBox(self)
            dialog.setWindowTitle("管理缓存")
            dialog.setText(f"对齐缓存占用 {size}，上限 {limit}。")
            dialog.setInformativeText(str(info["path"]))
            dialog.addButton(QMessageBox.StandardButton.Close)
            clear = dialog.addButton("清理缓存", QMessageBox.ButtonRole.DestructiveRole)
            clear.setEnabled(bool(info["bytes"]) and not self.running)
            dialog.exec()
            if dialog.clickedButton() is clear and not self.running:
                released = clear_cache()
                QMessageBox.information(self, "缓存已清理", f"已释放 {released / 1024 ** 2:,.1f} MiB。")
        except (OSError, ValueError) as error:
            self._display_message("error", "无法管理缓存", str(error))

    def _clear_result(self, *_):
        self._review_result_key = None
        self.open_output.hide()
        self.open_folder.hide()
        if not self.running:
            self._apply_status("准备就绪", "idle")
            self.elapsed_label.clear()
            self.stages.hide()
            self.progress_bar.hide()

    def _populate_queue(self, folder):
        self.queue.clear()
        self.queue_rows.clear()
        self.queue_times.clear()
        if not folder.strip():
            return
        try:
            for path, _ in batch_plans(folder):
                self._queue_row(str(path))
        except OSError:
            return

    def _queue_row(self, path):
        key = Path(path).absolute()
        if key not in self.queue_rows:
            row = QTreeWidgetItem(self.queue, [key.name, "等待处理", "—"])
            row.setData(0, Qt.UserRole, str(key))
            row.setToolTip(0, str(key))
            self.queue_rows[key] = row
        return self.queue_rows[key]

    def _queue_result(self, item):
        if not item.get("input"):
            return
        key = Path(item["input"]).absolute()
        row = self._queue_row(key)
        label = {"success":"已完成", "draft":"草稿", "skipped":"已跳过", "failed":"失败",
                 "cancelled":"已取消"}.get(item.get("status"), "已结束")
        reason = item.get("message") or ""
        row.setText(1, label + (" · " + reason if reason else ""))
        row.setToolTip(1, _item_details([item]))
        if key in self.queue_times:
            row.setText(2, f"{time.monotonic()-self.queue_times.pop(key):.1f} s")

    def _show_output(self, item, context):
        if item.get("status") not in ("success", "draft"):
            return
        outputs = item.get("outputs", {})
        video = outputs.get("video")
        path = video or outputs.get("srt")
        if not path or not Path(path).is_file():
            return
        self.open_output.setText("打开视频" if video else "打开 SRT")
        for button, target in ((self.open_output, path), (self.open_folder, Path(path).parent)):
            button.setProperty("path", str(Path(target).absolute()))
            button.show()
        if context["status"] == "completed" and outputs.get("report") and context.get("lyrics"):
            from review_project import open_project
            try:
                project = open_project(context["lyrics"], context["output"], report_path=outputs["report"],
                                       conflicts=[])
                rows = project["rows"]
                if any(r.get("acoustic") for r in rows):
                    self._review_result_key = self._review_key(context)
                    self._show_review_count(rows)
            except (OSError, ValueError, KeyError) as error:
                self._append_log(str(error))

    def _receive_result(self, event: dict) -> None:
        data, context = event["data"], event["context"]
        if self._close_when_finished:
            return
        callback = self._active_result_callback
        if context["operation"] == "process":
            if context.get("mode") == "batch" and data.get("items"):
                self._last_batch_config = context.get("batch_config")
                self._last_batch_results = None
                if any(item["status"] in {"failed", "cancelled"} for item in data["items"]):
                    path = Path(context["run_log_path"]).with_suffix(".retry.json")
                    try:
                        _write_json(path, data)
                    except OSError as error:
                        self._append_log(f"未保存重试清单：{error}")
                    else:
                        self._last_batch_results = path
                self.retry_action.setEnabled(self._last_batch_results is not None)
            if context["mode"] == "batch":
                for item in data.get("items", []):
                    self._queue_result(item)
            elif data.get("items"):
                self._show_output(data["items"][0], context)
            self._last_result_details = _item_details(data.get("items", []))
            self.results_action.setEnabled(bool(self._last_result_details))
            if self._last_result_details and context["mode"] != "batch" and context["status"] != "completed":
                self._show_task_results()
            if callback and context["status"] in {"completed", "draft"} and data.get("items"):
                callback(data)
        elif callback and context["status"] == "completed":
            callback(data)

    def _show_task_results(self) -> None:
        details = getattr(self, "_last_result_details", "")
        if details:
            dialog = DetailsDialog("本次处理结果", "", details, self)
            dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            dialog.show()

    def _retry_failed(self) -> None:
        if self.running or not self._last_batch_config or not self._last_batch_results:
            return
        config = dict(self._last_batch_config, retry_results=str(self._last_batch_results))
        self._start_processing(config)

    def _cancel(self) -> None:
        if not self.running or self._cancel_requested.is_set():
            return
        with self._process_lock:
            self._cancel_requested.set()
            process = self._process
            if self._cancel_path is not None:
                try:
                    self._cancel_path.touch()
                except OSError as error:
                    self._append_log(f"无法写入取消信号：{error}")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.setText("正在取消…")
        self._apply_status("正在取消", "warning")
        if process is not None:
            wait_ms = 8000 if self._cancel_path is not None else 0
            QTimer.singleShot(wait_ms, lambda: self._stop_process(process))

    def _stop_process(self, process) -> None:
        def stop_tree():
            with self._process_lock:
                current = self._process is process and process.poll() is None
            if not current:
                return
            try:
                if sys.platform == "win32":
                    taskkill = Path(os.environ.get("SystemRoot", "C:/Windows")) / "System32" / "taskkill.exe"
                    result = subprocess.run(
                        [str(taskkill), "/PID", str(process.pid), "/T", "/F"],
                        capture_output=True, timeout=5, creationflags=_creation_flags(),
                    )
                    if result.returncode and process.poll() is None:
                        process.kill()
                else:
                    os.killpg(process.pid, signal.SIGKILL)
            except (OSError, subprocess.TimeoutExpired):
                if process.poll() is None:
                    process.kill()

        threading.Thread(target=stop_tree, daemon=True).start()

    def _start_processing(self, config: dict, callback=None) -> None:
        if config["mode"] == "batch" and not config.get("retry_results"):
            self._populate_queue(config["video_dir"])
        self._begin_task("检查运行环境", callback)
        self._append_log("开始处理")
        threading.Thread(target=self._prepare_and_run, args=(config,), daemon=True).start()

    def _begin_task(self, status: str, callback=None) -> None:
        self._cancel_requested.clear()
        self._cancel_path = None
        self._active_result_callback = callback
        self.running = True
        self._apply_running_state(True)
        self._clear_result()
        self.stages.clear()
        self.stages.hide()
        self._phase_names.clear()
        self._stage_file = None
        self.progress_bar.show()
        self.progress_bar.setRange(0, 0)
        self._apply_status(status, "working")
        self._started_monotonic = time.monotonic()
        self.elapsed_label.setText("已运行 00:00")
        self._elapsed_timer.start()

    def _confirm_install(self, request):
        if self._cancel_requested.is_set():
            request["ready"].set()
            return
        route = request["route"]
        title, size = ("歌词对齐", "约 500–900 MB") if route == "align" else ("语音识别", "约 700 MB–1.5 GB")
        box = QMessageBox(self)
        box.setWindowTitle("安装处理组件")
        box.setText(f"缺少可用的{title}环境。下载并安装后继续当前任务？")
        box.setInformativeText(f"预计下载{size}，不含首次运行的模型和词典。\n"
                               f"将安装独立的 Python 3.12 和处理组件，保留现有环境。\n"
                               f"{managed_runtime.environment(route)}")
        button = box.addButton("安装并继续", QMessageBox.AcceptRole)
        box.addButton("取消", QMessageBox.RejectRole)
        box.exec()
        request["approved"] = box.clickedButton() == button
        request["ready"].set()
        box.deleteLater()

    def _ensure_python(self, config, required):
        operation = config.get("operation", "process")
        align = operation == "readings" or "g2pflow" in required
        try:
            if operation == "readings":
                return _find_alignment_python()
            return _find_python(required)
        except RuntimeError:
            if sys.platform != "win32":
                raise
        route = "align" if align else "speech"
        request = {"ready": threading.Event(), "route": route}
        self._signals.installRequested.emit(request)
        while not request["ready"].wait(.2):
            if self._cancel_requested.is_set():
                raise CancelledError
        if not request.get("approved") or self._cancel_requested.is_set():
            raise CancelledError
        path = managed_runtime.install(
            route, _requirements_path(align=align, speech=not align), self._cancel_requested,
            lambda text: self._set_status(text, "working"))
        probe = _probe_python(path, "自动安装环境", 95)
        if not _choose_python([probe], required):
            raise RuntimeError("新环境未通过依赖检查，请查看安装日志。")
        return probe, [probe]

    def _prepare_and_run(self, config: dict) -> None:
        required_modules = _required_modules(config)
        operation = config.get("operation", "process")
        context = self._new_context(config, required_modules)
        run_id = context["run_id"]
        try:
            script, source = _backend_script()
            context.update(backend_script=str(script), backend_source=source)
            if not script.is_file():
                raise ValueError(f"未找到后端脚本：{script}")
            selected, probes = self._ensure_python(config, required_modules)
            context.update(selected_python=selected, python_candidates=probes)
            context["job_results"] = str(LOG_DIR / f"run-{run_id}.result.json")
            config = dict(config, backend_script=script)
            if operation == "process":
                config["job_results"] = context["job_results"]
                config["cancel_file"] = LOG_DIR / f"run-{run_id}.cancel"
                self._cancel_path = config["cancel_file"]
                if config.get("project_options"):
                    options_path = LOG_DIR / f"run-{run_id}.options.json"
                    _write_json(options_path, config["project_options"])
                    config["project_options_path"] = options_path
                cmd = _build_processing_command(selected["path"], config)
            else:
                review_script = script.with_name("review_project.py")
                if not review_script.is_file():
                    raise ValueError(f"未找到辅助脚本：{review_script}")
                cmd = [selected["path"], "-X", "utf8", "-u", str(review_script), operation]
                if operation == "readings":
                    cmd += ["--lyrics", config["lyrics"], "--output", config["output"]]
                    if config.get("report"):
                        cmd += ["--report", config["report"]]
                else:
                    cmd += ["--route", config["route"]]
                cmd += ["--result", context["job_results"]]
            if self._cancel_requested.is_set():
                self._finish_preflight(context, "cancelled", "任务已取消")
                return
        except CancelledError:
            self._finish_preflight(context, "cancelled", "已取消安装")
            return
        except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as error:
            self._finish_preflight(context, "preflight_failed", str(error))
            return

        context["command"] = cmd
        self._run_cmd(cmd, context)

    def _finish_preflight(self, context: dict, status: str, detail: str) -> None:
        context.update(status=status, exit_code=None, error=detail,
                       finished_at=datetime.now().astimezone().isoformat())
        run_log_path = Path(context["run_log_path"])
        try:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            for path in (run_log_path, LATEST_LOG):
                path.write_text(detail + "\n", encoding="utf-8")
            _write_json(LATEST_DIAGNOSTIC, context)
            _write_json(run_log_path.with_suffix(".json"), context)
        except OSError as error:
            self._log(f"无法保存诊断记录：{error}\n")
        finally:
            self._log(detail + "\n")
            if status == "cancelled":
                self._set_status("已取消", "warning")
            else:
                self._set_status("运行检查失败", "error")
                self._show_message("error", "运行检查失败", detail)
            self._processing_finished()

    def _new_context(self, config: dict, required_modules: set[str]) -> dict:
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        return {
            "run_id": run_id,
            "lyrics": config.get("lyrics"), "output": config.get("output"),
            "started_at": datetime.now().astimezone().isoformat(),
            "status": "starting",
            "mode": config["mode"],
            "operation": config.get("operation", "process"),
            "task": config.get("task", "lyrics"),
            "language": config.get("language", "ja"),
            "audio_source": config["audio_source"],
            "model": config["model"],
            "ocr_assist": config.get("ocr_assist", False),
            "subtitle_font": config.get("subtitle_font", DEFAULT_FONT),
            "subtitle_size": config.get("subtitle_size"),
            "required_modules": sorted(required_modules),
            "batch_config": config if config["mode"] == "batch" else None,
            "log_path": str(LATEST_LOG),
            "run_log_path": str(LOG_DIR / f"run-{run_id}.log"),
        }

    def _run_cmd(self, cmd: list[str], run_context: dict) -> None:
        no_burn = "--no-burn" in cmd
        operation = run_context.get("operation", "process")
        result_path = run_context.get("job_results")
        run_log_path = Path(run_context["run_log_path"])
        exit_code = None
        status = "failed"
        failure_detail = ""
        items = []
        result = {}
        process_lock = getattr(self, "_process_lock", threading.Lock())
        cancel_requested = getattr(self, "_cancel_requested", threading.Event())

        def update_diagnostics(**changes) -> None:
            run_context.update(changes)
            _write_json(LATEST_DIAGNOSTIC, run_context)
            _write_json(run_log_path.with_suffix(".json"), run_context)

        try:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            with (
                open(LATEST_LOG, "w", encoding="utf-8") as latest_log,
                open(run_log_path, "w", encoding="utf-8") as run_log,
            ):
                def emit(text: str) -> None:
                    latest_log.write(text)
                    latest_log.flush()
                    run_log.write(text)
                    run_log.flush()
                    self._log(text)

                header = (
                    f"运行时间: {run_context['started_at']}\n"
                    f"Python: {run_context['selected_python']['path']}\n"
                    f"Python 来源: {run_context['selected_python']['source']}\n"
                    f"后端: {run_context.get('backend_source', '')} {run_context.get('backend_script', '')}\n"
                    f"识别模型: {run_context['model']}\n"
                    f"识别音源: {run_context['audio_source']}\n"
                    f"画面歌词辅助: {'是' if run_context.get('ocr_assist') else '否'}\n"
                    f"命令: {subprocess.list2cmdline(cmd)}\n"
                    f"{'─' * 60}\n"
                )
                emit(header)
                update_diagnostics(status="running")

                with process_lock:
                    if cancel_requested.is_set():
                        status = "cancelled"
                        self._set_status("已取消", "warning")
                        return
                    process = subprocess.Popen(
                        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        text=True, encoding="utf-8", errors="replace", bufsize=1,
                        creationflags=_creation_flags(), start_new_session=sys.platform != "win32",
                    )
                    self._process = process
                if process.stdout is not None:
                    with process.stdout:
                        for line in process.stdout:
                            if re.match(r"^\w*(?:Error|Exception):", line.strip()):
                                failure_detail = line.strip()
                            event = _event_from_line(line)
                            if event and event.get("type") == "item_result":
                                items.append(event["result"])
                            elif event and event.get("type") == "batch_result":
                                result = event["result"]
                            elif event and event.get("type") == "stage":
                                update_diagnostics(last_stage=event)
                            emit(line)
                exit_code = process.wait()

                if result_path and Path(result_path).is_file():
                    result = json.loads(Path(result_path).read_text(encoding="utf-8-sig"))
                cancelled = cancel_requested.is_set() and exit_code != 0
                if operation == "process":
                    if "items" in result:
                        items = result["items"]
                    elif "status" in result:
                        items = [result]
                    items = [_validated_item(item, no_burn) for item in items]
                    result = dict(result, items=items)
                    status, text, kind = _summarize_result(
                        items, exit_code, cancelled=cancelled, strict=bool(result_path),
                        batch=run_context["mode"] == "batch",
                    )
                elif cancelled or exit_code == 130:
                    status, text, kind = "cancelled", "已取消", "warning"
                elif exit_code == 0 and result:
                    status, text, kind = ("completed", "歌词读音检查完成", "success") if operation == "readings" else (
                        "completed", "环境检查完成", "success" if result.get("ok") else "warning")
                else:
                    status, text, kind = "failed", "检查失败", "error"
                emit(f"\n{text}（退出码 {exit_code}）\n")
                self._set_status(text, kind)
                if kind == "error" and not items:
                    self._show_message("error", text, result.get("message") or
                                       failure_detail or f"返回码 {exit_code}。\n日志：{run_log_path}")
                if not result_path and status == "completed":
                    self._show_message("info", text, "处理程序已退出。")
        except Exception as error:
            status = "launch_failed"
            error_text = f"\n错误：无法启动处理程序：{error}\n"
            self._log(error_text)
            try:
                with open(LATEST_LOG, "a", encoding="utf-8") as handle:
                    handle.write(error_text)
                with open(run_log_path, "a", encoding="utf-8") as handle:
                    handle.write(error_text)
            except OSError:
                pass
            run_context["error"] = str(error)
            self._set_status("无法启动", "error")
            self._show_message("error", "无法启动", str(error))
        finally:
            with process_lock:
                self._process = None
            try:
                update_diagnostics(
                    status=status,
                    exit_code=exit_code,
                    result=result,
                    finished_at=datetime.now().astimezone().isoformat(),
                )
            except OSError as error:
                self._log(f"无法保存诊断记录：{error}\n")
            finally:
                if hasattr(self, "_signals"):
                    self._signals.result.emit({"data": result, "context": run_context})
                self._processing_finished()

    def _log(self, text: str) -> None:
        self._signals.output.emit(text)

    def _set_status(self, text: str, kind: str) -> None:
        self._signals.status.emit(text, kind)

    def _show_message(self, kind: str, title: str, text: str) -> None:
        self._signals.message.emit(kind, title, text)

    def _processing_finished(self) -> None:
        try:
            _trim_task_logs(LOG_DIR, self._last_batch_results)
        except OSError as error:
            self._log(f"未能整理旧日志：{error}\n")
        self._signals.runningChanged.emit(False)

    def _receive_process_output(self, text: str) -> None:
        for line in text.splitlines():
            if event := _event_from_line(line):
                self._receive_stage_event(event)
                continue
            event = parse_runtime_line(line)
            if event is None:
                continue
            if self._cancel_requested.is_set() and event["kind"] != "log":
                continue
            if event["kind"] == "stage":
                self.progress_bar.setRange(0, event["total"])
                self.progress_bar.setValue(event["stage"])
                self._apply_status(event["message"], "working")
                self._append_log(event["message"])
            elif event["kind"] == "recognition":
                self._apply_status(f"语音识别 · {event['count']} 个片段", "working")
            elif event["kind"] == "ocr_progress":
                self.progress_bar.setRange(0, event["total"])
                self.progress_bar.setValue(event["count"])
                self._apply_status(
                    f"扫描画面歌词 · {event['count']}/{event['total']}",
                    "working",
                )
            elif event["kind"] in {"lyric_progress", "speech_progress"}:
                self.progress_bar.setRange(0, event["total"])
                self.progress_bar.setValue(event["count"])
                self._apply_status(f"{event['phase']} · {event['count']}/{event['total']}", "working")
            elif event["kind"] == "log":
                self._append_log(event["message"])

    def _receive_stage_event(self, event: dict) -> None:
        if event.get("type") == "stage":
            label = event.get("label")
            if label and not self._cancel_requested.is_set():
                self._apply_status(label, "working")
                path = event.get("input")
                if path != self._stage_file:
                    self._stage_file = path
                    self._phase_names.clear()
                if path and self.mode_tabs.currentIndex() == 1:
                    row = self._queue_row(path)
                    self.queue_times.setdefault(Path(path).absolute(), time.monotonic())
                    row.setText(1, label)
                    self.queue.scrollToItem(row)
                if not self._phase_names or self._phase_names[-1] != label:
                    self._phase_names.append(label)
                trail = "     ›     ".join(self._phase_names[-4:])
                self.stages.setText(self.fontMetrics().elidedText(trail, Qt.ElideLeft, self.width()-70))
                self.stages.show()
                current, total = event.get("current"), event.get("total")
                if total and current is not None:
                    self.progress_bar.setRange(0, total)
                    self.progress_bar.setValue(current)
                else:
                    self.progress_bar.setRange(0, 0)
        elif event.get("type") == "item_result":
            if self.mode_tabs.currentIndex() == 1:
                self._queue_result(event["result"])
            self._append_log(_item_details([event["result"]]))

    def _append_log(self, message: str) -> None:
        timestamp = datetime.now().strftime("%H:%M")
        self.log_text.appendPlainText(f"{timestamp}  {message}")
        scrollbar = self.log_text.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def _clear_log(self) -> None:
        self.log_text.clear()

    def _apply_status(self, text: str, kind: str) -> None:
        self.status_label.setText(text)
        self.status_label.setProperty("kind", kind)
        self.status_label.style().unpolish(self.status_label)
        self.status_label.style().polish(self.status_label)
        if kind != "working":
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(100 if kind == "success" else 0)
            self.stages.hide()
            if kind == "error":
                self.log_toggle.setChecked(True)

    def _apply_running_state(self, running: bool) -> None:
        self.running = running
        self.start_btn.setEnabled(not running)
        self.start_btn.setText("处理中" if running else "开始处理")
        self.mode_tabs.tabBar().setEnabled(not running)
        self.mode_tabs.widget(0).setEnabled(not running)
        self.video_dir_edit.parentWidget().setEnabled(not running)
        self.task_combo.setEnabled(not running)
        self.language_combo.setEnabled(not running)
        self.audio_source_combo.setEnabled(not running)
        self.model_combo.setEnabled(not running)
        self.no_burn_cb.setEnabled(not running)
        self.refresh_cb.setEnabled(not running)
        self.ocr_assist_cb.setEnabled(not running)
        self.no_vad_cb.setEnabled(not running)
        self.fresh_cb.setEnabled(not running)
        self.doctor_action.setEnabled(not running)
        self.retry_action.setEnabled(not running and self._last_batch_results is not None)
        self.cancel_btn.setVisible(running)
        self.cancel_btn.setEnabled(running and not self._cancel_requested.is_set())
        self.cancel_btn.setText("正在取消…" if self._cancel_requested.is_set() else "取消任务")
        self._update_engine_controls()
        self._update_subtitle_controls()
        if self._review_window is not None:
            self._review_window.set_busy(running)
        if not running:
            self._elapsed_timer.stop()
            self.elapsed_label.setText(self.elapsed_label.text().replace("已运行", "耗时"))
            self.progress_bar.hide()
            self._active_result_callback = None
            if self._close_when_finished:
                QTimer.singleShot(0, self.close)

    def _display_message(self, kind: str, title: str, text: str) -> None:
        if self._close_when_finished:
            return
        if kind == "error":
            messagebox.showerror(title, text)
        elif kind == "warning":
            messagebox.showwarning(title, text)
        else:
            messagebox.showinfo(title, text)

    def _update_elapsed(self) -> None:
        elapsed = max(0, int(time.monotonic() - self._started_monotonic))
        minutes, seconds = divmod(elapsed, 60)
        hours, minutes = divmod(minutes, 60)
        formatted = f"{hours:02d}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:02d}:{seconds:02d}"
        self.elapsed_label.setText(f"已运行 {formatted}")

    def _open_log_directory(self) -> None:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        if sys.platform == "win32":
            os.startfile(LOG_DIR)  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(LOG_DIR)])
        else:
            subprocess.Popen(["xdg-open", str(LOG_DIR)])


def _configure_application(application: QApplication) -> None:
    application.setWindowIcon(QIcon(str(APP_DIR / "assets" / "subtitle-sync.ico")))
    fusion = QStyleFactory.create("Fusion")
    if fusion is not None:
        application.setStyle(fusion)
    family = "Microsoft YaHei UI"
    if not QFontDatabase.hasFamily(family):
        font_path = APP_DIR / "assets" / "fonts" / "noto-cjk" / "NotoSansCJK-Regular.ttc"
        font_id = QFontDatabase.addApplicationFont(str(font_path))
        families = QFontDatabase.applicationFontFamilies(font_id)
        if "Noto Sans CJK SC" in families:
            family = "Noto Sans CJK SC"
        elif families:
            family = families[0]
    font = QFont(family, 9)
    font.setFamilies(["Segoe UI", family])
    application.setFont(font)


def main() -> int:
    application = QApplication(sys.argv)
    application.setApplicationName("Subtitle Sync")
    application.setApplicationVersion(VERSION)
    application.setOrganizationName("SubtitleSync")
    _configure_application(application)
    window = App()
    if "--smoke-test" in sys.argv:
        application.processEvents()
        if window.windowIcon().pixmap(32, 32).isNull() or window.windowTitle() != f"Subtitle Sync {VERSION}":
            return 1
        return 0
    window.show()
    return application.exec()


if __name__ == "__main__":
    raise SystemExit(main())
