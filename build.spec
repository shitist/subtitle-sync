# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec：打包 PySide6 GUI，并附带可外置更新的核心脚本。"""

import sys
import json
from pathlib import Path

_project = Path(SPECPATH)  # SPECPATH = spec 文件所在目录
sys.path.insert(0, str(_project))
from backend_manifest import BACKEND_FILES, MANIFEST, VERSION, manifest
from PyInstaller.utils.win32 import versioninfo as vi

_icon = _project / "assets" / "subtitle-sync.ico"
_version = tuple(map(int, VERSION.split("."))) + (0,)
_info = vi.VSVersionInfo(
    ffi=vi.FixedFileInfo(filevers=_version, prodvers=_version, flags=0, OS=0x40004, fileType=1),
    kids=[
        vi.StringFileInfo([vi.StringTable("040904B0", [
            vi.StringStruct("FileDescription", f"Subtitle Sync {VERSION}"),
            vi.StringStruct("FileVersion", VERSION),
            vi.StringStruct("ProductName", "Subtitle Sync"),
            vi.StringStruct("ProductVersion", VERSION),
            vi.StringStruct("InternalName", "SubtitleSync"),
            vi.StringStruct("OriginalFilename", f"SubtitleSync-v{VERSION}.exe"),
        ])]),
        vi.VarFileInfo([vi.VarStruct("Translation", [1033, 1200])]),
    ],
)

_manifest = _project / "build" / MANIFEST
_manifest.parent.mkdir(exist_ok=True)
_manifest.write_text(json.dumps(manifest(_project), indent=2), encoding="utf-8")

a = Analysis(
    [str(_project / "subtitle_sync_gui.py")],
    pathex=[str(_project)],
    binaries=[],
    datas=[
        *[(str(_project / name), str(Path(name).parent)) for name in BACKEND_FILES],
        (str(_manifest), "."),
        (str(_icon), "assets"),
    ],
    hiddenimports=[
        "PySide6.QtCore",
        "PySide6.QtGui",
        "PySide6.QtWidgets",
        "PySide6.QtNetwork",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "PySide6.QtMultimedia", "PySide6.QtMultimediaWidgets",
        # 排除 GUI 不需要的重依赖（它们由系统 Python 提供）
        "torch",
        "torchvision",
        "torchaudio",
        "faster_whisper",
        "demucs",
        "numpy",
        "ctranslate2",
        "onnxruntime",
        "rapidocr",
        "soundfile",
        "av",
        "pandas",
        "sympy",
        "networkx",
        "tokenizers",
        "huggingface_hub",
        "transformers",
        "streamlink",
        "yt_dlp",
        "playwright",
        "biliup",
        "openpyxl",
        "jinja2",
        "sqlalchemy",
        "rich",
        "PIL",
        "cv2",
        "matplotlib",
        "scipy",
        "tkinter",
        "PyQt5",
        "PyQt6",
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=None,
    noarchive=False,
)

# Qt 6 on Windows uses the operating system ICU. A build shell may also expose
# an unrelated Poppler/Conda ICU through PATH; PyInstaller can otherwise bundle
# that DLL next to Qt6Core and cause "procedure not found" at startup.
foreign_icu_names = {"icuuc.dll", "icuin.dll"}
a.binaries = [
    entry
    for entry in a.binaries
    if not (
        (
            Path(entry[0]).name.casefold() in foreign_icu_names
            or (
                Path(entry[0]).name.casefold().startswith("icudt")
                and Path(entry[0]).name.casefold().endswith(".dll")
            )
        )
        and "pyside6" not in str(entry[1]).replace("\\", "/").casefold()
    )
]

# imageio-ffmpeg can contain the same executable under a versioned name
# and the ffmpeg.exe alias required by Demucs. Keep one canonical binary.
for entries in (a.datas, a.binaries):
    tools = [e for e in entries if Path(e[0]).parent.as_posix() == "imageio_ffmpeg/binaries"
             and Path(e[0]).match("ffmpeg*.exe")]
    if tools:
        source = next((e for e in tools if Path(e[0]).name != "ffmpeg.exe"), tools[0])
        entries[:] = [e for e in entries if e not in tools]
        entries.append((str(Path(source[0]).with_name("ffmpeg.exe")), source[1], source[2]))

pyz = PYZ(a.pure, a.zipped_data, cipher=None)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name="SubtitleSync",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,          # ★ 无控制台窗口
    icon=str(_icon),
    version=_info,
)
