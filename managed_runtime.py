"""Per-user, on-demand Windows components. No changes to PATH or system Python."""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from concurrent.futures import CancelledError
from pathlib import Path

MPV = ("mpv", "https://github.com/shinchiro/mpv-winbuild-cmake/releases/download/20261210/mpv-x86_64-20261210-git-afd386480c.7z",
       "f91b579ecbbf620c7dcd4de100e5a79589fb5ea224e9d2e95c78c792d5eea63a",
       "96339a3869bdbaeb4dde87bd38bada73dfdd7ac36a9b8b3139a27d947e5dc1f0")
UV = ("uv", "https://files.pythonhosted.org/packages/bf/58/06a44d31faa6c149eb8ff52b5f8788a1a7ab49a99600d648c49c96d0f53d/uv-0.14.0-py3-none-win_amd64.whl",
      "bf2aa77b0798ddc74520593c4a89f37deca603761eec08a792587a934f42ecb3",
      "6f6a56ca3972fb9cee588969bb47ae8578c8a19e484eb3cb6bea3aeaca8f4646")
FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)
ROOT = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "SubtitleSync" / "runtime"
PINS = {"align": ["torch==2.11.0", "torchaudio==2.11.0", "demucs==4.0.1"],
        "speech": ["torch==2.8.0", "torchaudio==2.8.0"]}


def _check(cancel):
    if cancel.is_set():
        raise CancelledError()


def _digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(f.read()).hexdigest()


def tool_path(tool):
    return ROOT / "tools" / tool[2][:16] / (tool[0] + ".exe")


def ensure_tool(tool, cancel, progress):
    name, url, digest, binary_digest = tool
    dest = tool_path(tool)
    _check(cancel)
    if dest.is_file() and _digest(dest) == binary_digest:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        archive = Path(tmp) / "package"
        exe = Path(tmp) / dest.name
        progress(f"正在下载 {name}…")
        with urllib.request.urlopen(url, timeout=20) as response, archive.open("wb") as f:
            while chunk := response.read(512 * 1024):
                _check(cancel)
                f.write(chunk)
                if f.tell() > 64 * 1024**2:
                    raise RuntimeError(f"{name} 下载大小异常")
                progress(f"正在下载 {name} · {f.tell()/1024**2:.1f} MiB")
        if _digest(archive) != digest:
            raise RuntimeError(f"{name} 下载校验失败")
        _check(cancel)
        if name == "mpv":
            tar = Path(os.environ.get("SystemRoot", "C:/Windows")) / "System32" / "tar.exe"
            result = subprocess.run([str(tar), "-xf", str(archive), "mpv.exe"], cwd=tmp,
                                    capture_output=True, timeout=45, creationflags=FLAGS)
            if result.returncode:
                raise RuntimeError("无法解压 mpv，请检查 Windows tar.exe 是否支持 7z")
        else:
            with zipfile.ZipFile(archive) as z, exe.open("wb") as f:
                with z.open(next(n for n in z.namelist() if n.endswith("/uv.exe"))) as src:
                    shutil.copyfileobj(src, f)
        if _digest(exe) != binary_digest:
            raise RuntimeError(f"{name} 解压校验失败")
        _check(cancel)
        if not dest.exists() or _digest(dest) != binary_digest:
            os.replace(exe, dest)
    return dest


def environment(route):
    return ROOT / (".venv-align" if route == "align" else ".venv-whisperx")


def _run(cmd, env, cancel, log, timeout):
    _check(cancel)
    with log.open("ab") as f, subprocess.Popen(
        cmd, env=env, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT,
        creationflags=FLAGS,
    ) as proc:
        deadline = time.monotonic() + timeout
        while proc.poll() is None:
            if cancel.wait(.2) or time.monotonic() > deadline:
                if sys.platform == "win32":
                    kill = Path(os.environ["SystemRoot"]) / "System32" / "taskkill.exe"
                    try:
                        subprocess.run([str(kill), "/PID", str(proc.pid), "/T", "/F"],
                                       capture_output=True, timeout=5, creationflags=FLAGS)
                    except (OSError, subprocess.TimeoutExpired):
                        pass
                if proc.poll() is None:
                    proc.kill()
                _check(cancel)
                raise TimeoutError(f"安装超时，日志见 {log}")
        f.write(f"\nexit={proc.returncode}\n".encode())
    if proc.returncode:
        with log.open("rb") as f:
            f.seek(max(0, log.stat().st_size - 800))
            detail = f.read().decode("utf8", "replace")
        raise RuntimeError(f"安装失败，日志见 {log}\n{detail}")


def install(route, requirements, cancel, progress):
    target = environment(route)
    python = target / "Scripts" / "python.exe"
    uv = ensure_tool(UV, cancel, progress)
    env = {k:v for k,v in os.environ.items() if not k.startswith(("UV_", "PIP_", "PYTHON"))}
    env.update(UV_CACHE_DIR=str(ROOT / "uv-cache"), UV_PYTHON_INSTALL_DIR=str(ROOT / "python"),
               UV_PYTHON_BIN_DIR=str(ROOT / "bin"), PYTHONUTF8="1")
    lock = ROOT / (route + ".lock")
    with lock.open("wb") as handle:
        import msvcrt
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError("另一个窗口正在安装该环境") from exc
        log = ROOT / (route + "-install.log")
        base = [str(uv), "--no-config"]
        if not python.exists():
            progress("正在准备独立 Python 3.12 环境…")
            _run(base + ["venv", "--managed-python", "--python", "3.12", "--no-project", str(target)],
                 env, cancel, log, 600)
        progress("正在下载并安装处理组件，首次安装可能需要几分钟…")
        _run(base + ["pip", "install", "--python", str(python), "-r", str(requirements), *PINS[route]],
             env, cancel, log, 1800)
        progress("正在验证运行环境…")
        check = ("import sys;sys.path.insert(0,sys.argv[1]);from runtime_doctor import diagnose;"
                 "d=diagnose(sys.argv[2]);print(d['text']);sys.exit(int(not d['ok']))")
        _run([str(python), "-I", "-X", "utf8", "-c", check, str(Path(__file__).parent), route],
             env, cancel, log, 180)
        return str(python)
