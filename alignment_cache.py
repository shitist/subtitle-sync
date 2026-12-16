"""Content-addressed media cache. No GUI dependencies or model imports."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

from lyric_alignment.resources import cache_root, sha256

_BUCKET = re.compile("[0-9a-f]{64}")


def root():
    return Path(os.environ.get("SUBTITLE_WORK_CACHE") or cache_root()) / "processing-v1"


def cache_limit():
    return max(0, int(os.getenv("SUBTITLE_CACHE_MB", "4096"))) * 1024**2


def _buckets():
    path = root()
    if not path.is_dir():
        return
    for child in path.iterdir():
        if (_BUCKET.fullmatch(child.name) and child.is_dir() and child.resolve().parent == path.resolve()
                and not child.is_symlink() and not child.is_junction() and (child/".subtitle-cache").is_file()):
            yield child


def _size(folder):
    total = 0
    for path in folder.rglob("*"):
        try:
            if path.is_file() and not path.is_symlink():
                total += path.stat().st_size
        except OSError:
            continue
    return total


def cache_info():
    return {"path": str(root()), "bytes": sum(_size(b) for b in _buckets()), "limit": cache_limit()}


@contextmanager
def _lock(bucket):
    # OS-owned byte lock also releases after abrupt process termination.
    lock = bucket.parent / (bucket.name + ".lock")
    with lock.open("a+b") as f:
        f.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def clear_cache(*, keep_bytes=0):
    entries = []
    for folder in _buckets():
        try:
            entries.append(((folder/".subtitle-cache").stat().st_mtime_ns, folder, _size(folder)))
        except OSError:
            continue
    total = sum(e[2] for e in entries)
    freed = 0
    for stamp, folder, size in sorted(entries):
        if total-freed <= keep_bytes:
            break
        try:
            with _lock(folder):
                if (folder/".subtitle-cache").stat().st_mtime_ns != stamp:
                    continue
                if folder.resolve().parent != root().resolve() or folder.is_symlink() or folder.is_junction():
                    continue
                shutil.rmtree(folder)
                freed += size
        except OSError:
            continue
    return freed


@contextmanager
def working_cache(key):
    if not _BUCKET.fullmatch(key):
        raise ValueError("音频缓存标识无效")
    if not cache_limit():
        with tempfile.TemporaryDirectory(prefix="subtitle_audio_") as tmp:
            yield Path(tmp)
        return
    bucket = root() / key
    bucket.parent.mkdir(parents=True, exist_ok=True)
    with _lock(bucket):
        bucket.mkdir(exist_ok=True)
        if bucket.is_symlink() or bucket.is_junction() or bucket.resolve().parent != root().resolve():
            raise ValueError("缓存目录指向了外部位置")
        (bucket / ".subtitle-cache").touch()
        yield bucket
    try:
        clear_cache(keep_bytes=cache_limit())
    except OSError:
        pass


def package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def separation_profile(helpers):
    return {"id": helpers.DEMUCS_PROFILE, "model": "htdemucs", "shifts": 1, "seed": 0,
            "demucs": package_version("demucs"), "torch": package_version("torch")}


def cache_key(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def cached_audio(folder, name, identity, producer, *, refresh=False):
    from review_project import write_json
    wav, index = folder / (name + ".wav"), folder / (name + ".json")
    if not refresh and wav.is_file() and index.is_file():
        try:
            saved = json.loads(index.read_text(encoding="utf8"))
            if saved["identity"] == identity and sha256(wav) == saved["audio_sha256"]:
                print(f"    复用{'分离人声' if name == 'vocals' else '原始音轨'}缓存", flush=True)
                return wav, saved["audio_sha256"], True
        except (KeyError, TypeError, OSError, ValueError):
            pass
    with tempfile.TemporaryDirectory(dir=folder, prefix="prepare-") as tmp:
        result = producer(Path(tmp))
        if not result.is_file() or result.stat().st_size <= 44:
            raise ValueError(f"音频为空或缺失：{result.name}")
        digest = sha256(result)
        os.replace(result, wav)
        write_json(index, {"identity": identity, "audio_sha256": digest})
    return wav, digest, False
