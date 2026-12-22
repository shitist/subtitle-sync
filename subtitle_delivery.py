"""Shared output planning, job events and recoverable subtitle exports."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
import traceback
import uuid
from collections import Counter
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from pathlib import Path


VIDEO_EXTENSIONS = {".mp4", ".mkv", ".avi", ".mov", ".flv", ".webm", ".m4v"}
OUTPUT_EXTENSIONS = {".mp4", ".mkv", ".webm"}
EVENT_PREFIX = "SUBTITLESYNC_EVENT "
JOB_STATUSES = ("success", "draft", "failed", "skipped", "cancelled")


def _directory(path):
    if path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction()):
        raise ValueError(f"项目目录不能是链接：{path}")
    path.mkdir(parents=True, exist_ok=True)


def _owned_dir(path, parent, marker):
    return (path.is_dir() and not path.is_symlink() and path.resolve() == parent.resolve() / path.name
            and (path / marker).is_file() and not (path / marker).is_symlink())


def _hide(path):
    if os.name == "nt":
        import ctypes
        from stat import FILE_ATTRIBUTE_HIDDEN
        attrs = path.stat().st_file_attributes
        if not attrs & FILE_ATTRIBUTE_HIDDEN:
            if not ctypes.windll.kernel32.SetFileAttributesW(str(path), attrs | FILE_ATTRIBUTE_HIDDEN):
                raise ctypes.WinError()


def _read_object(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def _recorded_digest(path):
    metadata = _read_object(path).get("metadata")
    return metadata.get("video_sha256") if isinstance(metadata, dict) else None


@dataclass(frozen=True)
class OutputPlan:
    video: Path
    no_burn: bool

    @property
    def srt(self) -> Path:
        return self.video.with_suffix(".srt")

    @property
    def root(self):
        stem = self.video.stem
        if stem in (".", "..") or stem.rstrip(". ") != stem or re.fullmatch("[a-fA-F0-9]{16}", stem):
            stem = "project-" + hashlib.sha256(stem.encode()).hexdigest()[:24]
        return self.video.parent / ".subtitle-sync" / stem

    @property
    def legacy_root(self):
        name = os.path.normcase(self.video.with_suffix(".delivery.json").name)
        return self.root.parent / hashlib.sha256(name.encode()).hexdigest()[:16]

    def prepare(self):
        _directory(self.root.parent)
        _hide(self.root.parent)
        _directory(self.root)

    @contextmanager
    def lock(self):
        with ExitStack() as stack:
            stack.enter_context(_lock(self.root / "output.lock"))
            if self.legacy_root.is_dir():
                _directory(self.legacy_root)
                stack.enter_context(_lock(self.legacy_root / "output.lock"))
            yield

    def existing(self, name):
        path = self.root / name
        legacy = self.video.with_suffix("." + name)
        return legacy if not path.exists() and legacy.is_file() else path

    @property
    def report(self) -> Path:
        return self.root / "alignment.json"

    @property
    def manifest(self) -> Path:
        return self.root / "delivery.json"

    @property
    def review(self):
        return self.root / "review.json"

    def current_report(self, video=None):
        """Use the same draft selection for review, re-export and the report menu."""
        selected = self.existing("alignment.json")
        newest = selected.stat().st_mtime_ns if selected.is_file() else 0
        # Old builds stored drafts under a run ID in the hash-based project.
        candidates = [(self.root / "draft" / self.manifest.name, self.report.name)]
        old = self.video.with_suffix(".delivery.json")
        for folder in self.legacy_root.glob("*"):
            if re.fullmatch("[0-9a-f]{32}", folder.name):
                candidates.append((folder / old.name, self.video.with_suffix(".alignment.json").name))
        for manifest, name in candidates:
            try:
                stamp = manifest.stat().st_mtime_ns
            except OSError:
                continue
            report = manifest.with_name(name)
            if stamp < newest or not report.is_file():
                continue
            data = _read_object(manifest)
            if data.get("status") == "draft" and (not video or (
                    isinstance(data.get("input"), str) and _identity(data["input"]) == _identity(video))):
                selected, newest = report, stamp
        return selected

    def is_draft(self, report):
        path = Path(report)
        manifest = (path.with_name(self.manifest.name) if path.name == self.report.name
                    else path.with_name(self.video.with_suffix(".delivery.json").name))
        return _read_object(manifest).get("status") == "draft"

    def import_legacy(self, names, protected=()):
        """On the next write only, relocate recognized sidecars without replacing newer state."""
        signatures = {
            "alignment.json": ("summary",), "delivery.json": ("run_id", "outputs", "status"),
            "review.json": ("ids", "edits", "schema"), "review.previous.json": ("ids", "edits", "schema"),
            "whisper.json": ("metadata", "segments"), "ocr.json": ("metadata", "frames"),
            "speech.json": ("metadata", "transcript"),
        }
        for name in names:
            old = self.video.with_suffix("." + name)
            dest = self.root / name
            if dest.exists() or dest.is_symlink() or not old.is_file() or old.is_symlink():
                continue
            if any(_aliases(old, source) for source in protected):
                continue
            data = _read_object(old)
            if not all(k in data for k in signatures[name]):
                continue
            if name == "alignment.json" and not any(k in data for k in ("subtitles", "items", "lines")):
                continue
            old.rename(dest)


def plan_output(video, output=None, *, no_burn=False, default_dir=None) -> OutputPlan:
    video = Path(video)
    if output is None:
        folder = Path(default_dir) if default_dir is not None else video.parent
        output = folder / f"{video.stem}_subtitled.mp4"
    destination = Path(output).absolute()
    if not no_burn and destination.suffix.lower() not in OUTPUT_EXTENSIONS:
        raise ValueError(f"硬字幕输出须为 MP4、MKV 或 WebM: {destination}")
    return OutputPlan(destination, no_burn)


def batch_plans(video_dir, output_dir=None, *, no_burn=False):
    video_dir = Path(video_dir).absolute()
    folder = Path(output_dir).absolute() if output_dir is not None else video_dir / "output"
    videos = sorted(p for p in video_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
                    and not _generated_video(p))
    counts = Counter(video.stem.casefold() for video in videos)
    reserved = {f"{video.stem}_subtitled".casefold() for video in videos}
    existing_videos = {_identity(video) for video in videos}
    assigned = set()
    for video in videos:
        stem = f"{video.stem}_subtitled"
        if counts[video.stem.casefold()] > 1:
            stem = f"{video.stem}.{video.suffix[1:].lower()}_subtitled"
            while stem.casefold() in reserved or stem.casefold() in assigned:
                stem += "_"
        while _identity(folder / f"{stem}.mp4") in existing_videos or stem.casefold() in assigned:
            stem += "_"
        assigned.add(stem.casefold())
        yield video, plan_output(video, folder / f"{stem}.mp4", no_burn=no_burn)


def _generated_video(path):
    try:
        plan = OutputPlan(path, False)
        manifest = _read_object(plan.existing("delivery.json"))
        output = manifest.get("generated_video") or manifest["outputs"].get("video")
        return bool(output and _identity(path) == _identity(output))
    except (OSError, ValueError, KeyError, AttributeError, TypeError):
        return False


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            handle.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class JobCancelled(Exception):
    """The caller requested that the current task stop."""


class CommandError(RuntimeError):
    def __init__(self, label, command, returncode, stdout="", stderr="", log=None):
        job = _JOB.get()
        self.input = job.input if job else None
        self.stage = job.stage if job else None
        self.returncode = returncode
        self.command = tuple(command)
        self.stdout = stdout or ""
        self.stderr = stderr or ""
        self.log = log
        prefix = f"{label}（子进程退出码 {returncode}）" if returncode is not None else label
        detail = self.stderr.strip().splitlines()
        super().__init__(f"{prefix}: {detail[-1]}" if detail else prefix)


@dataclass(frozen=True)
class ItemResult:
    input: str
    status: str
    stage: str | None = None
    exit_code: int | None = None
    message: str | None = None
    outputs: dict[str, str] = field(default_factory=dict)
    run_dir: str | None = None
    error_log: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class _Job:
    input: str
    cancel_file: Path | None
    stage: str | None = None
    run: OutputRun | None = None
    announce: bool = True


_JOB = ContextVar("subtitle_job", default=None)


def _event(kind, **fields):
    print(EVENT_PREFIX + json.dumps({"type": kind, **fields}, ensure_ascii=False), flush=True)


def check_cancelled():
    job = _JOB.get()
    if job is not None and job.cancel_file is not None and job.cancel_file.exists():
        raise JobCancelled("已取消处理")


def stage(key, label=None, current=None, total=None):
    job = _JOB.get()
    if job is not None:
        job.stage = key
        check_cancelled()
        if job.announce:
            _event("stage", input=job.input, stage=key, label=label, current=current, total=total)


def job_error_log():
    job = _JOB.get()
    return job.run.checkpoint("error.log") if job and job.run and job.run.folder.is_dir() else None


def _failed_result(job, error, status):
    outputs = job.run.available() if job.run else {}
    log = job_error_log()
    if log:
        try:
            with log.open("a", encoding="utf-8") as handle:
                handle.write("".join(traceback.format_exception(error)))
        except OSError:
            log = None
    if isinstance(error, CommandError):
        if error.log is not None:
            log = error.log
        else:
            print(error.stderr, file=sys.stderr, flush=True)
    return ItemResult(job.input, status, job.stage, getattr(error, "returncode", None),
                      str(error), outputs, str(job.run.folder) if job.run else None, str(log) if log else None)


def run_item(video, action, *, cancel_file=None, skip=None):
    job = _Job(str(Path(video).absolute()), Path(cancel_file) if cancel_file is not None else None)
    token = _JOB.set(job)
    try:
        stage("preflight", "检查输入和输出")
        if skip:
            result = ItemResult(job.input, "skipped", job.stage, message=skip)
        else:
            result = action()
            if not isinstance(result, ItemResult):
                result = ItemResult(job.input, "success", job.stage)
    except (JobCancelled, KeyboardInterrupt) as error:
        result = _failed_result(job, error, "cancelled")
    except Exception as error:
        result = _failed_result(job, error, "failed")
    finally:
        _JOB.reset(token)
    if result.message:
        print(f"  {Path(result.input).name}: {result.message}", flush=True)
    _event("item_result", result=result.to_dict())
    return result


def run_batch(entries, process, *, cancel_file=None, retry_results=None):
    items = []
    if retry_results is not None:
        previous = json.loads(Path(retry_results).read_text(encoding="utf-8-sig"))
        retry = {item["input"] for item in previous["items"] if item.get("status") in {"failed", "cancelled"}}
        entries = [entry for entry in entries if str(entry[0].absolute()) in retry]
    cancelled = False
    for video, plan, extra, skip in entries:
        if cancelled:
            item = ItemResult(str(video.absolute()), "cancelled", message="处理队列已取消")
            _event("item_result", result=item.to_dict())
        else:
            item = run_item(video, lambda: process(video, plan, extra), cancel_file=cancel_file, skip=skip)
            cancelled = item.status == "cancelled"
        items.append(item)
    counts = {status: sum(item.status == status for item in items) for status in JOB_STATUSES}
    if cancelled:
        code = 130
    elif not items or counts["failed"] or counts["skipped"]:
        code = 1
    else:
        code = 2 if counts["draft"] else 0
    result = {"items": [item.to_dict() for item in items], "counts": counts, "exit_code": code}
    if not items:
        result["message"] = "没有可处理的视频文件"
    _event("batch_result", result=result)
    return result


def result_exit_code(item):
    return {"success": 0, "failed": 1, "skipped": 1, "draft": 2, "cancelled": 130}[item.status]


def _identity(path):
    return os.path.normcase(str(Path(path).resolve()))


def _aliases(first, second):
    if _identity(first) == _identity(second):
        return True
    try:
        return first.samefile(second)
    except OSError:
        return False


def reject_conflicts(outputs, inputs):
    for path in outputs:
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError(f"输出路径已被占用: {path}")
        for source in inputs:
            if _aliases(path, source):
                raise ValueError(f"输出路径与输入冲突: {path}")


def _snapshot(path):
    try:
        info = path.stat()
    except FileNotFoundError:
        return None
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _link_or_copy(source, destination):
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


@contextmanager
def _lock(path):
    with path.open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise ValueError(f"同一输出正在处理: {path.parent}") from error
        else:
            import fcntl
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                raise ValueError(f"同一输出正在处理: {path.parent}") from error
        yield


class OutputRun:
    """Stage files on the destination volume and commit a manifest last."""

    def __init__(self, plan: OutputPlan, inputs=()):
        self.plan = plan
        self.inputs = tuple(Path(path).absolute() for path in inputs)
        self.destinations = {key: getattr(plan, key) for key in ("srt", "report", "video", "manifest")
                             if key != "video" or not plan.no_burn}
        self.root = plan.root
        self.pending = self.root / "pending.json"
        self.run_id = uuid.uuid4().hex
        self.folder = self.root / self.run_id
        self.video = self.folder / plan.video.name
        self.srt = self.folder / plan.srt.name
        self.report = self.folder / plan.report.name
        self.input = str(self.inputs[0]) if self.inputs else ""
        self._lock_context = None
        self._job_token = None

    def __enter__(self):
        self.plan.prepare()
        self._lock_context = self.plan.lock()
        self._lock_context.__enter__()
        try:
            old = self.plan.legacy_root
            if (old / "pending.json").is_file():
                self._recover(legacy=True)
            reject_conflicts(self.destinations.values(), self.inputs)
            if self.pending.is_file():
                self._recover()
            for path in self.inputs:
                if not path.is_file():
                    raise FileNotFoundError(f"输入文件不存在: {path}")
            self.plan.import_legacy(("alignment.json", "delivery.json", "whisper.json", "ocr.json",
                                     "speech.json", "review.json", "review.previous.json"), self.inputs)
            self.before = {path: _snapshot(path) for path in (*self.inputs, *self.destinations.values(),
                                                              self.plan.review)}
            self.folder.mkdir()
            (self.folder / ".run").touch()
            job = _JOB.get()
            if job is None:
                job = _Job(self.input, None, stage="preflight", announce=False)
                self._job_token = _JOB.set(job)
            job.run = self
            return self
        except BaseException:
            self._lock_context.__exit__(*sys.exc_info())
            raise

    def __exit__(self, *exception):
        try:
            if self._job_token is not None and exception[1] is not None:
                _failed_result(_JOB.get(), exception[1], "failed")
        finally:
            if self._job_token is not None:
                _JOB.reset(self._job_token)
            self._lock_context.__exit__(*exception)

    def checkpoint(self, name):
        return self.folder / name

    @contextmanager
    def workspace(self, name):
        folder = self.folder / name
        folder.mkdir()
        yield folder

    def available(self):
        # An interrupted encoder may leave a nonempty, incomplete container.
        return {key: str(path) for key, path in (("srt", self.srt), ("report", self.report))
                if path.is_file() and path.stat().st_size}

    def _recover(self, legacy=False):
        root = self.plan.legacy_root if legacy else self.root
        pending = root / "pending.json"
        journal = json.loads(pending.read_text(encoding="utf-8"))
        run_id = journal.get("run_id") if isinstance(journal, dict) else None
        if not isinstance(run_id, str) or len(run_id) != 32 or any(c not in "0123456789abcdef" for c in run_id):
            raise ValueError(f"无法识别未完成的运行记录：{pending}")
        video = self.plan.video
        report = video.with_suffix(".alignment.json") if legacy else self.plan.report
        manifest_path = video.with_suffix(".delivery.json") if legacy else self.plan.manifest
        targets = [self.plan.srt, report, manifest_path, *(video.with_suffix(ext) for ext in OUTPUT_EXTENSIONS)]
        if not legacy and not journal.get("draft"):
            targets.append(self.plan.review)
        if video.suffix.lower() in OUTPUT_EXTENSIONS:
            targets.append(video)
        if not legacy and journal.get("draft"):
            _directory(root / "draft")
            targets = [root / "draft" / p.name for p in targets]
            manifest_path = root / "draft" / manifest_path.name
        allowed = {p.name: p for p in targets}
        records = journal.get("files")
        if not isinstance(records, list) or not records or any(
                not isinstance(r, dict) or r.get("name") not in allowed or type(r.get("had_original")) is not bool
                for r in records):
            raise ValueError(f"未完成的导出清单与输出文件不符：{pending}")
        reject_conflicts([allowed[r["name"]] for r in records], self.inputs)
        backup = root / run_id / "previous"
        promotion = root / run_id / "promotion"
        if _read_object(manifest_path).get("run_id") != run_id:
            for record in reversed(journal["files"]):
                name = record["name"]
                destination = allowed[name]
                if (promotion / name).is_file():
                    continue
                if record["had_original"]:
                    restore = backup / f"{name}.restore"
                    if not restore.is_file():
                        if not (backup / name).is_file():
                            raise OSError(f"缺少恢复文件，保留恢复记录：{name}")
                        _link_or_copy(backup / name, restore)
                    os.replace(restore, destination)
                else:
                    destination.unlink(missing_ok=True)
        pending.unlink()

    def _manifest(self, status, outputs):
        old = _read_object(self.plan.manifest)
        prior = old.get("outputs")
        generated = outputs.get("video") or old.get("generated_video")
        if not generated and isinstance(prior, dict):
            generated = prior.get("video")
        return {"schema": 1, "run_id": self.run_id, "input": self.input, "status": status,
                "outputs": outputs, "generated_video": generated, "run_dir": str(self.root)}

    def commit(self, *, status="success", artifacts=("srt", "report", "video")):
        check_cancelled()
        if self.plan.no_burn:
            artifacts = tuple(key for key in artifacts if key != "video")
        for key in artifacts:
            staged = self.folder / self.plan.review.name if key == "review" else getattr(self, key)
            if not staged.is_file() or not staged.stat().st_size:
                raise OSError(f"缺少导出文件: {staged}")
        reject_conflicts(self.destinations.values(), self.inputs)
        for path, snapshot in self.before.items():
            if _snapshot(path) != snapshot:
                raise OSError(f"处理期间文件已修改，保留本次临时结果: {path}")

        paths = {key: self.destinations[key] for key in (*artifacts, "manifest")}
        draft = status == "draft"
        if draft:
            _directory(self.root / "draft")
            paths = {key: self.root / "draft" / path.name for key, path in paths.items()}
            reject_conflicts(paths.values(), self.inputs)
        outputs = {key: str(path) for key, path in paths.items() if key != "review"}
        atomic_json(self.folder / self.plan.manifest.name, self._manifest(status, outputs))
        backup = self.folder / "previous"
        promotion = self.folder / "promotion"
        promotion.mkdir(exist_ok=True)
        files = [{"name": path.name, "had_original": path.is_file()} for path in paths.values()]
        for record, path in zip(files, paths.values()):
            name = record["name"]
            if record["had_original"]:
                backup.mkdir(exist_ok=True)
                saved = backup / name
                shutil.copy2(path, saved)
                _link_or_copy(saved, backup / f"{name}.restore")
            _link_or_copy(self.folder / name, promotion / name)
        check_cancelled()
        atomic_json(self.pending, {"run_id": self.run_id, "files": files, "draft": draft})
        try:
            for path in paths.values():
                os.replace(promotion / path.name, path)
        except BaseException:
            self._recover()
            raise
        self.pending.unlink()
        try:
            for path in paths.values():
                (self.folder / path.name).unlink(missing_ok=True)
                (backup / f"{path.name}.restore").unlink(missing_ok=True)
            self._finish_files(backup, draft)
        except OSError as error:
            print(f"已保存输出，整理项目文件时遇到问题：{error}", file=sys.stderr)
        return outputs

    def _finish_files(self, backup, draft):
        """Rotate only after the new manifest is committed and recovery has ended."""
        if self.pending.exists():
            return
        slot = self.root / "backup"
        if not draft and backup.is_dir():
            (backup / ".backup").touch()
            if slot.exists():
                if not _owned_dir(slot, self.root, ".backup"):
                    raise OSError(f"备份目录已占用：{slot}")
                slot.rename(self.folder / "retired")
            try:
                backup.rename(slot)
            except OSError:
                if (self.folder / "retired").exists():
                    (self.folder / "retired").rename(slot)
                raise
        prior = self.root / "draft"
        if _owned_dir(prior, self.root, self.plan.manifest.name):
            data = _read_object(prior / self.plan.manifest.name)
            if data.get("status") == "draft" and data.get("input") == self.input:
                if draft:
                    data = _read_object(backup / self.plan.manifest.name)
                else:
                    for name in (self.plan.srt.name, self.plan.report.name, self.plan.manifest.name):
                        (prior / name).unlink(missing_ok=True)
                outputs = data.get("outputs")
                for ext in OUTPUT_EXTENSIONS:
                    video = prior / self.plan.video.with_suffix(ext).name
                    if draft and (self.folder / "previous" / video.name).exists():
                        continue
                    if isinstance(outputs, dict) and str(video) == outputs.get("video"):
                        video.unlink(missing_ok=True)
                if not any(prior.iterdir()):
                    prior.rmdir()
        for folder in self.root.iterdir():
            if not re.fullmatch("[a-f0-9]{32}", folder.name):
                continue
            if (folder == self.folder or not draft) and _owned_dir(folder, self.root, ".run"):
                shutil.rmtree(folder, ignore_errors=True)
        if not draft:
            self._clean_legacy_runs()

    def _clean_legacy_runs(self):
        """Old runs had no ownership marker. Only remove individually verified artifacts."""
        old = self.plan.legacy_root
        if not old.is_dir() or (old / "pending.json").exists():
            return
        report_name = self.plan.video.with_suffix(".alignment.json").name
        manifest_name = self.plan.video.with_suffix(".delivery.json").name
        digest = _recorded_digest(self.plan.report)
        for run in old.iterdir():
            if not re.fullmatch("[a-f0-9]{32}", run.name) or run.resolve() != old.resolve() / run.name:
                continue
            if not run.is_dir() or (run / "pending.json").exists() or not any(run.iterdir()):
                continue
            previous = run / "previous"
            if _owned_dir(previous, run, manifest_name) and (self.root / "backup" / ".backup").is_file():
                manifest = _read_object(previous / manifest_name)
                outputs = manifest.get("outputs")
                if isinstance(outputs, dict) and outputs.get("report") == str(self.plan.video.with_suffix(".alignment.json")):
                    for name in (report_name, manifest_name, self.plan.srt.name, self.plan.video.name):
                        (previous / name).unlink(missing_ok=True)
                    if not any(previous.iterdir()):
                        previous.rmdir()
            if digest:
                checkpoint = run / "acoustic.pending.json"
                if _recorded_digest(checkpoint) == digest:
                    checkpoint.unlink(missing_ok=True)
                if (run / "error.log").is_file() and not (run / manifest_name).exists():
                    report = run / report_name
                    if _recorded_digest(report) == digest:
                        for name in (self.plan.video.name, self.plan.srt.name, report_name, "error.log"):
                            (run / name).unlink(missing_ok=True)
            if not any(run.iterdir()):
                run.rmdir()

    def publish_draft(self, *, artifacts=("srt", "report")):
        return self.commit(status="draft", artifacts=artifacts)

    def make_result(self, status, outputs, message=None):
        job = _JOB.get()
        return ItemResult(self.input, status, job.stage if job else None, message=message,
                          outputs=outputs, run_dir=str(self.root))


def timeline_warnings(items):
    """Validate raw order and SRT millisecond order, retaining genuine overlaps."""
    warnings = []
    prior_start = prior_ms = -1
    latest_end_ms, latest_index = -1, 0
    for index, item in enumerate(items, 1):
        start, end = item.start, item.end
        if not (isinstance(start, (int, float)) and isinstance(end, (int, float))
                and math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
            raise ValueError(f"字幕第 {index} 条的起止时间无效")
        start_ms, end_ms = round(start * 1000), round(end * 1000)
        if start < prior_start or start_ms < prior_ms:
            raise ValueError(f"字幕第 {index} 条的起点早于前一条")
        if start_ms == end_ms:
            warnings.append({"cue": index, "type": "rounded_minimum_duration"})
            end_ms = start_ms + 1
        if start_ms < latest_end_ms:
            warnings.append({"cue": index, "other_cue": latest_index, "type": "overlapping_cues"})
        if latest_end_ms < end_ms:
            latest_end_ms, latest_index = end_ms, index
        prior_start, prior_ms = start, start_ms
    return warnings
