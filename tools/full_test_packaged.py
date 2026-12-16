"""Run the packaged processing backend end-to-end, without a GUI or alignment caches."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from PyInstaller.archive.readers import CArchiveReader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.benchmark_asr import read_srt
from subtitle_delivery import plan_output
from tools.regression_subtitles import evaluate


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    args = parser.parse_args()
    root = args.work_dir.resolve()
    bundle = root / "packaged-backend"
    bundle.mkdir(parents=True, exist_ok=False)
    archive = CArchiveReader(str(args.exe))
    names = {key.replace("\\", "/"): key for key in archive.toc}
    from backend_manifest import BACKEND_FILES, MANIFEST, verify_bundle
    required = [*BACKEND_FILES, MANIFEST]
    bundle_hashes = {}
    for name in required:
        payload = archive.extract(names[name])
        path = bundle / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        bundle_hashes[name] = hashlib.sha256(payload).hexdigest()
    verify_bundle(bundle)
    cases = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    if not cases or any(not case["id"] or Path(case["id"]).name != case["id"] or case["id"] in (".", "..")
                        for case in cases):
        parser.error("需要有效的样本清单和独立目录名")
    report = {"exe": str(args.exe.resolve()), "exe_sha256": digest(args.exe),
              "execution": "packaged_backend_cli", "cache_policy": "fresh output; refresh enabled; no inference cache",
              "bundle_sha256": bundle_hashes, "results": []}
    save(root / "report.json", report)
    for case in cases:
        folder = root / case["id"]
        folder.mkdir(parents=True, exist_ok=True)
        output = folder / "output.mp4"
        plan = plan_output(case["video"], output)
        if plan.srt.exists() or plan.current_report().exists():
            raise RuntimeError("Output already exists; refusing to reuse it")
        temporary = folder / "temp"
        temporary.mkdir(exist_ok=False)
        environment = os.environ.copy()
        environment.update(TEMP=str(temporary), TMP=str(temporary), PYTHONUNBUFFERED="1",
                           PYTHONUTF8="1", SUBTITLE_WORK_CACHE=str(folder / "cache"))
        command = [sys.executable, "-u", str(bundle / "subtitle_sync.py"),
                   "--video", case["video"], "--lyrics", case["lyrics"], "--output", str(output),
                   "--model", "lyrics-mms-tifa", "--audio-source", case.get("audio_source", "vocals"),
                   "--no-burn", "--refresh-transcript"]
        record = {"case": case["id"], "status": "running", "command": command,
                  "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                  "video": case["video"], "lyrics": case["lyrics"],
                  "video_sha256": digest(case["video"]), "lyrics_sha256": digest(case["lyrics"]),
                  "runtime_python": sys.executable, "run_mode": "full_from_video"}
        report["results"].append(record)
        save(root / "report.json", report)
        started = time.monotonic()
        print(f"START {case['id']}", flush=True)
        with (folder / "run.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, cwd=bundle, env=environment, stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            record["pid"] = process.pid
            save(root / "report.json", report)
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(f"[{case['id']}] {line}", end="", flush=True)
                # The alignment report records the exact audio digest, including on cache hits.
            record["exit_code"] = process.wait()
        record["elapsed_seconds"] = round(time.monotonic() - started, 3)
        if record["exit_code"] == 0:
            generated = output.with_suffix(".srt")
            alignment = json.loads(plan.current_report().read_text(encoding="utf-8"))
            engine = alignment["acoustic_alignment"]
            record.update(status="complete", profile=engine["profile"], models=engine["models"],
                audio_sha256=engine["audio_sha256"],
                precision=engine["precision"], generated_srt=str(generated), generated_srt_sha256=digest(generated),
                reference_srt=case["reference"], reference_sha256=digest(case["reference"]),
                metrics=evaluate(read_srt(generated), read_srt(Path(case["reference"]))))
            save(folder / "metrics.json", record["metrics"])
            print("RESULT " + json.dumps({k:v for k,v in record["metrics"].items() if k != "rows"}, ensure_ascii=False), flush=True)
        else:
            record["status"] = "failed"
        save(root / "report.json", report)
    return 0 if all(row["status"] == "complete" and row["metrics"]["initial_pass"]
                    for row in report["results"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
