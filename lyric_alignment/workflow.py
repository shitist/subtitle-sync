"""Application integration: paired lyrics in, Chinese SRT and one report out."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

from . import PROFILE, COARSE_PROFILE
from .resources import MMS_REVISION, TIFA_COMMIT, UNIDIC_VERSION

SCHEMA = 1


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def cache_metadata(video: Path, source_lines: list[str], audio_source: str, fingerprint) -> dict:
    import unicodedata
    from .numbers import RULES_VERSION, number_spans
    metadata = {
        "schema": SCHEMA, "profile": PROFILE,
        "video": fingerprint(video), "audio_source": audio_source,
        "source_sha256": hashlib.sha256(json.dumps(source_lines, ensure_ascii=False).encode("utf-8")).hexdigest(),
        "mms_revision": MMS_REVISION, "tifa_code": TIFA_COMMIT,
        "unidic": UNIDIC_VERSION,
        "precision": "float32", "timeline": "copyts-start-at-zero-aresample-v1",
    }
    if any(number_spans(unicodedata.normalize("NFKC", line)) for line in source_lines):
        metadata["numeric_readings"] = RULES_VERSION
    return metadata


def valid_result(result: dict, count: int) -> bool:
    try:
        lines = result["lines"]
        duration = result["duration"]
        starts = [row["start"] for row in lines if row["start"] is not None]
        return math.isfinite(duration) and duration > 0 and len(lines) == count and starts == sorted(starts) and all(
            item["line_id"] == index
            and (
                item["stage"] == "unresolved" and item["start"] is None and item["end"] is None
                and "g2p_unresolved" in item.get("flags", [])
                or item["stage"] in {"refined", "coarse_only"}
                and isinstance(item["start"], (int, float)) and isinstance(item["end"], (int, float))
                and math.isfinite(item["start"]) and math.isfinite(item["end"])
                and round(item["start"] * 1000) < round(item["end"] * 1000)
                and 0 <= item["start"] < item["end"] <= duration + 0.05
            )
            for index, item in enumerate(lines)
        )
    except (KeyError, TypeError, ValueError):
        return False


def _missing_onset_checks(result: dict) -> bool:
    if "mms_onset_checks" in result:
        return False
    from .core import LineSpan, stretched_lines
    return bool(result.get("mms_onset_repairs") or
                stretched_lines([LineSpan(**row) for row in result.get("coarse", [])]))


def load_cache(path: Path, expected: dict, count: int) -> dict | None:
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        result = saved["acoustic_alignment"]
        if (any("error" in w for w in result.get("windows", []))
                or result.get("cache_stats", {}).get("endpoint_windows", {}).get("errors")
                or any("error" in attempt for check in result.get("endpoint_checks", [])
                       for attempt in check.get("context_attempts", []))):
            return None
        if "video_sha256" in expected and (not result.get("audio_sha256")
                or saved.get("audio_sha256") != result["audio_sha256"]):
            return None
        # Previous profiles did not score individual endpoints. Only reusable
        # frames and windows can be carried forward, never the final intervals.
        if (saved["metadata"] == expected and result["profile"] == PROFILE and valid_result(result, count)
                and not _missing_onset_checks(result)):
            return result
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    return None


def load_coarse_cache(path: Path, expected: dict) -> dict | None:
    """Reuse the same acoustic stage across local-refiner revisions."""
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        old = {k: v for k, v in saved["metadata"].items() if k != "profile"}
        new = {k: v for k, v in expected.items() if k != "profile"}
        result = saved["acoustic_alignment"]
        if old != new or result["models"]["coarse_revision"] != MMS_REVISION:
            return None
        if (result.get("coarse_profile") == COARSE_PROFILE
                and not any("error" in check for check in result.get("path_checks", []))):
            from .core import LineSpan, stretched_lines
            return None if stretched_lines([LineSpan(**row) for row in result["coarse"]]) else result
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    return None


def extract_timeline_audio(video: Path, wav: Path, helpers) -> None:
    from subtitle_media import extract_command
    helpers._run(extract_command(helpers._get_ffmpeg_path(), video, wav, 44100, 2), "FFmpeg 提取音频")


def chinese_items(result: dict, lyrics, item_type) -> list:
    if not valid_result(result, len(lyrics)):
        raise ValueError("歌词对齐未能为每一行给出有效时间，请查看 alignment.json")
    return [item_type(
        start=item["start"], end=item["end"], text=line.zh, source_text=line.ja,
        status="acoustic_refined" if item["stage"] == "refined" else "acoustic_coarse",
        review_reason=",".join(item.get("flags", [])),
    ) for item, line in zip(result["lines"], lyrics) if item["stage"] != "unresolved"]


def _local_baseline(path, requested, sources, metadata):
    if requested is None:
        return None, None
    if not (isinstance(requested, (tuple, list)) and len(requested) == 2
            and all(type(n) is int for n in requested) and 1 <= requested[0] <= requested[1] <= len(sources)):
        raise ValueError("局部重算需要有效的起止行号（从 1 开始）")
    start, stop = (n - 1 for n in requested)
    if not path.is_file():
        raise ValueError("局部重算需要已有的同名声学对齐报告")
    old = json.loads(path.read_text(encoding="utf-8"))
    previous = old.get("acoustic_alignment", {})
    old_sources = old.get("inference_sources", [])
    if (old.get("metadata", {}).get("video_sha256") != metadata["video_sha256"]
            or old.get("metadata", {}).get("audio_source") != metadata["audio_source"]
            or len(old_sources) != len(sources) or not valid_result(previous, len(sources))
            or previous.get("profile") != PROFILE):
        raise ValueError("视频、音源、算法或原词行数已变更，需要先完整对齐一次")
    if any(s != old_sources[i] for i, s in enumerate(sources) if not start <= i <= stop):
        raise ValueError("选定范围外也有原词或读音变更，请扩大重算范围")
    return (start, stop), previous


def _reading_changes(path, sources, original, metadata):
    """Diff effective readings, including cleared overrides and song-wide aliases."""
    if not path.is_file():
        return None
    try:
        old = json.loads(path.read_text(encoding="utf-8"))
        prior = old["inference_sources"]
        if (len(prior) != len(sources) or [r["source"] for r in old["subtitles"]] != original
                or old["acoustic_alignment"]["profile"] != PROFILE
                or any(metadata.get(key) != old["metadata"].get(key)
                       for key in ("video_sha256", "audio_source", "timeline", "audio_preparation",
                                   "experimental", "mms_revision", "tifa_code", "unidic", "g2pflow"))):
            return None
        return {i for i, (a, b) in enumerate(zip(prior, sources)) if a != b}
    except (TypeError, KeyError, ValueError, OSError, AttributeError):
        return None


def _preserve_outside(result, bounds, previous, changed_ids=None):
    if bounds is None:
        return result
    if result["audio_sha256"] != previous.get("audio_sha256"):
        raise ValueError("实际音轨与上次报告不同，请先完整对齐")
    lo, hi = bounds
    changed = result["lines"]
    selected = changed_ids or set(range(lo, hi+1))
    result["lines"] = [row if i in selected else previous["lines"][i] for i, row in enumerate(changed)]
    # Keep decisions consistent with the output when neighboring lines were
    # evaluated for context only.
    for field in ("endpoint_checks", "refinement", "coarse", "overlap_onset_candidates"):
        if field not in previous or field not in result:
            continue
        keep = [item for item in previous[field] if item["line_id"] not in selected]
        updated = [item for item in result[field] if item["line_id"] in selected]
        result[field] = sorted(keep + updated, key=lambda x: x["line_id"])
    result["recomputed_lines"] = [lo+1, hi+1]
    result["updated_line_ids"] = sorted(selected)
    if changed_ids:
        # Neighboring vocals may overlap. Preserve manual cues; the final
        # assembled timeline validates ordering and records actual overlaps.
        return result
    for edge in (lo, hi+1):
        if 0 < edge < len(changed):
            left, right = result["lines"][edge-1:edge+1]
            if left.get("end") is not None and right.get("start") is not None and left["end"] > right["start"] + .02:
                raise ValueError(f"局部结果与第 {edge}、{edge+1} 行边界冲突，请扩大重算范围或手工锁定")
    return result


def _infer(run, video, sources, metadata, helpers, refresh, bounds, previous, changed_ids=None):
    from alignment_cache import cached_audio, working_cache
    from subtitle_delivery import check_cancelled, stage
    from .backend import align_audio, check_runtime
    check_runtime()
    with working_cache(metadata["video_sha256"]) as folder:
        def extract(tmp):
            wav = tmp / "audio.wav"
            extract_timeline_audio(video, wav, helpers)
            return wav
        helpers._step(2, 7, "提取音频")
        audio, digest, mix_hit = cached_audio(folder, "mix", metadata["timeline"], extract, refresh=refresh)
        vocals = metadata["audio_source"] == "vocals"
        helpers._step(3, 7, "Demucs 人声分离" if vocals else "使用原始音频")
        vocal_hit = None
        if vocals:
            identity = {"mix": digest, **metadata["audio_preparation"]}
            mix = audio
            audio, digest, vocal_hit = cached_audio(
                folder, "vocals", identity, lambda tmp: helpers.separate_vocals(mix, tmp, deterministic=True),
                refresh=refresh)
        helpers._step(4, 7, "歌词声学定位与逐句精对齐")
        if previous is not None and previous.get("audio_sha256") != digest:
            raise ValueError("音轨摘要与局部重算基准不同，请先完整对齐")
        coarse = None if refresh or bounds else load_coarse_cache(run.plan.report, metadata)
        if coarse and coarse.get("audio_sha256") != digest:
            coarse = None
        def checkpoint(partial):
            _write_json(run.checkpoint("acoustic.pending.json"),
                        {"metadata": metadata, "audio_sha256": digest, "acoustic_alignment": partial})
        def progress(phase, current, total):
            check_cancelled()
            stage("align", phase, current, total)
            print(f"歌词对齐进度: {phase} {current}/{total}", flush=True)
        # For disjoint edits, content-keyed windows already invalidate all affected
        # contexts. Forcing a contiguous range would also recompute everything between.
        forced = None if changed_ids and len(changed_ids) < bounds[1]-bounds[0]+1 else bounds
        result = align_audio(audio, sources, progress=progress, coarse_cache=coarse, checkpoint=checkpoint,
                             cache_dir=folder/digest, experimental=metadata["experimental"],
                             refresh=refresh, recompute=forced)
        if result.get("audio_sha256", digest) != digest:
            raise ValueError("推理前后音轨摘要不一致")
        result["audio_sha256"] = digest
        result.setdefault("cache_stats", {}).update(mix_hit=mix_hit, vocals_hit=vocal_hit)
        return _preserve_outside(result, bounds, previous, changed_ids)


def _assemble(pairs, result, edits, helpers):
    from review_project import _validate_times, apply_edits, fit_neighbors, review_rows, source_ids
    from subtitle_delivery import timeline_warnings
    if not valid_result(result, len(pairs)):
        raise ValueError("声学结果存在倒序、无效时间或行数不符，请查看本次运行目录的对齐记录")
    ids = source_ids([p["source"] for p in pairs])
    display = [dict(p, line=i+1, id=ids[i], start=row["start"], end=row["end"])
               for i, (p, row) in enumerate(zip(pairs, result["lines"], strict=True))]
    apply_edits(display, edits)
    fit_neighbors(display)
    _validate_times(display, result["duration"])
    aligned = []
    for row in display:
        row["srt_index"] = None
        if row["start"] is not None:
            aligned.append(helpers.AlignmentItem(start=row["start"], end=row["end"], text=row["text"],
                                                  source_text=row["source"]))
            row["srt_index"] = len(aligned)
    review = review_rows(pairs, result, display)
    missing = [row["line"] for row in display if row["srt_index"] is None]
    failures = [i+1 for i, w in enumerate(result.get("windows", [])) if "error" in w]
    summary = {
        "mode": "lyrics_acoustic", "lines": len(pairs),
        "refined_lines": sum(item["stage"] == "refined" for item in result["lines"]),
        "coarse_only_lines": sum(item["stage"] == "coarse_only" for item in result["lines"]),
        "unresolved_lines": missing, "review_lines": [r["line"] for r in review if r["risk"] >= 2],
        "timeline_warnings": timeline_warnings(aligned),
        "locked_lines": [r["line"] for r in display if r["lock_start"] or r["lock_end"]],
        "accuracy_verified": False, "failed_windows": failures, "status": "draft" if missing or failures else "complete",
    }
    decisions = {c["line_id"]: c for c in result.get("endpoint_checks", [])}
    for index, (row, info) in enumerate(zip(display, review)):
        row.update(risk=info["risk"], reasons=info["reasons"])
        sources = {}
        for side in ("start", "end"):
            edge = decisions.get(index, {}).get(side, {})
            if side in row.get("trimmed", {}):
                sources[side] = "neighbor"
            elif row["lock_" + side]:
                sources[side] = "manual"
            elif row[side] is None:
                sources[side] = None
            elif edge.get("applied"):
                sources[side] = edge.get("source", "tifa")
            else:
                sources[side] = "mms"
        row["time_sources"] = sources
    summary["independent_boundary_lines"] = [
        r["line"] for r in display if r["time_sources"]["start"] != r["time_sources"]["end"]
    ]
    return display, aligned, summary


def process_known_lyrics(video, lyrics_path, output, *, audio_source, no_burn, refresh, helpers,
                         subtitle_font="noto-sc", subtitle_size=None, project_options=None):
    from alignment_cache import package_version, separation_profile
    from review_project import SCHEMA, apply_edits, load_edits, parse_pairs, pronunciation_lines, source_ids
    from subtitle_delivery import OutputRun, plan_output
    from subtitle_media import TIMELINE_PROFILE
    from .resources import sha256

    options = project_options or {}
    fresh = options.get("fresh") is True
    refresh = refresh or fresh
    plan = plan_output(video, output, no_burn=no_burn)
    inputs = [video, lyrics_path]
    with OutputRun(plan, inputs=inputs) as run:
        helpers._banner(f"处理: {video.name}")
        helpers._step(1, 7, "加载中日歌词")
        pairs = parse_pairs(lyrics_path)
        if not no_burn:
            helpers.preflight_burn(video, plan.video, subtitle_font, subtitle_size)
        original = [p["source"] for p in pairs]
        conflicts = []
        edits, document = ({}, {}) if fresh else load_edits(output, original, conflicts=conflicts)
        if conflicts:
            print("原词已变更，跳过冲突的校对记录（原行号）：" + "、".join(map(str, conflicts)), flush=True)
        rows = [dict(id=key, source=text) for key, text in zip(source_ids(original), original)]
        apply_edits(rows, edits)
        sources = pronunciation_lines(rows, document.get("aliases", {}))
        metadata = cache_metadata(video, sources, audio_source, helpers._file_fingerprint)
        metadata.update(video_sha256=sha256(video), timeline=TIMELINE_PROFILE,
                        experimental=bool(options.get("experimental")), g2pflow=package_version("g2pflow"))
        if document.get("video_sha256") and document["video_sha256"] != metadata["video_sha256"]:
            raise ValueError("校对文件属于另一个视频，请使用新的输出名称")
        if audio_source == "vocals":
            metadata["audio_preparation"] = separation_profile(helpers)
        baseline = plan.report if fresh else Path(options.get("baseline_report") or plan.current_report(video))
        if baseline == plan.video.with_suffix(".alignment.json") and not baseline.exists():
            baseline = plan.report
        requested = options.get("recompute")
        changed_ids = None
        if requested is None and not refresh:
            changed_ids = _reading_changes(baseline, sources, original, metadata)
            if changed_ids:
                requested = [min(changed_ids)+1, max(changed_ids)+1]
                print(f"    已修改 {len(changed_ids)} 句读音，自动更新相关时间", flush=True)
        bounds, previous = _local_baseline(baseline, requested, sources, metadata)
        if refresh and bounds:
            raise ValueError("请在局部重算和重新对齐整首之间选择一项")
        result = None if refresh or bounds else load_cache(baseline, metadata, len(pairs))
        reused = result is not None
        if reused:
            helpers._step(4, 7, "复用歌词对齐缓存")
        else:
            result = _infer(run, video, sources, metadata, helpers, refresh, bounds, previous, changed_ids)
        helpers._step(5, 7, "映射中文字幕")
        display, aligned, summary = _assemble(pairs, result, edits, helpers)
        summary["cache_hit"] = reused
        _write_json(run.report, {"metadata": metadata, "summary": summary, "inference_sources": sources,
                                 "audio_sha256": result.get("audio_sha256"),
                                 "acoustic_alignment": result, "subtitles": display})
        if not aligned:
            raise ValueError(f"所有歌词均未获得可用时间，详情见 {run.report}")
        helpers._step(6, 7, "生成 SRT 和对轴报告")
        helpers.generate_srt(aligned, run.srt)
        print(f"    歌词对齐完成: {summary['refined_lines']}/{len(pairs)} 行完成精对齐", flush=True)
        print(f"    字幕生成：{len(aligned)}/{len(pairs)} 行", flush=True)
        missing = summary["unresolved_lines"]
        window_errors = [w for w in result.get("windows", []) if "error" in w]
        message = "草稿缺少歌词第 " + "、".join(map(str, missing)) + " 行" if missing else None
        if window_errors:
            message = (message + "，" if message else "") + f"{len(window_errors)} 个精对齐窗口失败，可重试"
        if message and not options.get("allow_partial"):
            helpers._step(7, 7, "保存草稿，暂停烧录")
            return run.make_result("draft", run.publish_draft(), message)
        if no_burn:
            helpers._step(7, 7, "仅生成 SRT")
        else:
            helpers._step(7, 7, "FFmpeg 烧入硬字幕")
            helpers.burn_subtitles(video, run.srt, run.video, subtitle_font=subtitle_font, subtitle_size=subtitle_size)
        status = "draft" if message else "success"
        parts = ("srt", "report") if no_burn else ("srt", "report", "video")
        if fresh and not message and plan.review.exists():
            # Commit the reset together with the SRT. A failed or cancelled
            # export must leave the previous review intact.
            _write_json(run.folder / plan.review.name, dict(schema=SCHEMA, ids=source_ids(original),
                        edits={}, aliases={}, video_sha256=metadata["video_sha256"]))
            run.destinations["review"] = plan.review
            parts += ("review",)
        outputs = run.publish_draft(artifacts=parts) if message else run.commit(artifacts=parts)
        print(f"  SRT 文件: {outputs['srt']}\n  对轴报告: {outputs['report']}", flush=True)
        return run.make_result(status, outputs, message)

