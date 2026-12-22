"""Portable review documents and lyric checks. GUI imports require only the stdlib."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile

from alignment_cache import cache_info, clear_cache
from subtitle_delivery import OutputPlan

SCHEMA = 1
_TIME_TAG = re.compile(r"^\s*\[\d{1,3}:\d{2}(?:[.:]\d{1,3})?\]")
_META_TAG = re.compile(r"^\s*\[(?:ar|al|ti|au|by|offset|re|ve|length|id|tool|language|kana):.*?\]\s*$", re.I)


def _read_text(path):
    payload = Path(path).read_bytes()
    try:
        text = payload.decode("utf-16" if payload.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig")
    except UnicodeError as exc:
        raise ValueError(f"{Path(path).name} 编码无法识别，请保存为 UTF-8 或带 BOM 的 UTF-16。") from exc
    if "\x00" in text:
        raise ValueError("文本包含空字符，请检查文件编码并另存为 UTF-8。")
    return text


def read_lyric_lines(path):
    lines = _read_text(path).splitlines()
    if Path(path).suffix.lower() != ".lrc":
        return lines
    for i, line in enumerate(lines):
        if _META_TAG.fullmatch(line):
            lines[i] = ""
            continue
        stripped = _TIME_TAG.sub("", line)
        if _TIME_TAG.match(stripped):
            raise ValueError(f"LRC 第 {i+1} 行含多个时间标签，请按演唱顺序展开重复行。")
        lines[i] = re.sub(r"<\d{1,3}:\d{2}(?:[.:]\d{1,3})?>", "", stripped)
    return lines


def parse_pairs(path):
    rows = [(i, t.strip()) for i, t in enumerate(read_lyric_lines(path), 1) if t.strip()]
    if not rows:
        raise ValueError("歌词文件为空")
    if any("|" in t or "\t" in t for _, t in rows):
        result = []
        for n, t in rows:
            parts = t.split("|" if "|" in t else "\t", 1)
            if len(parts) != 2 or not all(x.strip() for x in parts):
                raise ValueError(f"第 {n} 行缺少日文、分隔符或中文，请检查双语歌词：{t[:60]}")
            ja, zh = (x.strip() for x in parts)
            result.append(dict(source=ja, text=zh, physical=[n, n]))
        return result
    gaps = [i for i in range(1, len(rows)) if rows[i][0] - rows[i-1][0] >= 3]
    middle = len(rows) // 2
    if gaps:
        if len(gaps) > 1 and (middle not in gaps or len(rows) % 2):
            raise ValueError(f"发现多处双空行，请检查分段位置（文件第 {', '.join(str(rows[g][0]) for g in gaps)} 行前）。")
        split = middle if middle in gaps else gaps[0]
    else:
        split = next((i for i, (_, t) in enumerate(rows) if re.search(r"[ぁ-ヿ]", t)), 0)
        if not split:
            raise ValueError("请提供中日双语歌词，逐行用 | 或 Tab 分隔，或中文在前，空两行再放日文。")
    cn, jp = rows[:split], rows[split:]
    if len(cn) != len(jp):
        longer = (cn if len(cn) > len(jp) else jp)[min(len(cn), len(jp))]
        raise ValueError(f"中/日歌词行数不一致：中文 {len(cn)} 行，日文 {len(jp)} 行。"
                         f"日文从文件第 {jp[0][0]} 行开始，按顺序配对后多出的首行为第 {longer[0]} 行「{longer[1][:40]}」。"
                         "请检查分行和重复次数。")
    return [dict(source=ja, text=zh, physical=[j, c]) for (j, ja), (c, zh) in zip(jp, cn)]


def write_json(path, document):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf8", dir=path.parent, delete=False, suffix=".tmp") as f:
            tmp = Path(f.name)
            json.dump(document, f, ensure_ascii=False, indent=2, allow_nan=False)
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def source_ids(sources):
    seen = Counter()
    result = []
    for text in sources:
        digest = hashlib.sha256(text.encode("utf8")).hexdigest()
        seen[digest] += 1
        result.append(f"{digest}:{seen[digest]}")
    return result


def _valid_number(x):
    return type(x) in (int, float) and math.isfinite(x) and x >= 0


def _span(row):
    if row and all(_valid_number(row.get(k)) for k in ("start", "end")):
        return [row["start"], row["end"]]
    return None


def _edge_warning(edge, coarse, precise, current, side):
    """Require separate observations of instability on the same boundary."""
    positions = edge.get("context_positions", ())
    spread = abs(positions[0] - positions[1]) if len(positions) == 2 else 0
    if len(positions) == 2 and all(abs(p - current) <= .08 for p in positions):
        return None
    if len(positions) == 2 and precise and spread < .12:
        # Both independent crops and the grouped decode favor the same side
        # of the displayed boundary. Weak phone support can still veto adoption.
        difference = precise[side] - current
        if abs(difference) >= .25 and all((p-current)*difference > 0 and abs(p-current) >= .4 for p in positions):
            direction = "晚" if difference > 0 else "早"
            distances = [abs(difference), *(abs(p-current) for p in positions)]
            return f"TIFA 和两次复查都比当前时间{direction} {min(distances):.2f}–{max(distances):.2f} 秒"
    delta = abs(coarse[side] - precise[side]) if coarse and precise else 0
    if delta >= .7:
        if spread >= .4:
            return f"MMS 与 TIFA 相差 {delta:.2f} 秒，两个复查窗口相差 {spread:.2f} 秒"
        if len(positions) == 2 and all(abs(p - current) >= .5 for p in positions):
            return f"MMS 与 TIFA 相差 {delta:.2f} 秒，两个复查窗口均偏离当前时间"
    phone = edge.get("edge_phone") or {}
    if delta >= .25 and spread >= .45 and (phone.get("margin") or 0) < 0:
        return f"发音匹配较弱，两个复查窗口相差 {spread:.2f} 秒"
    return None


def _repeat_warning(edge, choices, current, length, missing, side):
    positions = edge.get("context_positions", ())
    if len(positions) == 2 and all(abs(p - current) <= .08 for p in positions):
        return None
    for choice in choices:
        if choice["label"] not in ("段落候选", "备选"):
            continue
        delta = abs(choice[side] - current)
        if delta < .75:
            continue
        if len(positions) == 2 and (spread := abs(positions[0] - positions[1])) >= .25:
            return f"段落候选相差 {delta:.2f} 秒，两个复查窗口相差 {spread:.2f} 秒"
        if missing:
            return f"首尾音素可能不完整，段落候选相差 {delta:.2f} 秒"
        if len(positions) == 2 and length < .8:
            return f"整句只有 {length:.2f} 秒，段落候选相差 {delta:.2f} 秒"
    return None


def _suspect(model, mms, tifa, check, span, issue, choices):
    if not span:
        return []
    onset = check.get("start", {})
    tail = check.get("end", {})
    flags = set(model.get("flags", ()))
    applied = check.get("combined_candidate") or {}
    fixed_start = (onset.get("applied") or flags & {"tifa_onset_verified", "level_onset_verified"}
                   or applied.get("applied") and onset.get("proposed") == span[0])
    fixed_end = tail.get("applied") or applied.get("applied") and tail.get("proposed") == span[1]
    length = span[1] - span[0]
    missing = "missing_edge_phoneme" in flags
    if not (fixed_start or fixed_end):
        if length < .35 and (missing or issue.get("status") == "unresolved"
                             or tifa and tifa[1] - tifa[0] > 2 * length):
            return [f"整句只有 {length:.2f} 秒，首尾发音可能不完整"]
        if length >= 8 and (missing or tifa and length - (tifa[1] - tifa[0]) > 2):
            return ["整句偏长，可能包含间奏或前后句"]
    missing_start = ((onset.get("edge_phone") or {}).get("missing")
                     or "missing_edge_phoneme" in onset.get("reasons", ()))
    if missing_start and not (fixed_start or fixed_end):
        positions = tail.get("context_positions", ())
        if len(positions) == 2 and min(positions) - span[1] >= .35:
            return ["TIFA 缺失首音，两个复查窗口的句尾均较晚"]
    edges = (("句首", onset, 0, fixed_start), ("句尾", tail, 1, fixed_end))
    for label, edge, index, fixed in edges:
        # Applying a small adjustment does not settle a conflicting alternate
        # onset. Compare against the selected boundary, not the former one.
        conflict = tifa and abs(tifa[index] - span[index]) >= .7
        if (not fixed or conflict) and (reason := _edge_warning(edge, mms, tifa, span[index], index)):
            return [f"{label}：{reason}"]
    for label, edge, index, fixed in edges:
        side = "start" if index == 0 else "end"
        if reason := _repeat_warning(edge, choices, span[index], length, missing and not fixed, side):
            return [f"{label}：{reason}"]
    return []


def interval_ms(row):
    span = _span(row)
    return [round(value * 1000) for value in span] if span else None


def update_alerts(rows):
    """Keep alerts on the lyric lines that triggered them."""
    for row in rows:
        if row.get("confirmed_ms") != interval_ms(row):
            row.pop("confirmed_ms", None)
        row["risk"], row["reasons"] = 0, []
        if row.get("unreadable") and not _span(row):
            row.update(risk=3, reasons=["未定位，无法转换该句读音"])
        elif row.get("has_audio") and not _span(row):
            row.update(risk=3, reasons=["未定位，请补充时间或修正读音"])
        elif row.get("suspect") and not (row.get("lock_start") or row.get("lock_end") or row.get("confirmed_ms")):
            row.update(risk=2, reasons=row["suspect"])


def _review_candidates(check, current, suspect):
    if "review_candidates" in check:
        yield from check["review_candidates"]
        return
    if not suspect:
        return
    # Older reports recorded the window observations without explicit candidates.
    for attempt in check.get("context_attempts", ()):
        start, end = attempt.get("start") or {}, attempt.get("end") or {}
        a, b = start.get("start"), end.get("end")
        if (attempt.get("coverage", 0) < .8 or start.get("missing", True) or end.get("missing", True)
                or not _valid_number(a) or not _valid_number(b)):
            continue
        if current and max(abs(a - current[0]), abs(b - current[1])) < .08:
            continue
        label = {"isolated": "单句复查", "wider_context": "宽窗复查"}.get(attempt.get("mode"), "窗口复查")
        yield dict(label=label, start=a, end=b)


def review_rows(pairs, acoustic, display=None):
    by_id = {x["line_id"]: x for x in acoustic.get("lines", [])}
    coarse = {x["line_id"]: x for x in acoustic.get("coarse", [])}
    refined = {x["line_id"]: x for x in acoustic.get("refinement", [])}
    checks = {x["line_id"]: x for x in acoustic.get("endpoint_checks", [])}
    issues = {x["line_id"]: x for x in acoustic.get("pronunciation_issues", [])}
    candidates = defaultdict(list)
    overlaps = {r["line_id"]: r for r in acoustic.get("overlap_onset_candidates", [])}

    def add_choice(index, label, start, end, *, endpoint=False):
        if _valid_number(start) and _valid_number(end) and end - start >= .12:
            candidates[index].append(dict(label=label, start=start, end=end, endpoint=endpoint))

    for segment in acoustic.get("repeat_checks", []):
        for title, key in (("段落候选", "best"), ("备选", "alternate")):
            for item in (segment.get(key) or {}).get("lines", []):
                if span := _span(item):
                    add_choice(item["line_id"], title, *span)
    romans = acoustic.get("romanized_lines", [])
    ids = source_ids([p["source"] for p in pairs])
    rows = []
    for i, pair in enumerate(pairs):
        model = by_id.get(i, {})
        shown = display[i] if display else model
        mms, tifa = _span(coarse.get(i)), _span(refined.get(i))
        check = checks.get(i, {})
        current = _span(model)
        issue = issues.get(i, {})
        suspect = _suspect(model, mms, tifa, check, current, issue, candidates[i])
        for candidate in _review_candidates(check, current, suspect):
            add_choice(i, candidate.get("label") or "窗口复查", candidate.get("start"), candidate.get("end"),
                       endpoint=True)
        combined = check.get("combined_candidate") or {}
        if not combined.get("applied") and (span := _span(combined)):
            add_choice(i, "端点复查", *span, endpoint=True)
        if i in overlaps:
            add_choice(i, "重叠句首", overlaps[i]["start"], model.get("end"))
        reading = romans[i] if i < len(romans) else ""
        row = dict(pair, line=i+1, id=ids[i], reading=reading,
                   override="", start=shown.get("start"), end=shown.get("end"),
                   lock_start=shown.get("lock_start", False), lock_end=shown.get("lock_end", False),
                   alternatives=candidates.get(i, []), has_audio=bool(by_id),
                   unreadable=issue.get("status") == "unresolved", reading_issue=issue.get("reason", ""),
                   suspect=suspect,
                   mms=mms, tifa=tifa, acoustic=current, occurrence=int(ids[i].split(":")[-1]),
                   srt_index=shown.get("srt_index"))
        if shown.get("confirmed_ms"):
            row["confirmed_ms"] = shown["confirmed_ms"]
        rows.append(row)
    update_alerts(rows)
    return rows


def _validate_times(rows, duration=None):
    prior = -1
    for i, row in enumerate(rows, 1):
        a, b = row.get("start"), row.get("end")
        if a is None and b is None:
            continue
        if not _valid_number(a) or not _valid_number(b) or round(a*1000) >= round(b*1000):
            raise ValueError(f"第 {i} 行时间无效，请检查起止时间与毫秒精度。")
        if round(a*1000) < prior:
            raise ValueError(f"第 {i} 行开始时间早于上一行，请检查时间顺序。")
        if duration is not None and b > duration + .05:
            raise ValueError(f"第 {i} 行超过音频时长。")
        prior = round(a*1000)


def load_edits(output_path, sources, *, conflicts=None):
    path = OutputPlan(Path(output_path), True).existing("review.json")
    if not path.exists():
        return {}, {}
    doc = json.loads(_read_text(path))
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA or not isinstance(doc.get("edits"), dict):
        raise ValueError(f"无法读取校对文件：{path}")
    ids = source_ids(sources)
    old_ids = doc.get("ids", [])
    if not isinstance(old_ids, list) or not all(isinstance(k, str) for k in old_ids):
        raise ValueError("校对文件行号无效")
    old_counts = Counter(key.split(":")[0] for key in old_ids)
    new_counts = Counter(key.split(":")[0] for key in ids)
    positions = {key: i for i, key in enumerate(ids)}
    # Insertion/deletion can shift an entire unchanged block. Transfer only
    # keys that have not crossed any other surviving lyric.
    surviving = [positions.get(key, -1) for key in old_ids]
    left = []
    high = -1
    for pos in surviving:
        left.append(high)
        high = max(high, pos)
    right = [len(ids)] * len(old_ids)
    low = len(ids)
    for i in reversed(range(len(old_ids))):
        right[i] = low
        if surviving[i] >= 0:
            low = min(low, surviving[i])
    edits = {}
    for key, item in doc["edits"].items():
        if not isinstance(item, dict) or type(item.get("line")) is not int:
            raise ValueError("校对记录行号无效")
        previous = item["line"] - 1
        index = positions.get(key, -1)
        digest = key.split(":")[0]
        # Never silently move a lock to another occurrence of a repeated lyric.
        if (not 0 <= previous < len(old_ids) or old_ids[previous] != key or
                not left[previous] < index < right[previous] or
                old_counts[digest] != new_counts[digest] or
                (new_counts[digest] > 1 and
                 old_ids[max(0, previous-1):previous+2] != ids[max(0, index-1):index+2])):
            if conflicts is None:
                raise ValueError("原词或行序已改变，请打开歌词校对解除冲突记录。")
            conflicts.append(item["line"])
            continue
        edits[key] = dict(item, line=index + 1)
        if any(edge in item and not _valid_number(item[edge]) for edge in ("start", "end")):
            raise ValueError(f"第 {item['line']} 行锁定时间无效")
        if not isinstance(item.get("override", ""), str):
            raise ValueError("读音覆盖必须为文本")
        order = item.get("edge_order", {})
        if not isinstance(order, dict) or any(k not in ("start", "end") or k not in item
                                               or type(v) is not int or v < 1 for k, v in order.items()):
            raise ValueError(f"第 {item['line']} 行时间修改记录无效")
    return edits, doc


def apply_edits(rows, edits):
    for row in rows:
        item = edits.get(row["id"], {})
        row["override"] = item.get("override", "")
        if "confirmed_ms" in item:
            row["confirmed_ms"] = item["confirmed_ms"]
        if item.get("edge_order"):
            row["edge_order"] = dict(item["edge_order"])
        for edge in ("start", "end"):
            row["lock_"+edge] = edge in item
            if edge in item:
                row[edge] = item[edge]


def fit_neighbors(rows):
    """Derive display boundaries from saved edits, without locking automatic neighbors."""
    for row in rows:
        row.update(row.pop("trimmed", {}))
    timed = [row for row in rows if _span(row)]
    for left, right in zip(timed, timed[1:]):
        if round(left["end"] * 1000) <= round(right["start"] * 1000):
            continue
        # For older projects a manual edge beats an automatic one. Preserve
        # ties (e.g. two overlapping cues explicitly imported from an SRT).
        end_order = left.get("edge_order", {}).get("end", 0 if left.get("lock_end") else -1)
        start_order = right.get("edge_order", {}).get("start", 0 if right.get("lock_start") else -1)
        if end_order == start_order:
            continue
        if end_order > start_order:
            row, edge, value = right, "start", left["end"]
        else:
            row, edge, value = left, "end", right["start"]
        row.setdefault("trimmed", {})[edge] = row[edge]
        row[edge] = value
        start, end = interval_ms(row)
        if end <= start or (end + 5) // 10 == (start + 5) // 10:
            raise ValueError(f"第 {left['line']}、{right['line']} 句时间冲突，"
                             f"第 {row['line']} 句将无法显示，请调整时间。")


def edit_timing(rows, line, **changes):
    """A later explicit edit wins only on the edges the user changed."""
    row = rows[line - 1]
    order = 1 + max((v for r in rows for v in r.get("edge_order", {}).values()), default=0)
    for edge, value in changes.items():
        row.get("trimmed", {}).pop(edge, None)
        row[edge] = value
        row["lock_" + edge] = True
        row.setdefault("edge_order", {})[edge] = order
    row.pop("confirmed_ms", None)
    fit_neighbors(rows)


def open_project(lyrics_path, output_path, *, report_path=None, conflicts=None):
    pairs = parse_pairs(lyrics_path)
    sources = [p["source"] for p in pairs]
    edits, doc = load_edits(output_path, sources, conflicts=conflicts)
    warnings = []
    report_path = Path(report_path) if report_path else OutputPlan(Path(output_path), True).current_report()
    report = {}
    if report_path.is_file():
        try:
            report = json.loads(_read_text(report_path))
            if [p["source"] for p in report.get("subtitles", [])] != sources or "acoustic_alignment" not in report:
                warnings.append("已有报告与当前原词或模式不符，已忽略旧时间。")
                report = {}
        except (ValueError, KeyError, TypeError, AttributeError):
            warnings.append("已有报告无法读取，已忽略旧时间。")
            report = {}
    acoustic = report.get("acoustic_alignment", {})
    rows = review_rows(pairs, acoustic)
    for row, item in zip(rows, report.get("subtitles", [])):
        row["srt_index"] = item.get("srt_index")
    apply_edits(rows, edits)
    try:
        fit_neighbors(rows)
    except ValueError as error:
        # Existing invalid projects must remain editable.
        for row in rows:
            row.update(row.pop("trimmed", {}))
        warnings.append(str(error))
    update_alerts(rows)
    if doc.get("video_sha256") and report.get("metadata", {}).get("video_sha256") not in (
            None, doc["video_sha256"]):
        raise ValueError("已有校对文件与当前报告来自不同视频，请检查输出名称。")
    return dict(schema=SCHEMA, rows=rows, warnings=warnings, duration=acoustic.get("duration"),
                inference_sources=report.get("inference_sources", []),
                experimental=report.get("metadata", {}).get("experimental", False),
                video_sha256=report.get("metadata", {}).get("video_sha256") or doc.get("video_sha256"),
                aliases=doc.get("aliases", {}))


def save_project(project, output_path):
    plan = OutputPlan(Path(output_path), True)
    path = plan.review
    rows = project["rows"]
    keys = source_ids([x["source"] for x in rows])
    edits = {}
    for i, (row, key) in enumerate(zip(rows, keys), 1):
        if row.get("id") != key or row["line"] != i:
            raise ValueError("请保持歌词原始行序")
        item = {}
        for edge in ("start", "end"):
            if row.get("lock_"+edge):
                if not _valid_number(row.get(edge)):
                    raise ValueError(f"第 {i} 行缺少已锁定的时间")
                item[edge] = row.get("trimmed", {}).get(edge, row[edge])
        if row.get("edge_order"):
            item["edge_order"] = row["edge_order"]
        if row.get("confirmed_ms") and row["confirmed_ms"] == interval_ms(row):
            item["confirmed_ms"] = row["confirmed_ms"]
        if override := row.get("override", "").strip():
            item["override"] = override
        if item:
            edits[key] = dict(item, line=i)
    for row in rows:
        if row.get("lock_start") and row.get("lock_end"):
            _validate_times([row], project.get("duration"))
    plan.prepare()
    with plan.lock():
        plan.import_legacy(("review.json", "review.previous.json"))
        if path.exists():
            backup = path.with_suffix(".previous.json")
            write_json(backup, json.loads(_read_text(path)))
        write_json(path, dict(schema=SCHEMA, ids=keys, edits=edits, aliases=project.get("aliases", {}),
                              video_sha256=project.get("video_sha256")))
    return path


_STAMP = re.compile(r"(\d+):([0-5]\d):([0-5]\d)[,.](\d{1,3})")


def _seconds(stamp):
    match = _STAMP.fullmatch(stamp.strip())
    if not match:
        raise ValueError(f"无法识别 SRT 时间 {stamp}")
    h, m, s, fraction = match.groups()
    return int(h)*3600 + int(m)*60 + int(s) + int(fraction.ljust(3, "0")) / 1000


def import_srt(project, path):
    result = copy.deepcopy(project)
    blocks = re.split(r"\n[ \t]*\n+", _read_text(path).replace("\r\n", "\n").replace("\r", "\n").strip())
    targets = result["rows"]
    if len(blocks) != len(targets):
        targets = [row for row in targets if row.get("srt_index") is not None]
        if len(targets) != len(blocks) or [t["srt_index"] for t in targets] != list(range(1, len(blocks)+1)):
            raise ValueError("SRT 条数与原词或已知草稿映射不符，请核对漏行和重复句。")
    for n, (row, block) in enumerate(zip(targets, blocks), 1):
        lines = block.strip().splitlines()
        if len(lines) < 3 or lines[0].strip() != str(n) or lines[1].count("-->") != 1:
            raise ValueError(f"SRT 第 {n} 条格式或序号不正确")
        if re.sub(r"\s+", "", "".join(lines[2:]).lstrip("\ufeff")) != re.sub(r"\s+", "", row["text"]):
            raise ValueError(f"SRT 第 {n} 条文字与歌词第 {row['line']} 行不同，已停止导入。")
        start, end = map(_seconds, lines[1].split("-->"))
        for key in ("trimmed", "edge_order", "confirmed_ms"):
            row.pop(key, None)
        row.update(start=start, end=end, lock_start=True, lock_end=True)
    _validate_times(result["rows"], result.get("duration"))
    return result


def pronunciation_lines(rows, aliases):
    if not isinstance(aliases, dict) or not all(isinstance(k, str) and k and isinstance(v, str) and v.strip()
                                                for k, v in aliases.items()):
        raise ValueError("歌曲读音别名应为非空的词语与读音对")
    pattern = re.compile("|".join(re.escape(k) for k in sorted(aliases, key=len, reverse=True))) if aliases else None
    return [row.get("override") or (pattern.sub(lambda m: aliases[m[0]], row["source"]) if pattern else row["source"])
            for row in rows]


def preview_readings(lyrics, output, report_path=None):
    from lyric_alignment.backend import _load_tifa_config, _pipeline, prepare_pronunciations
    from lyric_alignment.resources import prepare_tifa
    project = open_project(lyrics, output, report_path=report_path)
    source, model = prepare_tifa()
    _, config = _load_tifa_config(source, model)
    issues = []
    _, roman = prepare_pronunciations(_pipeline(config, model),
                                    pronunciation_lines(project["rows"], project["aliases"]), issues=issues)
    for row, text in zip(project["rows"], roman, strict=True):
        row["reading"] = text
        row["reading_issue"] = ""
        row["unreadable"] = False
    for issue in issues:
        row = project["rows"][issue["line_id"]]
        row["reading_issue"] = issue.get("reason") or "读音转换不完整"
        row["unreadable"] = issue.get("status") == "unresolved"
    update_alerts(project["rows"])
    project["warnings"].append("数字与多音字的最终读音由音频确定。")
    return project


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["readings", "doctor"])
    parser.add_argument("--lyrics", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--route", choices=["align", "speech", "whisperx"], default="align")
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "readings":
        if not args.lyrics or not args.output:
            parser.error("需要 --lyrics 和 --output")
        payload = preview_readings(args.lyrics, args.output, args.report)
    else:
        from runtime_doctor import diagnose
        payload = diagnose(args.route)
    write_json(args.result, payload)


if __name__ == "__main__":
    main()
