"""Offline evaluation against independently listened, per-occurrence time intervals."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from review_project import source_ids, write_json


def template(report):
    rows = report["subtitles"]
    ids = source_ids([row["source"] for row in rows])
    return {"video_sha256": report["metadata"]["video_sha256"], "split": "development",
            "labels": [{"id": key, "line": i, "source": row["source"], "listened": False,
                        "start": None, "end": None, "category": "", "note": ""}
                       for i, (row, key) in enumerate(zip(rows, ids), 1)]}


def _distance(value, interval):
    if not (isinstance(interval, list) and len(interval) == 2 and all(
            type(n) in (float, int) and math.isfinite(n) and n >= 0 for n in interval)
            and interval[0] <= interval[1]):
        raise ValueError("每个标注边界需要 [最早秒数, 最晚秒数]")
    return round(1000 * (value - min(max(value, interval[0]), interval[1])))


def _metrics(values):
    ordered = sorted(map(abs, values))
    if not ordered:
        return {"n": 0}
    return {"n": len(values), "median_ms": statistics.median(ordered),
            "p90_ms": ordered[math.ceil(.9 * len(values))-1], "max_ms": ordered[-1],
            **{f"above_{t}ms": sum(x > t for x in ordered) for t in (250, 500, 1000)}}


def evaluate(report, labels):
    if not labels.get("video_sha256") or labels["video_sha256"] != report["metadata"].get("video_sha256"):
        raise ValueError("标注与视频摘要不符")
    rows = report["subtitles"]
    counts = Counter(row["id"] for row in rows)
    by_id = {row["id"]: row for row in rows}
    reviewed = [item for item in labels["labels"] if item.get("listened") is True]
    if len({item["id"] for item in reviewed}) != len(reviewed):
        raise ValueError("核验集存在重复的行身份")
    result = []
    for ref in sorted(reviewed, key=lambda r: r["line"]):
        row = by_id.get(ref["id"])
        detail = {"line": ref["line"], "category": ref.get("category", "")}
        if not row or counts[ref["id"]] != 1 or row["line"] != ref["line"] or row["source"] != ref["source"]:
            detail["error"] = "line_identity"
        elif row.get("start") is None or row.get("end") is None:
            detail["error"] = "missing"
        else:
            if ref.get("start") is None and ref.get("end") is None:
                raise ValueError(f"第 {ref['line']} 条已标记核验但无时间区间")
            for edge in ("start", "end"):
                if ref.get(edge) is not None:
                    detail[edge] = _distance(row[edge], ref[edge])
        result.append(detail)
    severe, longest, streak, last = [], 0, 0, -1
    for detail in result:
        if detail.get("error") or max(abs(detail.get("start", 0)), abs(detail.get("end", 0))) > 1000:
            severe.append(detail["line"])
            streak = streak+1 if last+1 == detail["line"] else 1
            longest = max(longest, streak)
            last = detail["line"]
    ranked = sorted(rows, key=lambda row: (-row.get("risk", 0), row["line"]))[:10]
    return {"split": labels.get("split"), "listened": len(result), "total": len(rows),
            "start": _metrics([x["start"] for x in result if "start" in x]),
            "end": _metrics([x["end"] for x in result if "end" in x]),
            "severe_lines": severe, "longest_severe_run": longest,
            "top10_severe_hits": len(set(severe) & {x["line"] for x in ranked}),
            "locked_lines": len(report.get("summary", {}).get("locked_lines", [])), "rows": result}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    p.add_argument("--labels", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8-sig"))
    if args.output.exists():
        p.error("请使用新的输出路径，避免覆盖已有标注或评分")
    if not args.labels:
        write_json(args.output, template(report))
        return 0
    metrics = evaluate(report, json.loads(args.labels.read_text(encoding="utf-8-sig")))
    write_json(args.output, metrics)
    print(json.dumps({k: v for k, v in metrics.items() if k != "rows"}, ensure_ascii=False))
    return 0 if metrics["listened"] and not metrics["severe_lines"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
