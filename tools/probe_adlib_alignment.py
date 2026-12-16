"""Try optional, locally anchored calls without changing the default aligner."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
import unicodedata

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lyric_alignment.core import normalize_roman


@dataclass(frozen=True)
class Match:
    start: int
    end: int
    score: float


def short_call(source: str, roman: str) -> bool:
    source = unicodedata.normalize("NFKC", source.strip())
    if not source or (source[0], source[-1]) not in {("(", ")"), ("<", ">")}:
        return False
    inner = source[1:-1]
    if any(mark in inner for mark in "()<>"):
        return False
    units = normalize_roman(roman).split()
    return len(units) == 1 and len(units[0]) <= 6


def _best_match(margin: np.ndarray) -> Match | None:
    """Find one uninterrupted run of ordered phones; waiting outside it is free."""
    frames, phones = margin.shape
    if not phones or frames < phones:
        return None
    previous = np.full(phones, -np.inf, dtype=np.float64)
    advance = np.zeros((frames, phones), dtype=bool)
    best_score, best_end = 0.0, -1
    for t, row in enumerate(margin):
        incoming = np.r_[0.0, previous[:-1]]
        advance[t] = incoming >= previous
        previous = np.where(row > 0, np.maximum(previous, incoming) + row, -np.inf)
        if previous[-1] > best_score:
            best_score, best_end = float(previous[-1]), t
    if best_end < 0:
        return None
    counts = np.zeros(phones, dtype=int)
    totals = np.zeros(phones, dtype=float)
    t, phone = best_end, phones - 1
    while phone >= 0 and t >= 0:
        counts[phone] += 1
        totals[phone] += margin[t, phone]
        phone -= int(advance[t, phone])
        t -= 1
    if np.any(counts == 0) or np.any(totals <= 0):
        return None
    return Match(t + 1, best_end + 1, best_score)


def locate_call(scores: np.ndarray, allowed_start: int, allowed_end: int) -> tuple[Match | None, dict]:
    """Leave unmatched when there's no complete local match or two similar matches."""
    # Center each phone against its local background instead of using a fixed
    # raw cosine cutoff shared by unrelated phones.
    region = np.asarray(scores[allowed_start:allowed_end], dtype=np.float32)
    if region.ndim != 2 or not all(region.shape) or not np.isfinite(region).all():
        return None, {"reason": "empty_search_interval"}
    margin = region - np.maximum(0, np.median(region, axis=0))
    best = _best_match(margin)
    if best is None:
        return None, {"reason": "no_complete_match"}
    left = _best_match(margin[:best.start])
    right = _best_match(margin[best.end:])
    alternatives = [m.score for m in (left, right) if m is not None]
    second = max(alternatives, default=0.0)
    evidence = {"score": best.score, "second_score": second}
    if second >= 0.85 * best.score:
        return None, {**evidence, "reason": "competing_occurrences"}
    return Match(allowed_start + best.start, allowed_start + best.end, best.score), evidence


def anchor_gaps(rows: list[dict], calls: set[int], duration: float):
    """Keep ordinary subtitles fixed; intervening calls never bound each other."""
    for i in sorted(calls):
        before = next((j for j in range(i - 1, -1, -1) if j not in calls), None)
        after = next((j for j in range(i + 1, len(rows)) if j not in calls), None)
        left = rows[before]["end"] if before is not None else 0.0
        right = rows[after]["start"] if after is not None else duration
        yield i, left, right


def _phone_scores(backend, vocabulary, audio, words, start, end):
    import torch
    from lib.g2p_encoding import encode_paths
    from lib.path_traversal import materialize_paths

    sr = backend.sample_rate
    begin = round(max(0.0, start - 0.5) * sr)
    limit = round(min(len(audio) / sr, end + 0.5) * sr)
    excerpt = torch.from_numpy(audio[begin:limit]).unsqueeze(0)
    data, _, _ = encode_paths(words, vocabulary, languages=["ja", "en"], default_language="ja")
    packed = {key: torch.from_numpy(value).unsqueeze(0) for key, value in data.items()}
    with torch.inference_mode():
        spec = backend.spectrogram(excerpt, torch.tensor([excerpt.shape[-1] / sr]))
        scored = backend.score(spec, paths=packed["paths"], words=packed["words"],
                               candidates=packed["candidates"], unit="levenshtein")
        tokens, _, groups = materialize_paths(packed["paths"], packed["words"], packed["groups"], scored.choices)
        result = backend.align(spec, tokens=tokens, groups=groups, unit="frame", skip_penalty=0.0)
    step, offset = backend.timestep, begin / sr
    frames = int(spec.mask.sum())
    scores = result.similarity[0, :frames, :int((tokens != 0).sum())].cpu().numpy()
    left = max(0, int(np.ceil((start - offset) / step - 1e-7)))
    right = min(frames, int(np.floor((end - offset) / step + 1e-7)))
    match, evidence = locate_call(scores, left, right)
    return ((offset + match.start * step, offset + match.end * step) if match else None), evidence


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lyrics", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--audio", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    import subtitle_sync as sync
    from lyric_alignment.workflow import _write_json

    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    result = baseline["acoustic_alignment"]
    rows = result["lines"]
    _, lyrics = sync.load_lyrics(args.lyrics, require_pairs=True)
    source = [line.ja for line in lyrics]
    digest = hashlib.sha256(json.dumps(source, ensure_ascii=False).encode("utf-8")).hexdigest()
    expected = baseline.get("metadata", {}).get("source_sha256")
    if len(lyrics) != len(rows) or (expected and expected != digest):
        raise ValueError("对照报告与歌词不一致。")
    calls = {i for i, row in enumerate(result["romanized_lines"]) if short_call(source[i], row)}
    trials = {}
    if calls:
        if not args.audio:
            parser.error("--audio is required when lyrics contain short bracketed calls")
        import torch
        from lyric_alignment.backend import _load_tifa, _pipeline, prepare_pronunciations, read_audio
        from lyric_alignment.resources import TIFA_COMMIT, cache_root

        torch.set_num_threads(min(6, torch.get_num_threads()))
        resources = cache_root()
        model_source = resources / f"source-{TIFA_COMMIT}"
        model_dir = resources / "TIFA-1.0"
        backend, vocabulary, config = _load_tifa(model_source, model_dir)
        pipeline = _pipeline(config, model_dir)
        audio = read_audio(args.audio, backend.sample_rate)
        duration = len(audio) / backend.sample_rate
        if abs(duration - result["duration"]) > 0.05:
            raise ValueError("测试音频时长与对照报告不一致。")
        for i, left, right in anchor_gaps(rows, calls, duration):
            span, evidence = None, {"reason": "invalid_anchor_gap"}
            if left is not None and right is not None and 0 < right - left <= 23:
                words, _ = prepare_pronunciations(pipeline, [source[i]])
                if words[0]:
                    span, evidence = _phone_scores(backend, vocabulary, audio, words[0], left, right)
            trials[i] = {"line": i + 1, "source": source[i], "window": [left, right], "candidate": span,
                         "baseline": [rows[i]["start"], rows[i]["end"]], **evidence}
            print(f'{i + 1}: {span or evidence["reason"]}', flush=True)

    selected = [trial for trial in trials.values() if trial["candidate"]]
    for before, after in zip(selected, selected[1:]):
        if before["candidate"][1] > after["candidate"][0]:
            before["reason"] = after["reason"] = "competing_calls"
    subtitles = []
    for i, (row, lyric) in enumerate(zip(rows, lyrics)):
        if i in trials:
            trial = trials[i]
            if "reason" in trial:
                continue
            start, end = trial["candidate"]
        else:
            start, end = row["start"], row["end"]
        if start is not None and end is not None:
            subtitles.append(sync.AlignmentItem(start, end, lyric.zh))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {"policy": "local-optional-adlibs-v1", "baseline": str(args.baseline), "audio": str(args.audio),
              "line_count": len(rows), "source_sha256": digest, "short_calls": list(trials.values()),
              "written_cues": len(subtitles)}
    _write_json(args.output_dir / "trial.json", report)
    sync.generate_srt(subtitles, args.output_dir / "trial.srt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
