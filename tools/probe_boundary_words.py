"""Compare fixed candidate timings using the same whole-word evidence."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def anchored_word(scores, offset, step, boundary, side, *, word_window=1.8, tolerance=.10):
    """Score a contiguous sequence with equal weight per phone or character."""
    scores = np.asarray(scores, dtype=float)
    if side not in {"start", "end"}:
        raise ValueError("Expected start or end.")
    if side == "start":
        offset = -offset - len(scores) * step
        scores = scores[::-1, ::-1]
        boundary = -boundary
    lo = max(0, math.ceil((boundary - word_window - offset) / step))
    hi = min(len(scores), math.floor((boundary + tolerance - offset) / step + 1e-7))
    crop = scores[lo:hi]
    n, units = crop.shape
    # Two 10ms TIFA frames per phone at minimum; brief sounds still count, but
    # a word cannot be "matched" entirely by a string of 10ms assignments.
    min_frames = max(1, math.ceil(.020 / step - 1e-7))
    if not units or n < min_frames * units:
        return None
    cumulative = np.vstack((np.zeros(units), crop.cumsum(axis=0)))
    dp = np.zeros(n + 1)
    parent = np.full((units, n + 1), -1, dtype=int)
    for u in range(units):
        next_dp = np.full(n + 1, -np.inf)
        for stop in range(min_frames, n + 1):
            starts = np.arange(stop - min_frames + 1)
            means = (cumulative[stop, u] - cumulative[starts, u]) / (stop - starts)
            options = dp[starts] + means
            j = int(np.argmax(options))
            if np.isfinite(options[j]):
                next_dp[stop] = options[j]
                parent[u, stop] = j
        dp = next_dp
    idx = np.arange(n + 1)
    times = offset + (lo + idx) * step
    eligible = np.flatnonzero((np.abs(times - boundary) <= tolerance + 1e-7) & np.isfinite(dp))
    if not len(eligible):
        return None
    stop = int(eligible[np.argmax(dp[eligible])])
    last = times[stop]
    means, durations = [], []
    for u in range(units - 1, -1, -1):
        start = parent[u, stop]
        means.append(float((cumulative[stop, u] - cumulative[start, u]) / (stop - start)))
        durations.append(round((stop - start) * step, 4))
        stop = start
    first = times[stop]
    if side == "start":
        first, last = -last, -first
    return {"score": float(np.mean(means)), "weakest": min(means),
            "span": [round(float(first), 6), round(float(last), 6)],
            "durations": durations if side == "start" else durations[::-1]}


def preference(scores, overlap=(False, False), margin=.01):
    """A disagreement goes to manual review, with both sides preserved."""
    votes = {}
    for engine, pair in scores.items():
        if any(item is None for item in pair):
            votes[engine] = None
            continue
        if any(overlap):
            allowed = [i for i, blocked in enumerate(overlap) if not blocked]
            votes[engine] = allowed[0] if allowed and pair[allowed[0]]["score"] > 0 else None
            continue
        delta = pair[0]["score"] - pair[1]["score"]
        favored = 0 if delta > 0 else 1
        # Require positive evidence above the engine's own background.
        votes[engine] = favored if abs(delta) >= margin and pair[favored]["score"] > 0 else None
    return (votes["MMS"] if votes["MMS"] == votes["TIFA"] else None), votes


def phrase_preference(scores, scales, overlap=(False, False), margin=.10, verification=None):
    """Combine each model's relative preference, without an MMS/TIFA veto."""
    margins = {}
    for engine, pair in scores.items():
        if any(item is None for item in pair) or scales[engine] <= 0:
            continue
        delta = (pair[0]["score"] - pair[1]["score"]) / scales[engine]
        margins[engine] = float(np.clip(delta, -2.0, 2.0))
    if len(margins) != len(scores):
        return None, margins, None
    fused = float(np.mean(list(margins.values())))
    winner = 0 if fused > 0 else 1
    other = 1 - winner
    supported = any(pair[winner]["score"] > 0 for pair in scores.values())
    corroborated = verification is not None and all(
        pair[winner]["score"] > pair[other]["score"] + 1e-5 and
        all(item is not None for item in verification[engine]) and
        verification[engine][winner]["score"] > verification[engine][other]["score"] + 1e-5
        for engine, pair in scores.items()
    )
    if not supported or (abs(fused) < margin and not corroborated) or overlap[winner]:
        winner = None
    return winner, margins, fused


def acoustic_scale(values):
    # Estimate each model's local variation on the SAME audio and text for
    # both candidates, not from the winning token path.
    return float(np.median(np.std(values, axis=0))) if values.size else 0.0


def order_support(matrix, offset, step, boundary, side, length, ordered):
    """Check that the target order beats the same sounds in a wrong order."""
    units = matrix.shape[1]
    if ordered is None or units < 2:
        return None
    reversed_order = np.arange(units)[::-1]
    shifted_order = np.roll(np.arange(units), max(1, units // 2))
    nulls = [anchored_word(matrix[:, permutation], offset, step, boundary, side, word_window=length)
             for permutation in (reversed_order, shifted_order)]
    if any(null is None for null in nulls):
        return None
    null_score = max(null["score"] for null in nulls)
    return {**ordered, "score": ordered["score"] - null_score, "ordered": ordered["score"], "null": null_score}


def neighbor_overlap(alignment, row, side, pair):
    adjacent = row - 1 if side == "start" else row + 1
    if not 0 <= adjacent < len(alignment["coarse"]):
        return [False, False]
    other = "end" if side == "start" else "start"
    coarse = alignment["coarse"][adjacent][other]
    fine = next((item.get(other) for item in alignment["refinement"] if item["line_id"] == adjacent), None)
    if coarse is None or fine is None or abs(coarse - fine) > .15:
        return [False, False]
    # Flag only a shared overlap: both timings for the adjacent line place
    # this boundary in that line. Never constrain it to the MMS line alone.
    if side == "end":
        return [t > max(coarse, fine) + .001 for t in pair]
    return [t < min(coarse, fine) - .001 for t in pair]


def apply_candidates(baseline, decisions):
    """Apply confident edits in score order; keep existing timing elsewhere."""
    rows = [row.copy() for row in baseline]
    changes = []
    for decision in sorted(decisions, key=lambda r: abs(r.get("fused_margin") or 0), reverse=True):
        selected = decision.get("selected")
        if selected is None:
            continue
        i = decision["line"] - 1
        edge = decision["edge"]
        row = {**rows[i], edge: decision["candidates"][selected]}
        if (row[edge] == rows[i][edge] or row["start"] is None or row["end"] is None
                or not (0 <= row["start"] < row["end"])):
            continue
        before = rows[i - 1]["end"] if i else None
        after = rows[i + 1]["start"] if i + 1 < len(rows) else None
        if (before is not None and row["start"] < before - .001
                or after is not None and row["end"] > after + .001):
            continue
        changes.append({"line": i + 1, "edge": edge, "before": rows[i][edge], "after": row[edge]})
        rows[i] = row
    return rows, changes


def phrase_audio_bounds(row, side, left, right):
    """Keep a one-sided correction from matching audio beyond the other edge."""
    if side == "start" and row["end"] is not None:
        right = min(right, row["end"] + .15)
    elif side == "end" and row["start"] is not None:
        left = max(left, row["start"] - .15)
    return left, right


def tifa_word_scores(engine, vocabulary, waveform, words, left, right):
    import torch
    from lib.g2p_encoding import encode_paths
    from lib.path_traversal import materialize_paths

    l, r = (round(x * engine.sample_rate) for x in (left, right))
    audio = torch.from_numpy(waveform[l:r]).unsqueeze(0)
    data, lexicon, _ = encode_paths(words, vocabulary, languages=["ja", "en"], default_language="ja")
    data = {key: torch.from_numpy(val).unsqueeze(0) for key, val in data.items()}
    with torch.inference_mode():
        spec = engine.spectrogram(audio, torch.tensor([audio.shape[-1] / engine.sample_rate]))
        choices = engine.score(spec, paths=data["paths"], words=data["words"], candidates=data["candidates"]).choices
        tokens, _, groups = materialize_paths(data["paths"], data["words"], data["groups"], choices)
        alignment = engine.align(spec, tokens=tokens, groups=groups, unit="frame", skip_penalty=0.0)
    phones = [phone for variants, choice in zip(lexicon, choices[0].tolist()) if choice > 0
              for phone in variants[choice - 1]["phonemes"]]
    sim = alignment.similarity[0, :int(spec.mask.sum()), :int((tokens != 0).sum())].cpu().numpy()
    return sim - np.maximum(0, np.median(sim, axis=0)), l / engine.sample_rate, phones


def report_pairs(alignment, min_difference):
    phones = {}
    fine = {row["line_id"]: row for row in alignment["refinement"]}
    for window in alignment["windows"]:
        for i in window["lines"]:
            phones[i] = [p for p in window.get("phones", []) if p["line_id"] == i]
    for row in alignment["coarse"]:
        i = row["line_id"]
        for side in ("start", "end"):
            candidate = fine.get(i, {}).get(side)
            if candidate is None and phones.get(i):
                edge = phones[i][0 if side == "start" else -1]
                if edge["end"] > edge["start"]:
                    candidate = edge[side]
            if row[side] is not None and candidate is not None and abs(row[side] - candidate) > min_difference:
                yield i, side, row[side], candidate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--input-json", type=Path)
    sources.add_argument("--lyrics", type=Path)
    parser.add_argument("--edge", action="append", help="LINE:start|end:TIME_A:TIME_B")
    parser.add_argument("--min-difference", type=float, default=.3)
    parser.add_argument("--phrase", action="store_true", help="Score a phrase and fuse relative acoustic evidence")
    parser.add_argument("--contrast", action="store_true", help="Validate candidates against shuffled pronunciation")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preview-srt", type=Path)
    args = parser.parse_args()
    if args.contrast and not args.phrase:
        parser.error("--contrast requires --phrase")
    if args.preview_srt and (args.edge or not args.input_json or not args.phrase):
        parser.error("--preview-srt requires --input-json, --phrase and automatically extracted candidates")

    import torch
    from huggingface_hub.constants import HF_HUB_CACHE
    from lyric_alignment.backend import _load_tifa, _pipeline, _roman_word, prepare_pronunciations, read_audio
    from lyric_alignment.resources import MMS_REPO, MMS_REVISION, TIFA_COMMIT, cache_root, sha256
    from lyric_alignment.workflow import _write_json
    from subtitle_sync import AlignmentItem, generate_srt, load_lyrics

    doc = json.loads(args.report.read_text(encoding="utf-8"))
    alignment = doc["acoustic_alignment"]
    inputs = json.loads(args.input_json.read_text(encoding="utf-8")) if args.input_json else {}
    japanese = inputs["source"] if args.input_json else [row.ja for row in load_lyrics(args.lyrics, require_pairs=True)[1]]
    if len(japanese) != len(alignment["lines"]):
        raise ValueError("歌词与报告行数不同。")
    with np.load(args.frames, allow_pickle=False) as data:
        values, frame_times, step = data["values"], data["times"], float(data["step"])
        hash_key = next((key for key in ("audio_sha256", "sha256") if key in data), None)
        expected = str(data[hash_key]) if hash_key else None
    expected = expected or doc.get("metadata", {}).get("audio_sha256")
    if not expected:
        expected = json.loads(args.frames.with_name("input-audio.json").read_text(encoding="utf-8"))["sha256"]
    if expected != sha256(args.audio):
        raise ValueError("测试音频和 MMS 帧不一致。")
    model_dir = Path(HF_HUB_CACHE) / ("models--" + MMS_REPO.replace("/", "--")) / "snapshots" / MMS_REVISION
    vocab = json.loads((model_dir / "vocab.json").read_text(encoding="utf-8"))
    letters = [v for k, v in vocab.items() if len(k) == 1 and k in "abcdefghijklmnopqrstuvwxyz'"]
    background = np.maximum(values[:, vocab["[PAD]"]], np.max(values[:, letters], axis=1) - math.log(2))
    if args.edge:
        pairs = [(int(line) - 1, side, float(a), float(b))
                 for line, side, a, b in (item.split(":") for item in args.edge)]
    else:
        pairs = list(report_pairs(alignment, args.min_difference))
    torch.set_num_threads(min(6, torch.get_num_threads()))
    root = cache_root()
    engine, vocabulary, config = _load_tifa(root / f"source-{TIFA_COMMIT}", root / "TIFA-1.0")
    pipeline = _pipeline(config, root / "TIFA-1.0")
    waveform = read_audio(args.audio, engine.sample_rate)
    duration = len(waveform) / engine.sample_rate
    if abs(duration - alignment["duration"]) > .05:
        raise ValueError("测试音频与报告时长不同。")
    output = []
    for i, side, a, b in pairs:
        record = {"line": i + 1, "source": japanese[i], "edge": side, "candidates": [a, b]}
        words, _ = prepare_pronunciations(pipeline, [japanese[i]])
        words = words[0]
        for num in alignment.get("number_readings", []):
            if num["line_id"] == i:
                word = words[num["word_index"]]
                word.select(word.labels.index(num["reading"]))
        edge_words = []
        window = 4.0 if args.phrase else 1.8
        for word in (words if side == "start" else reversed(words)):
            edge_words.append(word)
            letters_count = sum(len(_roman_word(w).replace(" ", "")) for w in edge_words)
            if args.phrase:
                if (len(edge_words) >= 3 and letters_count >= 16) or len(edge_words) >= 6:
                    break
            elif letters_count >= 4 or len(edge_words) == 3:
                break
        if side == "end":
            edge_words.reverse()
        roman = "".join(_roman_word(word).replace(" ", "") for word in edge_words)
        left, right = max(0.0, min(a, b) - window - .2), min(duration, max(a, b) + window + .2)
        if args.phrase:
            left, right = phrase_audio_bounds(alignment["lines"][i], side, left, right)
        if len(roman) < 2 or not .1 <= right - left <= 24:
            record["reason"] = "insufficient_word_context"
            output.append(record)
            continue
        sim, origin, phones = tifa_word_scores(engine, vocabulary, waveform, edge_words, left, right)
        index = np.flatnonzero((frame_times >= left) & (frame_times < right))
        mms = (values[index][:, [vocab[ch] for ch in roman]] - background[index, None])
        def score_in_window(length):
            return {
                "MMS": [anchored_word(mms, frame_times[index[0]], step, t, side, word_window=length) for t in (a, b)],
                "TIFA": [anchored_word(sim, origin, engine.timestep, t, side, word_window=length) for t in (a, b)],
            }
        scores = score_in_window(window)
        overlap = neighbor_overlap(alignment, i, side, (a, b))
        selected, votes = preference(scores, overlap)
        if args.phrase:
            verification = score_in_window(3.2)
            selected, margins, fused = phrase_preference(scores, {"MMS": acoustic_scale(mms),
                "TIFA": acoustic_scale(sim)}, overlap, verification=verification)
            record.update(margins=margins, fused_margin=fused, verification=verification)
            if args.contrast:
                matrices = {"MMS": (mms, frame_times[index[0]], step),
                            "TIFA": (sim, origin, engine.timestep)}
                def contrast(length, raw):
                    return {k: [order_support(*matrix, t, side, length, evidence)
                                for t, evidence in zip((a, b), raw[k])]
                            for k, matrix in matrices.items()}
                contrasted = contrast(window, scores)
                checked = contrast(3.2, verification)
                record.update(without_contrast=selected, contrast_scores=contrasted, contrast_verification=checked)
                selected, margins, fused = phrase_preference(contrasted, {"MMS": acoustic_scale(mms),
                    "TIFA": acoustic_scale(sim)}, overlap, verification=checked)
                record.update(margins=margins, fused_margin=fused)
        record.update(word=" ".join(word.text for word in edge_words), roman=roman, phones=phones, window=[left, right],
                      scores=scores, overlaps_next_or_previous=overlap, votes=votes, selected=selected)
        output.append(record)
        print(i + 1, side, record["word"], votes, "choice", selected, flush=True)
    policy = ("anchored-phrase-order-contrast-v1" if args.contrast else
              "anchored-phrase-relative-v3" if args.phrase else "anchored-whole-word-probe-v1")
    rows, changes = apply_candidates(alignment["lines"], output)
    if args.preview_srt:
        args.preview_srt.parent.mkdir(parents=True, exist_ok=True)
        generate_srt([AlignmentItem(row["start"], row["end"], text)
                      for row, text in zip(rows, inputs["output"]) if row["start"] is not None], args.preview_srt)
    _write_json(args.output, {"policy": policy, "report": str(args.report),
                             "audio_sha256": expected, "results": output, "changes": changes})


if __name__ == "__main__":
    main()
