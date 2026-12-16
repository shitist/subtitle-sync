"""Search the waveform for a new onset instead of choosing between old timestamps."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.probe_boundary_words import acoustic_scale, tifa_word_scores


def internal_gap(states):
    """Return the half-open longest blank run between two assigned frames."""
    assigned = np.flatnonzero(states)
    if len(assigned) < 2:
        return None
    i = int(np.argmax(np.diff(assigned)))
    return int(assigned[i] + 1), int(assigned[i + 1])


def select_onset(peaks, independent, gap, previous):
    if not peaks or independent is None or gap is None or gap[1] - gap[0] < .8:
        return None
    time = peaks[0]["time"]
    midpoint = (gap[0] + gap[1]) * .5
    # Put the first syllables on the same side of the long break in both
    # models. Do not skip a real pause if the lyric started before it.
    if time < midpoint or time - previous < .8 or any(
        t < midpoint or abs(t - time) > .75 for t in independent.values()
    ):
        return None
    return time


def complete_opening_before_gap(phones, opening_words, start, gap):
    """Find a pause after a complete written opening group, not inside it."""
    if not opening_words or not phones:
        return False
    groups = []
    for phone in phones:
        word = phone["word"].casefold()
        if not groups or groups[-1][0] != word:
            groups.append((word, []))
        groups[-1][1].append(phone)
    n = len(opening_words)
    if len(groups) <= n or [word for word, _ in groups[:n]] != opening_words:
        return False
    early = [p for _, segment in groups[:n] for p in segment]
    return (
        abs(early[0]["start"] - start) <= .25
        and all(p["start"] < p["end"] <= gap[0] + .03 for p in early)
        and all(right["start"] - left["end"] <= .25 for left, right in zip(early, early[1:]))
        and groups[n][1][0]["start"] >= (gap[0] + gap[1]) * .5
    )


def onset_curve(matrix, step, max_unit_seconds=.45):
    """Find the best contiguous prefix from each start, weighting units equally."""
    values = np.asarray(matrix, dtype=float)[::-1, ::-1]
    frames, units = values.shape
    score = np.zeros(frames + 1)
    min_frames = max(1, math.ceil(.020 / step - 1e-7))
    max_frames = max(min_frames, math.floor(max_unit_seconds / step + 1e-7))
    sums = np.vstack((np.zeros(units), values.cumsum(axis=0)))
    for u in range(units):
        nxt = np.full(frames + 1, -np.inf)
        for end in range(min_frames, frames + 1):
            starts = np.arange(max(0, end - max_frames), end - min_frames + 1)
            avg = (sums[end, u] - sums[starts, u]) / (end - starts)
            nxt[end] = np.max(score[starts] + avg)
        score = nxt
    return score[:0:-1] / units


def prefix_peaks(first, second, times, step):
    first = np.asarray(first)
    second = np.asarray(second)
    both = np.isfinite(first) & np.isfinite(second)
    if not both.any():
        return [], None
    a = first[both]
    b = second[both]
    ts = times[both]
    # Standardize each acoustic model within the same search interval.
    z = lambda x: (x - np.median(x)) / max(float(np.std(x)), 1e-5)
    score = (z(a) + z(b)) * .5
    remaining = np.ones(len(ts), dtype=bool)
    peaks = []
    for _ in range(4):
        if not remaining.any():
            break
        idx = int(np.argmax(np.where(remaining, score, -np.inf)))
        peaks.append({"time": float(ts[idx]), "score": float(score[idx]), "mms": float(a[idx]), "tifa": float(b[idx])})
        remaining &= np.abs(ts - ts[idx]) >= .25 - step * .5
    individual_best = {"mms": float(ts[np.argmax(a)]), "tifa": float(ts[np.argmax(b)])}
    return peaks, individual_best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--lyrics", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--audio-sha256", required=True)
    parser.add_argument("--line", action="append", type=int, help="1-based lyric rows; otherwise probe split cues")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preview-srt", type=Path)
    args = parser.parse_args()
    if args.preview_srt and args.line:
        parser.error("--preview-srt requires automatic gap selection")

    import torch
    from huggingface_hub.constants import HF_HUB_CACHE
    from lyric_alignment.backend import _load_tifa, _pipeline, _roman_word, prepare_pronunciations, read_audio, spoken_text
    from lyric_alignment.resources import MMS_REPO, MMS_REVISION, TIFA_COMMIT, cache_root, sha256
    from lyric_alignment.workflow import _write_json
    from subtitle_sync import AlignmentItem, generate_srt, load_lyrics

    doc = json.loads(args.report.read_text(encoding="utf-8"))
    base = doc["acoustic_alignment"]
    _, lyrics = load_lyrics(args.lyrics, require_pairs=True)
    if len(lyrics) != len(base["lines"]) or ("subtitles" in doc and
            [row.ja for row in lyrics] != [row["source"] for row in doc["subtitles"]]):
        raise ValueError("歌词与对齐报告不一致。")
    if sha256(args.audio) != args.audio_sha256:
        raise ValueError("测试音频和 MMS 帧不一致。")
    with np.load(args.frames, allow_pickle=False) as f:
        if "audio_sha256" in f and str(f["audio_sha256"]) != args.audio_sha256:
            raise ValueError("缓存帧的音频校验值不同。")
        times, values, step = f["times"], f["values"], float(f["step"])
    model_dir = Path(HF_HUB_CACHE) / ("models--" + MMS_REPO.replace("/", "--")) / "snapshots" / MMS_REVISION
    vocab = json.loads((model_dir / "vocab.json").read_text(encoding="utf-8"))
    blank = vocab["[PAD]"]
    letters = [token_id for token, token_id in vocab.items() if len(token) == 1 and token in "abcdefghijklmnopqrstuvwxyz'"]
    voiced = np.isin(values.argmax(axis=1), letters)
    background = np.maximum(values[:, blank], np.max(values[:, letters], axis=1) - math.log(2))
    phones_by_line = {}
    for window in base["windows"]:
        for line_id in window["lines"]:
            phones_by_line[line_id] = [p for p in window.get("phones", []) if p["line_id"] == line_id]
    evidence = []
    changes = {}
    torch.set_num_threads(min(6, torch.get_num_threads()))
    root = cache_root()
    engine, vocabulary, config = _load_tifa(root / f"source-{TIFA_COMMIT}", root / "TIFA-1.0")
    pipeline = _pipeline(config, root / "TIFA-1.0")
    waveform = read_audio(args.audio, engine.sample_rate)
    if abs(len(waveform) / engine.sample_rate - base["duration"]) > .05:
        raise ValueError("测试音频与对齐报告时长不同。")
    for i, row in enumerate(base["lines"]):
        lo, hi = row["start"], row["end"]
        if (args.line and i + 1 not in args.line) or lo is None or hi is None:
            continue
        inside = (times >= lo) & (times < hi)
        in_times = times[inside]
        span = internal_gap(voiced[inside])
        gap = (float(in_times[span[0]]), float(in_times[span[1]])) if span else None
        if not args.line and (gap is None or gap[1] - gap[0] < .8):
            continue
        words, _ = prepare_pronunciations(pipeline, [lyrics[i].ja])
        for num in base.get("number_readings", []):
            if num["line_id"] == i:
                word = words[0][num["word_index"]]
                word.select(word.labels.index(num["reading"]))
        prefix = []
        for word in words[0]:
            prefix.append(word)
            if len("".join(_roman_word(w).replace(" ", "") for w in prefix)) >= 10 or len(prefix) >= 4:
                break
        roman = "".join(_roman_word(word).replace(" ", "") for word in prefix)
        if len(roman) < 4 or hi - lo > 20:
            continue
        cropped, origin, phones = tifa_word_scores(engine, vocabulary, waveform, prefix, max(0.0, lo - .20), hi)
        if len(phones) < 2 or not cropped.size:
            continue
        # Score the full prefix in the cue's audio. Its start may move while the
        # retained opposite edge and neighboring subtitles stay in place.
        index = np.flatnonzero(inside)
        mms = values[index][:, [vocab[ch] for ch in roman]] - background[index, None]
        a = onset_curve(mms, step)
        b = onset_curve(cropped, engine.timestep)
        ts = origin + np.arange(len(b)) * engine.timestep
        valid = np.isfinite(b)
        if not valid.any() or not acoustic_scale(cropped):
            continue
        aligned = np.interp(times[index], ts[valid], b[valid], left=-np.inf, right=-np.inf)
        peaks, best = prefix_peaks(a, aligned, times[index], step)
        chosen = select_onset(peaks, best, gap, lo)
        preserved = None
        parts = spoken_text(lyrics[i].ja).split(maxsplit=1)
        if chosen is not None and len(parts) == 2:
            opening, _ = prepare_pronunciations(pipeline, [parts[0]])
            if complete_opening_before_gap(phones_by_line.get(i), [w.text.casefold() for w in opening[0]], lo, gap):
                preserved = parts[0]
                chosen = None
        if chosen is not None:
            changes[i] = chosen
        record = {"line": i + 1, "source": lyrics[i].ja, "window": [lo, hi], "gap": gap,
                  "prefix": roman, "phones": phones, "model_best": best, "peaks": peaks,
                  "selected": chosen, "preserved_opening": preserved}
        evidence.append(record)
        print(i + 1, "previous", round(lo, 3), "gap", gap, "peaks",
              [round(p["time"], 3) for p in peaks], "selected", chosen, "preserved", preserved, flush=True)
    if args.preview_srt:
        args.preview_srt.parent.mkdir(parents=True, exist_ok=True)
        generate_srt([AlignmentItem(changes.get(i, row["start"]), row["end"], lyrics[i].zh)
                      for i, row in enumerate(base["lines"]) if row["start"] is not None], args.preview_srt)
    _write_json(args.output, {"policy": "unconstrained-prefix-search-v2", "audio_sha256": args.audio_sha256,
                            "results": evidence, "changes": len(changes)})


if __name__ == "__main__":
    main()
