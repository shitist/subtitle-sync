"""Replay MMS frame scores with an unassigned-audio state, then run the same TIFA refinement."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lyric_alignment.core import (
    coarse_lines, decode_frames, make_targets, merge_refinement, normalize_roman, plan_windows, word_gap_mask,
)


def align_with_background(values, times, step, roman_lines, vocab):
    """A voiced frame may belong to no lyric; a word matches as one unit."""
    target, owners = make_targets(roman_lines, vocab, allow_empty=True)
    blank = vocab["[PAD]"]
    letters = [index for token, index in vocab.items() if len(token) == 1 and token in "abcdefghijklmnopqrstuvwxyz'"]
    # Give unassigned sound a share of the best letter score, without
    # rewarding any particular lyric. Retain the existing score for silence.
    noise = np.maximum(values[:, blank], np.max(values[:, letters], axis=1) - np.log(2))
    extended = np.column_stack((values, noise))
    path = decode_frames(extended, target, values.shape[1], word_gap_mask(target, vocab["|"]))
    return coarse_lines(path, owners, values, target, times, step, len(roman_lines))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path, help="Directory with baseline.json, input.json and frames.npz")
    args = parser.parse_args()
    case = args.case

    import torch
    import subtitle_sync as sync
    from huggingface_hub.constants import HF_HUB_CACHE
    from lyric_alignment.backend import _load_tifa, _mark_pronunciation_issues, _pipeline, _refine_window
    from lyric_alignment.backend import _roman_word, prepare_pronunciations, read_audio
    from lyric_alignment.resources import MMS_REPO, MMS_REVISION, TIFA_COMMIT, cache_root, sha256
    from lyric_alignment.workflow import _write_json

    inputs = json.loads((case / "input.json").read_text(encoding="utf-8"))
    baseline = json.loads((case / "baseline.json").read_text(encoding="utf-8"))
    original = baseline["acoustic_alignment"]
    audio_path = Path(inputs["metadata"]["audio"])
    if baseline["metadata"] != inputs["metadata"] or sha256(audio_path) != inputs["metadata"]["audio_sha256"]:
        raise ValueError("测试输入与原逻辑不一致。")
    model_dir = Path(HF_HUB_CACHE) / ("models--" + MMS_REPO.replace("/", "--")) / "snapshots" / MMS_REVISION
    vocab = json.loads((model_dir / "vocab.json").read_text(encoding="utf-8"))
    with np.load(case / "frames.npz", allow_pickle=False) as frames:
        coarse = align_with_background(frames["values"], frames["times"], float(frames["step"]),
                                       original["romanized_lines"], vocab)
    torch.set_num_threads(min(6, torch.get_num_threads()))
    root = cache_root()
    tifa = root / "TIFA-1.0"
    engine, vocabulary, config = _load_tifa(root / f"source-{TIFA_COMMIT}", tifa)
    pipeline = _pipeline(config, tifa)
    issues = []
    words, _ = prepare_pronunciations(pipeline, inputs["source"], issues=issues)
    for num in original["number_readings"]:
        word = words[num["line_id"]][num["word_index"]]
        if word.text != num["text"]:
            raise ValueError("测试数字读音与原逻辑不一致。")
        word.select(word.labels.index(num["reading"]))
    roman = [normalize_roman(" ".join(_roman_word(word) for word in row)) for row in words]
    if roman != original["romanized_lines"]:
        raise ValueError("测试读音与原逻辑不一致。")
    _mark_pronunciation_issues(coarse, issues)
    audio = read_audio(audio_path, engine.sample_rate)
    duration = original["duration"]
    windows = plan_windows(coarse, duration)
    refined, records = [], []
    for i, window in enumerate(windows, 1):
        record = {"start": window.start, "end": window.end, "lines": list(window.keep_ids)}
        try:
            rows, phones, agreement = _refine_window(engine, vocabulary, audio, words, window, coarse)
            refined.extend(rows)
            record.update(phones=phones, agreement=agreement)
        except (RuntimeError, ValueError) as error:
            record["error"] = str(error)
        records.append(record)
        if i == 1 or i == len(windows) or i % 4 == 0:
            print(f"试验版逐句精对齐 {i}/{len(windows)}", flush=True)
    result = merge_refinement(coarse, refined, duration)
    _mark_pronunciation_issues(result, issues)
    _write_json(case / "trial.json", {"metadata": inputs["metadata"], "policy": "unassigned-word-alignment-v1",
        "acoustic_alignment": {**original, "coarse": [row.record() for row in coarse],
            "refinement": [row.record() for row in refined], "lines": [row.record() for row in result], "windows": records}})
    sync.generate_srt([sync.AlignmentItem(row.start, row.end, text)
                       for row, text in zip(result, inputs["output"]) if row.start is not None], case / "trial.srt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
