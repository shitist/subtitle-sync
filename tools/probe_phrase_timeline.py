"""Run phrase retrieval from audio and bilingual lyrics, with no reference timestamps."""
from __future__ import annotations

import argparse
from pathlib import Path
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lyric_alignment.backend import _load_tifa, _load_tifa_config, _mms_probabilities, _pipeline, prepare_pronunciations, read_audio
from lyric_alignment.conditioned_search import search_conditioned
from lyric_alignment.phone_frames import phone_frames, phone_queries
from lyric_alignment.phrase_search import search_song, search_tokens
from lyric_alignment.resources import prepare_mms, prepare_tifa, sha256
from lyric_alignment.workflow import _write_json
from subtitle_sync import AlignmentItem, generate_srt, load_lyrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--lyrics", type=Path, required=True)
    parser.add_argument("--frames", type=Path)
    parser.add_argument("--audio-sha256")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phonemes", action="store_true")
    parser.add_argument("--conditioned", action="store_true")
    parser.add_argument("--require-voice", action="store_true")
    args = parser.parse_args()
    if args.phonemes and args.conditioned:
        parser.error("choose one TIFA mode")
    if args.require_voice and not args.conditioned:
        parser.error("--require-voice requires --conditioned")

    import torch
    torch.set_num_threads(min(6, torch.get_num_threads()))
    _, lyrics = load_lyrics(args.lyrics, require_pairs=True)
    source, tifa_dir = prepare_tifa()
    checksum = sha256(args.audio)
    def show(i, n):
        if i % 10 == 0 or i == n:
            print("整句检索", i, n, flush=True)
    if args.phonemes:
        engine, vocabulary, config = _load_tifa(source, tifa_dir)
        words, roman = prepare_pronunciations(_pipeline(config, tifa_dir), [row.ja for row in lyrics])
        if args.frames is None:
            values, times, step = phone_frames(engine, read_audio(args.audio, engine.sample_rate),
                progress=lambda t, end: print("音素", round(t), round(end), flush=True))
            cache_path = args.output.with_suffix(".phonemes.npz")
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache_path, values=values, times=times, step=step, audio_sha256=checksum)
        else:
            with np.load(args.frames, allow_pickle=False) as frames:
                if str(frames["audio_sha256"]) != checksum:
                    parser.error("音素缓存和音频的校验值不同")
                values, times, step = frames["values"], frames["times"], float(frames["step"])
        spans, alternatives = search_tokens(values, times, step, phone_queries(words, vocabulary), 0, progress=show)
    else:
        if args.conditioned:
            engine, phoneme_vocab, config = _load_tifa(source, tifa_dir)
        else:
            _, config = _load_tifa_config(source, tifa_dir)
        words, roman = prepare_pronunciations(_pipeline(config, tifa_dir), [row.ja for row in lyrics])
        mms_dir = prepare_mms()
        vocabulary = json.loads((mms_dir / "vocab.json").read_text(encoding="utf8"))
        if args.frames is None:
            values, times, step = _mms_probabilities(read_audio(args.audio, 16000), mms_dir,
                lambda label, done, total: print(label, done, total, flush=True))
        else:
            with np.load(args.frames, allow_pickle=False) as frames:
                cached = str(frames["audio_sha256"]) if "audio_sha256" in frames else args.audio_sha256
                if cached != checksum:
                    parser.error("MMS 缓存和音频的校验值不同")
                values, times, step = frames["values"], frames["times"], float(frames["step"])
        if args.conditioned:
            audio = read_audio(args.audio, engine.sample_rate)
            picks, alternatives, step = search_conditioned(engine, phoneme_vocab, audio, words, roman,
                values, times, step, vocabulary, progress=show, guard_voice=args.require_voice)
            spans = [None if c is None else (c.start*step, c.end*step, c.score) for c in picks]
            times = np.arange(len(audio)//round(step*engine.sample_rate)) * step
        else:
            spans, alternatives = search_song(values, times, step, roman, vocabulary, progress=show)
    rows, srt = [], []
    for i, (line, span, choices) in enumerate(zip(lyrics, spans, alternatives, strict=True)):
        rows.append({"line": i + 1, "source": line.ja, "text": line.zh, "roman": roman[i], "span": span,
                     "candidates": [[float(times[c.start]), float(times[c.end - 1] + step), c.score]
                                    for c in choices]})
        if span:
            srt.append(AlignmentItem(span[0], span[1], line.zh))
    _write_json(args.output.with_suffix(".json"), {"audio_sha256": checksum, "rows": rows})
    generate_srt(srt, args.output.with_suffix(".srt"))


if __name__ == "__main__":
    main()
