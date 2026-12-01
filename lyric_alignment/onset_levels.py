"""Bounded rereading of stretched cues using existing MMS scores and vocal levels."""
from dataclasses import replace
import math

import numpy as np

from .core import _score_opening_word, stretched_lines


def frame_levels(audio, times, step, sample_rate=16000):
    """50 ms RMS on MMS's frame grid, measured on pre-normalization audio."""
    centers = np.rint((times + step / 2) * sample_rate).astype(np.int64)
    radius = round(.025 * sample_rate)
    left = np.clip(centers - radius, 0, len(audio) - 1)
    right = np.clip(centers + radius, left + 1, len(audio))
    power = np.empty(len(audio) + 1, dtype=np.float64)
    power[0] = 0
    np.square(audio, out=power[1:], dtype=np.float64)
    np.cumsum(power[1:], out=power[1:])
    return 10 * np.log10(np.maximum((power[right] - power[left]) / (right - left), 1e-12))


def _opening_prefix(units, roman, vocab):
    # Extend short first words, e.g. a → a iya, to get comparable sound evidence.
    ends, letters = [], ""
    for unit in units:
        if not unit:
            continue
        letters += unit
        ends.append(len(letters))
        if len(letters) >= max(4, len(roman.split()[0])):
            break
    if len(letters) < 4 or not roman.replace(" ", "").startswith(letters):
        return None
    return np.asarray([vocab[c] for c in letters], dtype=np.int32), np.asarray(ends), letters


def merge_level_onsets(lines, coarse, tifa_starts, prefix_units, roman_lines, vocab,
                       values, times, step, levels):
    """Rerank opening-phrase candidates in cues that the ordinary merge left stretched."""
    checks, repairs = [], []
    for index in sorted(stretched_lines(lines) & stretched_lines(coarse)):
        row = lines[index]
        check = {"line_id": index, "old_start": row.start, "end": row.end}
        checks.append(check)
        prefix = _opening_prefix(prefix_units[index], roman_lines[index], vocab) if roman_lines[index] else None
        if prefix is None:
            check["reason"] = "missing_opening_phrase"
            continue
        word, breaks, opening = prefix
        lower = next((r.end for r in reversed(lines[:index]) if r.end is not None), 0.0)
        def score(onset):
            return _score_opening_word(values, times, step, word, breaks, vocab["[PAD]"], onset,
                                       lower, row.end, levels=levels)

        original = score(row.start)
        # A 400 ms grid (with ±220 ms of onset slack) covers the remaining cue.
        # Keep the MMS/TIFA proposals too. No new model windows are inferred.
        anchors = set(np.arange(row.start + .4, row.end - .25, .4).round(6).tolist())
        anchors.update(s for s in (coarse[index].start, tifa_starts.get(index))
                       if s is not None and row.start < s < row.end)
        alternatives = [score(onset) for onset in sorted(anchors)]
        candidates = [c for c in alternatives if c["complete"] and c["word_start"] >= row.start + .25]
        check.update(opening=opening, current=original, candidates=len(candidates))
        if not candidates:
            check["reason"] = "no_supported_later_phrase"
            continue

        ref = max(c["level_dbfs"] for c in [original, *candidates] if c.get("level_dbfs") is not None)

        def rank(candidate):
            level = candidate.get("level_dbfs")
            deficit = 0.0 if level is None else max(0.0, ref - level)
            # One capped penalty over the matched morae, rather than adding a
            # loudness reward for every frame the decoder can keep occupied.
            return math.log(max(candidate["score"], 1e-12)) - .05 * min(16.0, deficit)

        best = max(candidates, key=rank)
        check.update(reference_dbfs=ref, candidate=best, current_rank=rank(original), candidate_rank=rank(best))
        if rank(best) - rank(original) < math.log(1.2) or (original["complete"] and best["score"] < .8 * original["score"]):
            check["reason"] = "later_phrase_not_stronger"
            continue
        lines[index] = replace(row, start=best["word_start"], flags=[*row.flags, "level_onset_verified"])
        repairs.append({"line_id": index, "old_start": row.start, "start": best["word_start"], "end": row.end})
        check["reason"] = "repaired"
    return checks, repairs
