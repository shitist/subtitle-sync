"""Compare complete ordered lyric paths without treating every vocal as transcribed."""
from __future__ import annotations

from itertools import groupby

import numpy as np

from .core import Window, coarse_lines, decode_frames, line_bounds, stretched_lines


def _unit_scores(path, targets, owners, evidence):
    # One vote per lyric letter, irrespective of how long it was sustained.
    # Never count inter-word separators or mandatory Viterbi visits as support.
    frames = np.flatnonzero(path >= 0)
    units = path[frames]
    probabilities = np.exp(evidence.values[frames, targets[units]])
    counts = np.bincount(units, minlength=len(targets))
    sums = np.bincount(units, weights=probabilities, minlength=len(targets))
    peaks = np.zeros(len(targets))
    np.maximum.at(peaks, units, probabilities)
    means = sums / np.maximum(counts, 1)
    letters = targets != evidence.vocabulary["|"]
    scores = {}
    for index in np.unique(owners[letters]):
        mask = (owners == index) & letters
        scores[int(index)] = (float(means[mask].mean()), float((peaks[mask] >= .1).mean()))
    return scores


def _difference(a, b):
    return max(abs(a.start - b.start), abs(a.end - b.end))


def _quality(row, units):
    mean, supported = units
    return .5 * mean + .3 * supported + .2 * row.acoustic_score


def _verify(row, rows, duration, run_window):
    # Evaluate each location on its own audio, so the false location cannot
    # win simply because the other one's phones lay outside its TIFA crop.
    i = row.line_id
    low, high = line_bounds(rows, i, duration)
    left, right = max(low, row.start - .35), min(high, row.end + .35)
    if not 0 < right - left <= 24:
        return None
    window = Window(left, right, (i,), (i,))
    result, phones, _, _ = run_window(window, ownership={i: (left, right)}, review=True)
    hit = result[0]
    supported = sum(p["end"] > p["start"] and (p["score"] or 0) >= .10
                    and (p["margin"] or 0) >= .06 for p in phones)
    return {"coverage": hit.coverage, "supported": supported / max(1, len(phones)),
            "score": hit.acoustic_score, "start": hit.start, "end": hit.end}


def _confirmed(row, new, old):
    if (not new or new["start"] is None or new["end"] is None or new["score"] is None
            or new["score"] < .18 or new["coverage"] < .8 or new["supported"] < .55):
        return False
    shared = min(row.end, new["end"]) - max(row.start, new["start"])
    if shared < .55 * (row.end - row.start):
        return False
    if old and old["score"] is not None:
        if new["score"] < old["score"] + .08 or new["supported"] < old["supported"] - .05:
            return False
    return True


def select_paths(rows, path, targets, owners, evidence, duration, run_window):
    """Only replace contiguous changed lines with both lexical and phonetic support."""
    checks = []
    weak = stretched_lines(rows) | {r.line_id for r in rows if r.acoustic_score is not None
                                  and r.acoustic_score < .4 and r.end - r.start >= 1.}
    if not weak or not evidence.labels:
        return checks
    # The extra state is available only before/after the lyrics or at an
    # inter-line separator. A run costs 12 log units plus 2.5 per voiced frame.
    separators = np.flatnonzero(owners < 0)
    gaps = np.unique(np.r_[0, separators, separators + 1, len(targets)])
    pad = evidence.vocabulary["[PAD]"]
    values = evidence.values
    background = np.maximum(values[:, pad], values[:, evidence.labels].max(axis=1) - 2.5)
    other = decode_frames(values, targets, pad, background=(gaps, background, 12.))
    alternate = coarse_lines(other, owners, values, targets, evidence.times, evidence.step, len(rows))
    changed = [i for i, (a, b) in enumerate(zip(rows, alternate))
               if a.start is not None and _difference(a, b) > .04]
    if weak.isdisjoint(changed) or not any(_difference(rows[i], alternate[i]) >= .5 for i in changed):
        return checks
    old_scores = _unit_scores(path, targets, owners, evidence)
    new_scores = _unit_scores(other, targets, owners, evidence)
    for _, group in groupby(enumerate(changed), lambda pair: pair[1] - pair[0]):
        ids = [i for _, i in group]
        moved = [i for i in ids if _difference(rows[i], alternate[i]) >= .5]
        if not moved or weak.isdisjoint(ids) or any(i not in old_scores for i in ids):
            continue
        gains = [_quality(alternate[i], new_scores[i]) - _quality(rows[i], old_scores[i]) for i in ids]
        check = {"line_ids": ids, "original": [rows[i].record() for i in ids],
                 "alternative": [alternate[i].record() for i in ids], "gains": gains,
                 "applied": False, "reason": "insufficient_phrase_gain", "verification": []}
        checks.append(check)
        if (min(gains) < -.02 or np.mean(gains) < .1
                or any(new_scores[i][1] < .7 or new_scores[i][0] < .25 for i in moved)
                or any(alternate[i].end - alternate[i].start < .18 for i in ids)):
            continue
        trial = rows.copy()
        for i in ids:
            trial[i] = alternate[i]
        if any(trial[i].start < line_bounds(trial, i, duration)[0] - .0001
               or trial[i].end > line_bounds(trial, i, duration)[1] + .0001 for i in ids):
            check["reason"] = "neighbor_conflict"
            continue
        check["reason"] = "unconfirmed_phrases"
        for i in moved:
            try:
                new = _verify(trial[i], trial, duration, run_window)
                old = _verify(rows[i], rows, duration, run_window)
            except (ValueError, RuntimeError) as error:
                check.update(error=str(error), reason="verification_failed")
                break
            check["verification"].append({"line_id": i, "old": old, "new": new})
            if not _confirmed(trial[i], new, old):
                break
        else:
            rows[:] = trial
            check.update(applied=True, reason="stronger_phrases")
    return checks
