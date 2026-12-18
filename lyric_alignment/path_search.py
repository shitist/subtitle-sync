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
    sounded = [p for p in phones if p["end"] > p["start"] and p["score"] is not None]
    return {"coverage": hit.coverage, "supported": supported / max(1, len(phones)),
            "score": hit.acoustic_score, "start": hit.start, "end": hit.end,
            "interior_score": float(np.mean([p["score"] for p in sounded])) if sounded else None}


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


def _select_conservative(rows, path, targets, owners, evidence, duration, run_window):
    """Only replace contiguous changed lines with both lexical and phonetic support."""
    checks = []
    weak = stretched_lines(rows) | {r.line_id for r in rows if r.acoustic_score is not None
                                  and r.acoustic_score < .4 and r.end - r.start >= 1.}
    if not weak or not evidence.labels:
        return checks, None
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
        return checks, None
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
    return checks, other


def _unsupported_voice(path, targets, evidence, peak):
    """Count voiced frames spent waiting between words or on a competing sound."""
    labels = targets[np.maximum(path, 0)]
    assigned = evidence.values[np.arange(len(path)), labels]
    unsupported = evidence.voice & ((path < 0) | (labels == evidence.vocabulary["|"])
                                    | (assigned < peak - np.log(2)))
    counts = np.cumsum(np.stack((unsupported, evidence.voice)), axis=1, dtype=np.int64)

    def measure(row):
        a, b = np.searchsorted(evidence.times + evidence.step / 2, (row.start, row.end))
        bad, total = counts[:, b - 1] - (counts[:, a - 1] if a else 0)
        return float(bad * evidence.step), float(bad / max(1, total))
    return measure


def _verified_gain(row, old, new, quality, gain, relief):
    """Return the evidence for a move, and whether it can stand on its own."""
    if not old or not new or old["score"] is None or new["coverage"] < .8 or new["supported"] < .5:
        return None
    complete = new["start"] is not None and new["end"] is not None and new["score"] is not None
    score = new["score"] if complete else new["interior_score"]
    if score is None or score < .18:
        return None
    if complete:
        shared = min(row.end, new["end"]) - max(row.start, new["start"])
        if shared < .55 * (row.end - row.start):
            return None
    elif new["coverage"] < .9:
        return None
    phone_gain = score - old["score"]
    if phone_gain < -.15 or gain < -.20:
        return None
    # A missing edge, weak phonetics or a near tie cannot initiate a move.
    # Charge a cost for uncertain links so they only move if the rest of the
    # phrase needs them to fit, never as free extensions of a better path.
    value = gain + .15 * relief + .8 * phone_gain
    independent = (complete and gain >= .04 and value >= .14 and phone_gain >= .08
                   and quality >= .3 and score >= .50 and new["supported"] >= .7)
    if (gain < .02 and phone_gain < .10 or quality < .2 or score < .25 or phone_gain < -.04
            or gain < .04 and score < .5 and phone_gain < .05
            or not complete and gain < .04):
        value = min(-.04, value)
    return value, independent


def _best_chain(ids, rows, choices, duration):
    """Maximise support for ordered, non-overlapping runs between stable lines.

    States are keyed by the last choice and whether this run has independent
    confirmation. A weak neighbour can precede or follow a confirmed line.
    """
    low = line_bounds(rows, ids[0], duration)[0]
    high = line_bounds(rows, ids[-1], duration)[1]
    states = {(0, True): (0., low, None)}
    for i in ids:
        following = {}
        options = [(rows[i], 0., False, None), *choices[i]]
        for (previous, confirmed), (total, end, link) in states.items():
            for index, (row, gain, anchor, detail) in enumerate(options):
                if row.start < end - .0001 or (not index and not confirmed):
                    continue
                # Starting a replacement needs more evidence than extending it.
                value = total + gain - (.10 if index and not previous else 0.)
                # A weak match can jump to a different repetition. Prefer a
                # contiguous continuation when competing placements are close
                # in score. Never charge an independently supported restart.
                if previous and index and not anchor:
                    value -= min(.30, .04 * max(0., row.start - end - 1.))
                valid = not index or anchor or (previous != 0 and confirmed)
                key = index, valid
                if key not in following or value > following[key][0]:
                    following[key] = value, row.end, (link, row, detail)
        states = following
    _, link = max(((score, link) for (_, ok), (score, end, link) in states.items()
                   if ok and end <= high + .0001), key=lambda pair: pair[0], default=(0., None))
    selected = []
    while link:
        link, row, detail = link
        if detail:
            selected.append((row, detail))
    return selected[::-1]


def select_paths(rows, path, targets, owners, evidence, duration, run_window):
    original = rows.copy()
    checks, conservative_path = _select_conservative(rows, path, targets, owners, evidence, duration, run_window)
    if not evidence.labels or not evidence.voice.any():
        return checks
    peak = evidence.values[:, evidence.labels].max(axis=1)
    measure = _unsupported_voice(path, targets, evidence, peak)
    # Detect trouble on the initial decode. A first repair can remove most
    # competing voice and still leave a stray syllable across a long pause.
    baseline = {i: measure(row) for i, row in enumerate(original) if row.start is not None}
    seeds = {i for i, (seconds, ratio) in baseline.items() if seconds >= 1.2 and ratio >= .3}
    if not seeds:
        return checks
    before = _unit_scores(path, targets, owners, evidence)
    repaired = {i for i in baseline if rows[i] != original[i]}
    if repaired:
        # Score further moves against the accepted location, never against
        # the much weaker initial decode. Each path owns its frame labels.
        accepted = _unit_scores(conservative_path, targets, owners, evidence)
        measure = _unsupported_voice(conservative_path, targets, evidence, peak)
        for i in repaired:
            before[i] = accepted[i]
            baseline[i] = measure(rows[i])
    separators = np.flatnonzero(owners < 0)
    gaps = np.unique(np.r_[0, separators, separators + 1, len(targets)])
    pad = evidence.vocabulary["[PAD]"]
    candidates = {}
    # Decode whole paths first. Use each path's own neighbours during
    # validation, never the erroneous baseline crop of an adjacent lyric.
    for cost in (.5, 0., 1.5):
        background = np.maximum(evidence.floor, peak - cost)
        alt = decode_frames(evidence.values, targets, pad, background=(gaps, background, 5.))
        trial = coarse_lines(alt, owners, evidence.values, targets, evidence.times, evidence.step, len(rows))
        units = _unit_scores(alt, targets, owners, evidence)
        measure = _unsupported_voice(alt, targets, evidence, peak)
        for i in baseline:
            row = trial[i]
            if i not in units or _difference(rows[i], row) < .45 or row.end - row.start < .18:
                continue
            gain = _quality(row, units[i]) - _quality(rows[i], before[i])
            relief = baseline[i][1] - measure(row)[1]
            candidates.setdefault(i, []).append((trial, cost, _quality(row, units[i]), gain, relief))

    # Unpronounceable lyrics do not split an acoustic run.
    letter_counts = np.bincount(owners[(owners >= 0) & (targets != evidence.vocabulary["|"])],
                                minlength=len(rows))
    timed = [i for i, row in enumerate(rows) if row.start is not None]
    for changed, group in groupby(timed, key=candidates.__contains__):
        ids = list(group)
        if not changed or seeds.isdisjoint(ids):
            continue
        choices = {i: [] for i in ids}
        check = dict(line_ids=ids, applied=False, reason="unconfirmed_compact_path", verification=[])
        checks.append(check)
        for i in ids:
            try:
                old = _verify(rows[i], rows, duration, run_window)
                seen = set()
                for trial, cost, quality, gain, relief in candidates[i]:
                    row = trial[i]
                    key = (row.start, row.end, line_bounds(trial, i, duration))
                    if key in seen:
                        continue
                    seen.add(key)
                    new = _verify(row, trial, duration, run_window)
                    result = _verified_gain(row, old, new, quality, gain, relief)
                    detail = dict(line_id=i, old=old, new=new, background_cost=cost,
                                  start=row.start, end=row.end, quality=quality,
                                  gain=gain, relief=relief, selected=False)
                    check["verification"].append(detail)
                    if result is not None:
                        score, anchor = result
                        # A single short sound may occur many times in a chorus.
                        # It can still move with a verified neighbour.
                        anchor = anchor and int(letter_counts[i]) > 3
                        detail.update(score=score, independent=anchor)
                        if i in repaired and not anchor:
                            continue
                        choices[i].append((row, score, anchor, detail))
            except (ValueError, RuntimeError) as error:
                check.update(error=str(error), reason="verification_failed")
                break
        else:
            selected = _best_chain(ids, rows, choices, duration)
            if not selected:
                continue
            check.update(applied=True, reason="compact_phrases", evaluated_ids=ids,
                         line_ids=[r.line_id for r, _ in selected],
                         original=[rows[r.line_id].record() for r, _ in selected],
                         alternative=[r.record() for r, _ in selected],
                         gains=[info["gain"] for _, info in selected])
            for row, info in selected:
                rows[row.line_id] = row
                info["selected"] = True
    return checks
