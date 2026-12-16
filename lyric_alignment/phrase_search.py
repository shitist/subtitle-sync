"""Retrieve complete lyric phrases and assemble an ordered acoustic timeline."""
from dataclasses import dataclass
import math

import numpy as np
from numba import njit

from .core import normalize_roman


@dataclass(frozen=True)
class Candidate:
    start: int
    end: int
    score: float


@njit(cache=True)
def _match(matrix, gaps, longest, wait_cost):
    n, count = matrix.shape
    values = np.zeros((n + 1, count), np.float32)
    for k in range(count):
        for t in range(n):
            values[t + 1, k] = values[t, k] + matrix[t, k]
    previous = np.zeros(n + 1, np.float32)
    origins = np.arange(n + 1, dtype=np.int32)
    for k in range(count):
        started = np.empty(n + 1, np.float32)
        from_frame = np.empty(n + 1, np.int32)
        for t in range(n + 1):
            best = previous[t]
            src = t
            for g in range(1, min(gaps[k], t) + 1):
                score = previous[t - g] - g * wait_cost
                if score > best:
                    best = score
                    src = t - g
            started[t] = best
            from_frame[t] = origins[src]
        active = np.full(n + 1, -np.inf, np.float32)
        beginning = np.full(n + 1, -1, np.int32)
        for end in range(k + 1, n + 1):
            best = -np.inf
            start = -1
            for at in range(end - 1, max(k - 1, end - longest - 1), -1):
                # A held vowel cannot outweigh several mismatched consonants.
                evidence = (values[end, k] - values[at, k]) / (end - at)
                score = started[at] + evidence
                if score > best:
                    best = score
                    start = at
            if start >= 0:
                active[end] = best
                beginning[end] = from_frame[start]
        previous = active
        origins = beginning
    return previous / count, origins


def retrieve_candidates(relative, tokens, word_starts, step, *, per_bin=3):
    """Find alternatives across the whole waveform, not an existing cue."""
    assert len(tokens) == len(word_starts) and len(tokens)
    matrix = np.ascontiguousarray(relative[:, tokens], dtype=np.float32)
    gaps = np.where(word_starts, round(1.8 / step), round(.16 / step)).astype(np.int32)
    gaps[0] = 0
    scores, beginnings = _match(matrix, gaps, max(1, round(1.2 / step)), .8 * step)
    kept = []
    bucket = max(1, round(.75 / step))
    by_bucket = [[] for _ in range(len(scores) // bucket + 1)]
    order = np.argsort(-scores, kind="stable")
    for end in order:
        start, value = int(beginnings[end]), float(scores[end])
        local = by_bucket[end // bucket]
        if start < 0 or not math.isfinite(value) or len(local) >= per_bin:
            continue
        if any(abs(other - end) * step < .14 for other in local):
            continue
        kept.append(Candidate(start, int(end), value))
        local.append(end)
    return kept


def ordered_timeline(candidates, weights, *, missing_score=-2.5):
    """Maximum-evidence non-overlapping chain, with an explicit unmatched option."""
    # Map an end frame to (cumulative evidence, predecessor, latest selection).
    best = {0: (0., None, None)}
    for choices, weight in zip(candidates, weights, strict=True):
        times = sorted(best)
        running = None
        at = 0
        current = {end: (item[0] + missing_score * weight, item, None) for end, item in best.items()}
        for choice in sorted(choices, key=lambda item: item.start):
            while at < len(times) and times[at] <= choice.start:
                item = best[times[at]]
                if running is None or item[0] > running[0]:
                    running = item
                at += 1
            if running is None:
                continue
            score = running[0] + choice.score * weight
            if choice.end not in current or score > current[choice.end][0]:
                current[choice.end] = (score, running, choice)
        # A higher-scoring prefix that finishes earlier dominates a later one.
        best = {}
        maximum = -np.inf
        for end, item in sorted(current.items()):
            if item[0] > maximum:
                best[end] = item
                maximum = item[0]
    chain = []
    cursor = max(best.values(), key=lambda item: item[0])
    while cursor[1] is not None:
        chain.append(cursor[2])
        cursor = cursor[1]
    return chain[::-1]


def search_tokens(log_probs, times, step, queries, blank_id, *, progress=None):
    """Use only acoustic frames and token sequences to search the complete song."""
    # A frame can belong to other speech or music. No caption has to own it.
    gap = np.maximum(log_probs[:, blank_id], log_probs.max(axis=1) - math.log(2))
    relative = log_probs - gap[:, None]
    candidates, weights = [], []
    cache = {}
    for index, (units, starts) in enumerate(queries):
        key = tuple(units), tuple(starts)
        if key not in cache:
            cache[key] = retrieve_candidates(relative, units, starts, step) if units else []
        candidates.append(cache[key])
        weights.append(math.sqrt(max(1, len(units))) * min(1., len(units) / 8.))
        if progress:
            progress(index + 1, len(queries))
    chosen = ordered_timeline(candidates, weights)
    spans = [None if c is None else (float(times[c.start]), float(times[c.end - 1] + step), c.score)
             for c in chosen]
    return spans, candidates


def search_song(log_probs, times, step, roman, vocabulary, *, progress=None):
    queries = []
    for row in roman:
        parts = normalize_roman(row).split()
        queries.append(([vocabulary[letter] for word in parts for letter in word],
                        [i == 0 for word in parts for i in range(len(word))]))
    return search_tokens(log_probs, times, step, queries, vocabulary["[PAD]"], progress=progress)


def repeat_regions(roman):
    nearest = {}
    segments = []
    for index, text in enumerate(roman):
        key = normalize_roman(text).replace(" ", "")
        if not 2 <= len(key) <= 24:
            continue
        previous = nearest.get(key)
        nearest[key] = index
        if previous is not None and index - previous <= 5:
            segments.append((previous, index))
    merged = []
    for first, last in sorted(segments):
        if merged and first <= merged[-1][1]:
            merged[-1] = merged[-1][0], max(last, merged[-1][1])
        else:
            merged.append((first, last))
    return merged


def _offer_path(states, key, score, path):
    options = states.setdefault(key, [])
    options.append((score, path))
    options.sort(key=lambda item: item[0], reverse=True)
    del options[2:]


def joint_paths(candidates, weights, groups, step, *, missing_score=-.72):
    """Keep the two best paths through a bounded repeat region, including skips."""
    states = {(None, None): [(0., ())]}
    for line, (choices, weight) in enumerate(zip(candidates, weights, strict=True)):
        next_states = {}
        for (last_line, previous), paths in states.items():
            for total, path in paths:
                _offer_path(next_states, (last_line, previous), total + missing_score * weight, (*path, None))
                for choice in choices:
                    overlap = 0 if previous is None else max(0, previous.end - choice.start)
                    if previous is not None and choice.start <= previous.start:
                        continue
                    if overlap and (groups[line] == groups[last_line]
                                    or overlap * step > .35
                                    or overlap > .45 * min(previous.end - previous.start, choice.end - choice.start)):
                        continue
                    _offer_path(next_states, (line, choice), total + choice.score * weight - .35 * overlap * step,
                                (*path, choice))
        states = next_states
    ranked = sorted((entry for paths in states.values() for entry in paths), key=lambda item: item[0], reverse=True)
    return ranked[:2]


def _vocal_candidates(relative, tokens, starts, voice, step, duration_hint):
    options = []
    active = np.flatnonzero(voice)
    edge_slack = round(.08 / step)
    for candidate in retrieve_candidates(relative, tokens, starts, step, per_bin=3):
        left, right = candidate.start, candidate.end
        # The token score is an average, so flat high-confidence frames can
        # tie with a one-frame alignment. Recover adjacent matching edge frames.
        first_frame = max(0, left - edge_slack)
        last_frame = min(len(relative), right + edge_slack)
        while left > first_frame and relative[left - 1, tokens[0]] > 0:
            left -= 1
        while right < last_frame and relative[right, tokens[-1]] > 0:
            right += 1
        first, last = np.searchsorted(active, [left, right])
        inside = active[first:last]
        length = (right - left) * step
        if (not len(inside) or length < max(.09, len(tokens) * .011) or candidate.score < -.95
                or (inside[0] - left) * step > .22 or (right - inside[-1] - 1) * step > .22
                or (len(inside) > 1 and np.max(np.diff(inside)) * step > 1.2)
                or len(inside) < max(2, math.ceil(.12 * (right - left)))):
            continue
        timing = min(.22, .07 * abs(math.log(length / duration_hint)))
        options.append(Candidate(left, right, candidate.score - timing))

    distinct = []
    for item in sorted(options, key=lambda candidate: candidate.score, reverse=True):
        if any(abs(previous.start - item.start) * step < .22 and abs(previous.end - item.end) * step < .22
               for previous in distinct):
            continue
        distinct.append(item)
        if len(distinct) == 48:
            break
    return distinct


def _anchor(roman, row, index):
    return (row.start is not None and row.end is not None and .12 <= row.end - row.start < 8.
            and row.coverage >= .75 and row.acoustic_score is not None and row.acoustic_score >= .045
            and not any(flag.startswith("g2p_missing_") for flag in row.flags)
            and roman[max(0, index - 4):index + 5].count(roman[index]) == 1)


def review_repeated_phrases(roman, coarse, duration, evidence):
    """Find alternative performances without changing presentation cue times."""
    values, times, step, vocabulary = evidence.values, evidence.times, evidence.step, evidence.vocabulary
    reports = []
    hints = [row.end - row.start for row in coarse if row.start is not None and row.end is not None
             and .4 <= row.end - row.start < 6.]
    typical = float(np.median(hints)) if hints else 1.5
    voiced = np.flatnonzero(evidence.voice)
    voice_end = float(times[voiced[-1]] + step + .2) if len(voiced) else duration
    for first, last in repeat_regions(roman):
        before = next((i for i in range(first - 1, -1, -1) if _anchor(roman, coarse[i], i)), None)
        after = next((i for i in range(last + 1, len(coarse)) if _anchor(roman, coarse[i], i)), None)
        left = coarse[before].end if before is not None else 0.
        right = coarse[after].start if after is not None else min(duration, voice_end)
        ids = list(range(first, last + 1))
        report = {"line_ids": ids, "anchors": {"left_line_id": before, "right_line_id": after, "start": left,
                                                "end": right, "end_source": "neighbor" if after is not None else "last_voice"},
                  "best": None, "alternate": None, "margin": None, "status": "no_supported_path", "reasons": []}
        reports.append(report)
        if right - left > 48.:
            report["status"] = "search_range_too_wide"
            continue
        a, b = np.searchsorted(times + step / 2, [left, right])
        if a == b:
            continue
        excerpt = values[a:b]
        floor = np.maximum.reduce([evidence.floor[a:b], excerpt.max(axis=1) - math.log(2)])
        relative = excerpt - floor[:, None]
        choices, weights, groups = [], [], []
        queries = {}
        for index in ids:
            parts = normalize_roman(roman[index]).split()
            phrase = "".join(parts)
            groups.append(phrase)
            weights.append(max(.25, math.sqrt(len(phrase)) * min(1., len(phrase) / 8.)))
            if not parts:
                choices.append([])
                continue
            tokens = [vocabulary[letter] for letter in phrase]
            starts = [i == 0 for word in parts for i in range(len(word))]
            key = tuple(tokens), tuple(starts)
            if key not in queries:
                hint = min(4., max(.24, typical * len(tokens) / 12.))
                queries[key] = _vocal_candidates(relative, tokens, starts, evidence.voice[a:b], step, hint)
            choices.append(queries[key])

        def entry(index, candidate):
            if candidate is None:
                return {"line_id": index, "start": None, "end": None, "score": None}
            return {"line_id": index, "start": float(times[a + candidate.start]),
                    "end": min(duration, float(times[a + candidate.end - 1] + step)), "score": candidate.score}

        report["candidates"] = [{"line_id": index, "found": len(options),
                                  "alternatives": [entry(index, item) for item in options[:6]]}
                                 for index, options in zip(ids, choices, strict=True)]
        paths = joint_paths(choices, weights, groups, step)
        for key, (score, path) in zip(("best", "alternate"), paths):
            timeline = [entry(index, candidate) for index, candidate in zip(ids, path, strict=True)]
            matched = [item for item in timeline if item["start"] is not None]
            overlap = [{"previous_line_id": earlier["line_id"], "line_id": later["line_id"]}
                       for earlier, later in zip(matched, matched[1:]) if earlier["end"] > later["start"]]
            report[key] = {"score": score, "lines": timeline, "acoustic_overlaps": overlap}
        selected = [item for item in report["best"]["lines"] if item["start"] is not None]
        if not selected:
            continue
        if report["alternate"] is not None:
            report["margin"] = report["best"]["score"] - report["alternate"]["score"]
            if report["margin"] <= .25:
                report["reasons"].append("paths_have_similar_evidence")
        if len(selected) < len(ids):
            report["reasons"].append("lines_without_match")
        if selected[0]["start"] - left <= .08 or right - selected[-1]["end"] <= .08:
            report["reasons"].append("candidate_at_search_limit")
        report["status"] = "ambiguous" if report["reasons"] else "candidate"
    return reports
