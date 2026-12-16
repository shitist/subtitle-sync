"""Recheck a clipped opening word without making adjacent cues compete for frames."""
from dataclasses import replace

import numpy as np


LOOKBACK_SECONDS = 0.50
BOUNDARY_TOLERANCE = 0.08
MIN_OVERLAP = 0.04
MIN_PHONE_SCORE = 0.10
BACKGROUND_MARGIN = 0.06
MIN_EARLY_SUPPORT = 0.04
MIN_EVIDENCE_SECONDS = 0.03
MAX_EVIDENCE_DELAY = 0.08
MAX_ANCHOR_SCORE_LOSS = 0.04
MAX_WORD_END_DRIFT = 0.12
MIN_PREVIOUS_CUE = 0.20


def _word_candidate(scores, floor, left, right, decode):
    # Positive raw scores alone reward longer paths, including weak extensions.
    spans = np.asarray(decode(scores[left:right] - floor), dtype=np.int64) + left
    supports = [float(scores[a:b, i].mean()) if b > a else None
                for i, (a, b) in enumerate(spans)]
    valid = [span for span, support in zip(spans, supports) if support is not None]
    return {
        "start_frame": int(valid[0][0]) if valid else None,
        "end_frame": int(valid[-1][1]) if valid else None,
        "phone_frames": spans.tolist(),
        "phone_scores": supports,
        "score": sum(value or 0.0 for value in supports) / len(supports),
    }


def clipped_opening(spans):
    durations = spans[:, 1] - spans[:, 0]
    return bool(len(durations) and (durations[0] <= 0 or
                len(durations) >= 3 and np.all(durations[:2] <= 1)))


def _early_evidence(scores, floor, spans, boundary, step):
    start = spans[0][0]
    support = np.zeros(max(0, boundary - start), dtype=bool)
    for phone, (left, right) in enumerate(spans):
        stop = min(right, boundary)
        if left < stop:
            support[left - start:stop - start] = scores[left:stop, phone] >= floor[phone] + MIN_EARLY_SUPPORT
    frames = max(2, round(MIN_EVIDENCE_SECONDS / step))
    if len(support) < frames:
        return None
    hits = np.flatnonzero(np.convolve(support, np.ones(frames, dtype=int), mode="valid") == frames)
    return None if not hits.size else start + int(hits[0])


def check_opening_word(scores, bounded, boundary, following, step, decode):
    """Compare the same phones with and without a lead-in before the boundary."""
    valid = bounded[:, 1] > bounded[:, 0]
    if not clipped_opening(bounded) or not valid.any() or not valid[-1]:
        return None
    first = int(bounded[valid][0, 0])
    if abs(first - boundary) * step > BOUNDARY_TOLERANCE:
        return None

    strict_left = max(0, boundary - 1)
    early_left = max(0, boundary - round(LOOKBACK_SECONDS / step))
    right = min(len(scores), following)
    if not early_left < strict_left < right or not first < right:
        return None

    floor = np.maximum(MIN_PHONE_SCORE, np.median(scores[early_left:right], axis=0) + BACKGROUND_MARGIN)
    current = _word_candidate(scores, floor, strict_left, right, decode)
    earlier = _word_candidate(scores, floor, early_left, right, decode)
    check = {"bounded_word": current, "earlier_word": earlier, "phone_floors": floor.tolist()}
    if any(value is None for value in earlier["phone_scores"]):
        check["reason"] = "opening_word_incomplete"
    elif earlier["start_frame"] - early_left <= 1:
        check["reason"] = "opening_at_search_limit"
    elif (boundary - earlier["start_frame"]) * step < MIN_OVERLAP:
        check["reason"] = "no_earlier_opening"
    elif abs(earlier["end_frame"] - int(bounded[-1, 1])) * step > MAX_WORD_END_DRIFT:
        check["reason"] = "opening_detached_from_line"
    else:
        early_scores = np.asarray(earlier["phone_scores"])
        evidence = _early_evidence(scores, floor, earlier["phone_frames"], boundary, step)
        anchored = [present - early_scores[i] for i, (present, span) in enumerate(
            zip(current["phone_scores"], current["phone_frames"]))
            if present is not None and span[0] >= boundary and bounded[i, 0] >= boundary]
        anchor_loss = float(np.mean(anchored[-2:])) if anchored else 0.0
        check.update(early_evidence_frame=evidence, anchor_score_loss=anchor_loss)
        check["reason"] = ("supported" if evidence is not None
                           and (evidence - earlier["start_frame"]) * step <= MAX_EVIDENCE_DELAY
                           and early_scores.min() >= MIN_PHONE_SCORE and anchor_loss <= MAX_ANCHOR_SCORE_LOSS
                           else "earlier_opening_not_stronger")
    return check


def apply_opening_repairs(lines, checks):
    """Move a supported onset, clipping only an overlapping preceding subtitle."""
    repairs = []
    for check in sorted(checks, key=lambda item: item["line_id"]):
        if check["reason"] != "supported":
            continue
        index = check["line_id"]
        row, prev = lines[index], lines[index - 1]
        start = check["candidate_start"]
        if (row.start is None or row.end is None or prev.start is None or prev.end is None
                or not prev.start + MIN_PREVIOUS_CUE <= start < min(row.start, row.end)):
            check["reason"] = "opening_would_break_subtitle_order"
            continue
        prev_end = min(prev.end, start)
        lines[index] = replace(row, start=start, flags=[*row.flags, "tifa_overlap_onset"])
        if prev_end < prev.end:
            lines[index - 1] = replace(prev, end=prev_end, flags=[*prev.flags, "ended_at_next_onset"])
        repairs.append({"line_id": index, "word": check["word"], "old_start": row.start, "start": start,
                        "previous_old_end": prev.end, "previous_end": prev_end})
        check["reason"] = "repaired"
    return repairs
