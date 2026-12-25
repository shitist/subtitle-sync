"""Build reviewable, independent phonetic boundary hypotheses."""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from .core import LineSpan, Window, line_bounds


EDGE_SLOP = .04
MAX_OVERLAP_SEARCH = .25


class VocalEvidence:
    def __init__(self, values, times, step, vocabulary):
        self.values = values
        self.times = times
        self.step = step
        self.vocabulary = vocabulary
        self.labels = [value for key, value in vocabulary.items() if len(key) == 1 and key in "abcdefghijklmnopqrstuvwxyz'"]
        self.floor = np.maximum(values[:, vocabulary["[PAD]"]], values[:, vocabulary["|"]])
        self.voice = values[:, self.labels].max(axis=1) > self.floor

    def interval(self, start, end, letters=""):
        left, right = np.searchsorted(self.times + self.step / 2, (start, end))
        labels = sorted({self.vocabulary[token] for token in letters if token in self.vocabulary})
        letter_hits = (self.values[left:right, labels].max(axis=1) > self.floor[left:right]
                       if labels else np.zeros(right - left, dtype=bool))
        return {"frames": int(right - left), "voiced_frames": int(self.voice[left:right].sum()),
                "edge_letter_frames": int(letter_hits.sum())}

    def boundary_support(self, start, end, letters):
        """CTC may leave frames blank inside a sustained phone. Retain near-peak evidence."""
        left, right = np.searchsorted(self.times + self.step / 2, (start, end))
        labels = sorted({self.vocabulary[token] for token in letters if token in self.vocabulary})
        if not labels or left == right:
            return 0
        emission = self.values[left:right]
        edge = emission[:, labels].max(axis=1)
        return int(np.count_nonzero((edge >= math.log(.045)) &
                   (edge >= emission[:, self.labels].max(axis=1) - math.log(2))))

    def longest_quiet(self, start, end):
        left, right = np.searchsorted(self.times + self.step / 2, (start, end))
        active = np.flatnonzero(self.voice[left:right])
        return float((np.diff(np.r_[-1, active, right - left]) - 1).max() * self.step)


def edge_observation(phones, side):
    if not phones:
        return None
    phone = phones[0 if side == "start" else -1]
    return {"word": phone["word"], "phone": phone["phone"], "start": phone["start"], "end": phone["end"],
            "score": phone.get("score"), "margin": phone.get("margin"), "missing": phone["end"] <= phone["start"]}


def needs_endpoint_check(row, phones, base):
    if base.start is None or base.end is None:
        return False
    if row is None or not phones or row.start is None or row.end is None:
        return True
    return (row.coverage < .8 or row.end - row.start < .46 * (base.end - base.start)
            or any(not _phone_supported(phone) for phone in (phones[0], phones[-1]))
            or any(abs(getattr(row, side) - getattr(base, side)) > EDGE_SLOP for side in ("start", "end")))


def endpoint_windows(coarse, line_id, duration):
    """Vary the crop and surrounding words while keeping neighboring anchors."""
    base = coarse[line_id]
    before = next((item for item in reversed(coarse[:line_id]) if item.start is not None), None)
    after = next((item for item in coarse[line_id + 1:] if item.end is not None), None)
    low, high = line_bounds(coarse, line_id, duration)
    allowed = (max(0., low - MAX_OVERLAP_SEARCH), min(duration, high + MAX_OVERLAP_SEARCH))
    left_limit = before.start if before else 0.
    right_limit = after.end if after else duration
    solo = Window(max(left_limit, base.start - .7), min(right_limit, base.end + .7), (line_id,), (line_id,))
    left, right = max(left_limit, base.start - 1.9), min(right_limit, base.end + 1.9)
    context = ([before.line_id] if before and before.start >= left else []) + [line_id]
    context += [after.line_id] if after and after.end <= right else []
    wide = Window(left, right, tuple(context), (line_id,))
    if not (0 < solo.end - solo.start <= 24 and 0 < wide.end - wide.start <= 24):
        return []
    if abs(wide.start - solo.start) < EDGE_SLOP and abs(wide.end - solo.end) < EDGE_SLOP and wide.context_ids == solo.context_ids:
        return []
    return [("isolated", solo, {line_id: allowed}), ("wider_context", wide, {line_id: allowed})]


def _phone_supported(phone):
    return (phone is not None and phone["end"] > phone["start"]
            and phone.get("score") is not None and phone["score"] >= .10
            and phone.get("margin") is not None and phone["margin"] >= .06)


def edge_word_evidence(phones, side):
    """Record completeness separately from the single phone at a phrase boundary."""
    ordered = phones if side == "start" else reversed(phones)
    word = []
    for phone in ordered:
        if word and phone["word"] != word[0]["word"]:
            break
        word.append(phone)
    if not word:
        return None
    supported = [phone for phone in word if _phone_supported(phone)]
    return {
        "phones": len(word),
        "sounded": sum(phone["end"] > phone["start"] for phone in word),
        "supported": len(supported),
        "supported_seconds": sum(phone["end"] - phone["start"] for phone in supported),
    }


def _edge_sources(side, base, phones, row, contexts, overlap):
    original = edge_observation(phones, side)
    result = []
    if original is not None:
        result.append(("grouped", original, row.coverage if row else 0., edge_word_evidence(phones, side), None))
    for attempt in contexts:
        phone = attempt.get(side)
        if phone and (original is None or phone["word"] == original["word"]):
            result.append((attempt.get("mode", "context"), phone, attempt.get("coverage", 0.),
                           attempt.get(f"{side}_word"), attempt))
    if side == "start" and original and overlap:
        earlier = overlap.get("earlier_word", {})
        start, scores = overlap.get("candidate_start"), earlier.get("phone_scores", [])
        floors, spans = overlap.get("phone_floors", []), earlier.get("phone_frames", [])
        if (start is not None and scores and scores[0] is not None and floors and spans
                and overlap.get("reason") in {"supported", "earlier_opening_not_stronger", "opening_at_search_limit"}
                and all(score is not None for score in scores)):
            a, b = spans[0]
            result.append(("overlap_opening", {**original, "start": start, "end": start + (b - a) * .01,
                          "missing": b <= a, "score": scores[0], "margin": scores[0] - floors[0]},
                           row.coverage if row else 0., {"phones": len(scores), "sounded": len(scores),
                           "supported": sum(score >= floor for score, floor in zip(scores, floors)),
                           "supported_seconds": sum((b - a) * .01 for (a, b), score, floor
                                                    in zip(spans, scores, floors) if score >= floor)}, overlap))
    return original, result


def _compatible_support(phone, other, side):
    if phone["phone"] != other["phone"]:
        return 0.
    distance = abs(phone[side] - other[side])
    overlap = min(phone["end"], other["end"]) - max(phone["start"], other["start"])
    # Divergent edges may describe the same sustained phone. Weigh shared frames
    # and proximity continuously, and use an observed edge rather than their mean.
    support = math.exp(-distance / .09)
    if overlap > 0:
        support += .5 * overlap / min(phone["end"] - phone["start"], other["end"] - other["start"])
    return support


def _consensus_adjustment(reasons, score, shift, expands, movement, soft_hits, strong_phrase,
                          contextual, phone, side, original_duration):
    """Let agreement across distinct crops offset soft risks, never a physical limit."""
    penalties = {"possible_lost_edge_audio": .35, "insufficient_contraction_support": .3,
                 "large_phrase_contraction": .45, "weak_edge_phoneme_support": .25,
                 "missing_voice_or_edge_support": .35, "large_expansion_without_confirmation": .45}
    if not reasons or any(r not in penalties for r in reasons) or not movement:
        return None
    votes = {name for name, other in contextual if name in ("grouped", "isolated", "wider_context")
             and phone["phone"] == other["phone"] and abs(phone[side] - other[side]) <= .05}
    if len(votes) < 3 or not strong_phrase or shift > min(.95, original_duration * .55):
        return None
    frames = max(1, movement["frames"])
    support = max(movement["edge_letter_frames"], soft_hits) / frames
    if expands:
        if movement["voiced_frames"] < .5 * frames or support < .15:
            return None
    elif support >= .5:
        return None
    return score - sum(penalties[r] for r in set(reasons))


def _prefer_complete_onset(candidate, contexts, baseline):
    """Reconsider a delayed first word only when the competing crops lack a reliable onset."""
    if (candidate["source"] != "grouped" or candidate["reasons"] != ["insufficient_contraction_support"]
            or candidate["position"] <= baseline or candidate["coverage"] < .85):
        return False
    phone, word = candidate["phone"], candidate["word_evidence"]
    if (not word or word["phones"] < 2 or word["supported"] != word["phones"]
            or phone["margin"] < .16 or phone["end"] - phone["start"] < .025):
        return False
    # Preserve credible audio in the discarded interval, including weak CTC hits.
    edge, move = candidate["edge_support"], candidate["movement_support"]
    if (not edge or edge["edge_letter_frames"] < 2 or not move or not move["frames"]
            or max(move["edge_letter_frames"], candidate["soft_edge_frames"]) >= .18 * move["frames"]):
        return False
    modes = set()
    for attempt in contexts:
        rival = attempt.get("start")
        if not rival or rival.get("missing") or attempt.get("error"):
            continue
        if (rival["word"] != phone["word"] or rival.get("score") is None or rival.get("margin") is None
                or _phone_supported(rival) or rival["score"] >= phone["score"]
                or rival["margin"] >= phone["margin"]):
            return False
        # The same one-frame hit at a shared ownership limit is not independent corroboration.
        bounds = attempt.get("ownership")
        if (bounds and abs(rival["start"] - bounds[0]) <= EDGE_SLOP
                and rival["end"] - rival["start"] <= .013 and rival["start"] <= baseline + EDGE_SLOP):
            modes.add(attempt.get("mode"))
    return {"isolated", "wider_context"} <= modes


def _rank_boundary(side, base, phones, row, contexts, evidence, roman, bounds, overlap):
    old = getattr(base, side)
    original, sources = _edge_sources(side, base, phones, row, contexts, overlap)
    detail = {"baseline": old, "mms": old, "tifa": original[side] if original and not original["missing"] else None,
              "edge_phone": original, "proposed": None, "status": "rejected", "reasons": [],
              "context_positions": [attempt[side][side] for attempt in contexts
                                    if attempt.get(side) and not attempt[side].get("missing")],
              "applied": False, "alternatives": []}
    if f"g2p_missing_{side}" in base.flags:
        detail["reasons"].append("missing_edge_reading")
        return detail
    normalized = roman.replace(" ", "")
    letters = normalized[:2] if side == "start" else normalized[-2:]
    original_duration = base.end - base.start
    contextual = [(source, phone) for source, phone, coverage, _, _ in sources
                  if coverage >= .74 and _phone_supported(phone)]
    for source, phone, coverage, word, attempt in sources:
        opening_supported = (source == "overlap_opening" and phone["score"] >= .10 and phone["margin"] >= 0)
        if phone.get("missing") or not (_phone_supported(phone) or opening_supported) or coverage < .68:
            continue
        position = phone[side]
        shift = abs(position - old)
        if shift <= .005:
            continue
        a, b = sorted((position, old))
        expands = position < old if side == "start" else position > old
        movement = evidence.interval(a, b, letters) if evidence is not None else None
        edge = evidence.interval(phone["start"], phone["end"], letters) if evidence is not None else None
        soft_hits = evidence.boundary_support(a, b, letters) if isinstance(evidence, VocalEvidence) else 0
        agreement = max((_compatible_support(phone, other, side) for name, other in contextual if name != source),
                        default=0.)
        span = phone["end"] - phone["start"]
        complete = word is not None and (word["sounded"] == word["phones"]
                   and word["supported"] >= math.ceil(.65 * word["phones"]) and word["supported_seconds"] >= .04)
        sustained = (span >= .075 and phone["score"] >= .24 and phone["margin"] >= .16)
        strong_phrase = complete and coverage >= .85 and phone["score"] >= .24 and phone["margin"] >= .16
        reasons = []
        if source == "overlap_opening":
            if attempt.get("reason") != "supported":
                reasons.append(attempt["reason"])
        elif attempt:
            if min(position - attempt["start_time"], attempt["end_time"] - position) <= EDGE_SLOP:
                reasons.append("candidate_at_crop_limit")
            ownership = attempt.get("ownership")
            if ownership and min(position - ownership[0], ownership[1] - position) <= EDGE_SLOP:
                reasons.append("candidate_at_ownership_limit")
        if position < bounds[0] - .001 or position > bounds[1] + .001:
            reasons.append("neighbor_acoustic_overlap")
        if shift > .36 and expands:
            continuous = (isinstance(evidence, VocalEvidence) and evidence.longest_quiet(a, b) < .18
                          and movement["voiced_frames"] >= math.ceil(.5 * movement["frames"]))
            if not (continuous and agreement >= .70 and strong_phrase and soft_hits >= 4 and shift <= .85):
                reasons.append("interlude_protection" if not continuous else "large_expansion_without_confirmation")
        elif shift > .025 and expands:
            active = movement and movement["voiced_frames"] >= max(1, math.ceil(.15 * movement["frames"]))
            matches = edge and edge["edge_letter_frames"] > 0
            # Continuing a strong vowel with agreement can be real even when
            # MMS has already emitted its CTC label, but only over a short tail.
            sustained_tail = (side == "end" and sustained and shift <= .22 and agreement >= .38
                              and position - max(old, phone["start"]) >= shift * .5)
            if not (active and matches and (agreement >= .24 or strong_phrase or shift <= .08)
                    or soft_hits >= 2 and (agreement >= .44 or strong_phrase and sustained)
                    or sustained_tail
                    or shift <= .065 and strong_phrase and (agreement >= .24 or span >= .055)):
                reasons.append("missing_voice_or_edge_support")
        elif shift > .065:
            if (movement and movement["edge_letter_frames"] >= max(2, math.ceil(.18 * movement["frames"]))
                    and not (agreement >= .95 and strong_phrase and shift <= .45)):
                reasons.append("possible_lost_edge_audio")
            if not (agreement >= .35 and (span >= .025 or strong_phrase)
                    or strong_phrase and (shift <= .20 or edge and edge["edge_letter_frames"] >= 2)):
                reasons.append("insufficient_contraction_support")
            if shift > max(.70, .46 * original_duration):
                reasons.append("large_phrase_contraction")
        elif shift > .025 and not (complete or agreement >= .30 or sustained):
            reasons.append("weak_edge_phoneme_support")
        if span <= .013 and not (complete or agreement >= .35) and shift > .025:
            reasons.append("weak_edge_phoneme_support")
        score = (phone["score"] + .36 * min(phone["margin"], 1.) + .38 * min(agreement, 1.4)
                 + .18 * complete + .12 * sustained + .08 * (source == "grouped") - .28 * shift)
        adjusted = _consensus_adjustment(reasons, score, shift, expands, movement, soft_hits, strong_phrase,
                                         contextual, phone, side, original_duration)
        outweighed = []
        if adjusted is not None and adjusted >= .9:
            score, outweighed, reasons = adjusted, reasons, []
        detail["alternatives"].append({
            "source": source, "position": position, "phone": phone, "word_evidence": word, "coverage": coverage,
            "agreement": agreement, "score": score, "reasons": list(dict.fromkeys(reasons)),
            "outweighed": outweighed,
            "movement_support": movement, "edge_support": edge, "soft_edge_frames": soft_hits,
        })
    detail["alternatives"].sort(key=lambda candidate: candidate["score"], reverse=True)
    usable = next((option for option in detail["alternatives"] if not option["reasons"]), None)
    if side == "start" and usable is None:
        for option in detail["alternatives"]:
            if _prefer_complete_onset(option, contexts, old):
                option["outweighed"], option["reasons"] = option["reasons"], []
                option["decision"] = "complete_word_over_clipped_onsets"
                usable = option
                break
    best = usable or next(iter(detail["alternatives"]), None)
    if best:
        detail.update(hypothesis=best["position"], source=best["source"], reasons=best["reasons"],
                      movement_support=best["movement_support"], edge_support=best["edge_support"])
    if usable:
        detail.update(proposed=usable["position"], status="candidate")
    elif best and "neighbor_acoustic_overlap" in best["reasons"]:
        detail["status"] = "possible_acoustic_overlap"
    elif not best and _phone_supported(original) and abs(original[side] - old) <= .005:
        detail["status"] = "agrees_with_baseline"
    elif not best:
        detail["reasons"] = ["missing_edge_phoneme" if not original or original["missing"]
                             else "weak_edge_phoneme_support"]
    return detail


def _minimum_duration(base, roman):
    original = base.end - base.start
    return min(.46 * original, max(.15, .36 * original, len(roman.replace(" ", "")) * .023))


def _choose_boundaries(base, row, checks, preferred, duration, roman):
    minimum = _minimum_duration(base, roman)
    start, end = base.start, base.end
    flags = list(dict.fromkeys(base.flags + (row.flags if row else [])))
    preferred_start = (preferred.start if preferred and preferred.start is not None and
                       {"tifa_onset_verified", "level_onset_verified"}.intersection(preferred.flags) else None)
    reason = []
    if preferred_start is not None and end - preferred_start >= min(minimum, .20):
        start = preferred_start
        checks["start"].update(applied=True, proposed=start, status="applied", source="verified_first_word")
        flags.extend(flag for flag in preferred.flags if flag.endswith("_onset_verified") and flag not in flags)
    options = [(side, option) for side, part in checks.items() if part["status"] == "candidate"
               for option in part["alternatives"] if not option["reasons"]]
    options.sort(key=lambda pair: pair[1]["score"], reverse=True)
    for side, option in options:
        if checks[side]["applied"]:
            continue
        proposed = option["position"]
        a, b = (proposed, end) if side == "start" else (start, proposed)
        if 0 <= a < b <= duration + .02 and b - a >= min(minimum, end - start):
            start, end = a, b
            checks[side].update(applied=True, status="applied", proposed=proposed, hypothesis=proposed,
                                source=option["source"], reasons=[], movement_support=option["movement_support"],
                                edge_support=option["edge_support"])
        else:
            blocker = "implausible_combined_duration"
            option["reasons"].append(blocker)
            checks[side].update(status="rejected", reasons=option["reasons"])
            reason.append(blocker)
    used = [side for side, part in checks.items() if part["applied"]]
    if used:
        if used != ["start", "end"]:
            flags.append("partial_tifa_refinement")
        return LineSpan(base.line_id, start, end, "refined", row.coverage if row else base.coverage,
                        row.acoustic_score if row and row.acoustic_score is not None else base.acoustic_score,
                        flags), reason
    flags.insert(0, "refinement_unresolved" if row is None or row.start is None or row.end is None
                 else "refinement_not_supported")
    return replace(base, stage="coarse_only", flags=flags), reason


def _review_candidates(base, selected, checks, contexts, bounds, duration, roman):
    candidates = []
    source_labels = {"grouped": "原窗口", "isolated": "单句窗口", "wider_context": "宽窗口",
                     "overlap_opening": "跨句开头"}

    def append(start, end, label, reasons, source):
        if not 0 <= start < end <= duration + .02 or end - start < min(.20, _minimum_duration(base, roman)):
            return False
        if (abs(start - selected.start) < EDGE_SLOP and abs(end - selected.end) < EDGE_SLOP
                or any(abs(start - item["start"]) <= EDGE_SLOP and abs(end - item["end"]) <= EDGE_SLOP
                       for item in candidates)):
            return False
        candidates.append({"start": start, "end": end, "label": label, "reasons": reasons, "source": source})
        return True

    for side, detail in checks.items():
        count = 0
        for candidate in detail["alternatives"]:
            proposed, reasons = candidate["position"], candidate["reasons"]
            if not reasons or abs(proposed - getattr(selected, side)) < EDGE_SLOP:
                continue
            if ("implausible_combined_duration" in reasons or "candidate_at_crop_limit" in reasons
                    or "interlude_protection" in reasons):
                continue
            phone = candidate["phone"]
            if candidate["source"] != "overlap_opening" and not (
                    candidate["agreement"] >= .30 or phone["score"] >= .29 and phone["margin"] >= .17):
                continue
            start, end = (proposed, selected.end) if side == "start" else (selected.start, proposed)
            label = "重叠句首" if "neighbor_acoustic_overlap" in reasons and side == "start" else (
                "重叠句尾" if "neighbor_acoustic_overlap" in reasons else ("句首复查" if side == "start" else "句尾复查"))
            source = candidate["source"]
            label = f"{label}（{source_labels.get(source, '局部窗口')}）"
            count += append(start, end, label, reasons, source)
            if count == 2:
                break
    for attempt in contexts:
        opening, closing = attempt.get("start"), attempt.get("end")
        if not opening or not closing or opening.get("missing") or closing.get("missing"):
            continue
        start, end = opening["start"], closing["end"]
        source = attempt.get("mode", "context")
        reasons = ["partial_phonemes"] if attempt.get("coverage", 0.) < .8 else []
        for side, phone in (("start", opening), ("end", closing)):
            observation = next((option for option in checks[side]["alternatives"] if option["source"] == source), None)
            if observation:
                reasons.extend(observation["reasons"])
            elif not _phone_supported(phone):
                reasons.append("weak_edge_phoneme_support")
        if start < bounds[0] - .001 or end > bounds[1] + .001:
            reasons.append("neighbor_acoustic_overlap")
        if min(start - attempt["start_time"], attempt["end_time"] - end) <= EDGE_SLOP:
            reasons.append("candidate_at_crop_limit")
        if reasons or any(part["status"] != "applied" for part in checks.values()):
            append(start, end, f"{source_labels.get(source, '局部窗口')}候选", list(dict.fromkeys(reasons)), source)
    return candidates


def merge_acoustic_edges(coarse, refined, owned_phones, roman_lines, duration, evidence, context_attempts,
                         *, preferred=None, overlap_candidates=()):
    """Resolve each boundary from cached or freshly inferred observations without running a model."""
    by_id = {item.line_id: item for item in refined}
    if len(by_id) != len(refined):
        raise ValueError("精对齐返回了重复行号")
    overlap_by_id = {item["line_id"]: item for item in overlap_candidates}
    result, reports = [], []
    for base in coarse:
        index = base.line_id
        if base.start is None or base.end is None or not 0 <= base.start < base.end <= duration + .02:
            result.append(replace(base, stage="coarse_only", flags=[*base.flags, "invalid_span"]))
            continue
        row = by_id.get(index)
        phones = owned_phones.get(index, ())
        contexts = context_attempts.get(index, ())
        bounds = line_bounds(coarse, index, duration)
        if result and result[-1].end is not None:
            bounds = result[-1].end, bounds[1]
        checks = {side: _rank_boundary(side, base, phones, row, contexts, evidence, roman_lines[index],
                                       bounds, overlap_by_id.get(index)) for side in ("start", "end")}
        selected, blocked = _choose_boundaries(base, row, checks, preferred[index] if preferred else None,
                                               duration, roman_lines[index])
        changed = any(part["applied"] for part in checks.values())
        result.append(selected)
        if contexts or changed or needs_endpoint_check(row, phones, base):
            reports.append({"line_id": index, **checks, "applied": changed,
                            "combined_candidate": {"start": selected.start, "end": selected.end, "applied": True}
                            if changed else None, "combined_reasons": blocked, "context_attempts": contexts,
                            "review_candidates": _review_candidates(base, selected, checks, contexts, bounds, duration,
                                                                    roman_lines[index])})
    for previous, current in zip(result, result[1:]):
        if previous.end is not None and current.start is not None and current.start < previous.end - .02:
            previous.flags.append("overlapping_lines")
            current.flags.append("overlapping_lines")
    return result, reports
