"""Timeline, decoding and line ownership. No ASR or reference subtitles here."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
import math
import re
import unicodedata
import numpy as np


@dataclass
class LineSpan:
    line_id: int
    start: float | None
    end: float | None
    stage: str
    coverage: float = 0.0
    acoustic_score: float | None = None
    flags: list[str] = field(default_factory=list)

    def record(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Window:
    start: float
    end: float
    context_ids: tuple[int, ...]
    keep_ids: tuple[int, ...]


def normalize_roman(text: str) -> str:
    # Same alphabet/normalization as the MMS checkpoint's training notebook.
    text = unicodedata.normalize("NFKD", text.casefold().replace("’", "'")).encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", re.sub("[^a-z']", " ", text)).strip()


def make_targets(roman_lines: list[str], vocab: dict[str, int], *, allow_empty: bool = False) -> tuple[np.ndarray, np.ndarray]:
    tokens, owners = [], []
    for line_id, text in enumerate(roman_lines):
        normalized = normalize_roman(text)
        if not normalized:
            if allow_empty:
                continue
            raise ValueError(f"第 {line_id + 1} 行无法转换为模型支持的读音")
        if tokens:
            tokens.append(vocab["|"])
            owners.append(-1)  # A between-line separator belongs to neither subtitle.
        for char in normalized:
            tokens.append(vocab["|" if char == " " else char])
            owners.append(line_id)
    return np.asarray(tokens, dtype=np.int32), np.asarray(owners, dtype=np.int32)


def word_gap_mask(target: np.ndarray, separator_id: int) -> np.ndarray:
    """Silence may separate words, but cannot split a word across an interlude.

    Repeated letters remain separate required label states. Label self-loops
    still support sustained singing; no duration is assigned from text length.
    """
    allowed = np.ones(len(target) + 1, dtype=np.bool_)
    allowed[1:-1] = (target[:-1] == separator_id) | (target[1:] == separator_id)
    return allowed


def make_grouped_targets(roman_lines: list[str], units_by_line: list[list[str]],
                         vocab: dict[str, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep pronunciation groups contiguous, while permitting sung syllable gaps.

    Japanese groups come from G2P mora boundaries, not guessed durations or
    character counts. English uses the supplied G2P written-word groups.
    """
    if len(roman_lines) != len(units_by_line):
        raise ValueError("读音分组行数不一致")
    target, owners = make_targets(roman_lines, vocab)
    allowed = word_gap_mask(target, vocab["|"])
    cursor = 0
    for roman, units in zip(roman_lines, units_by_line):
        normalized = [normalize_roman(unit).replace(" ", "") for unit in units]
        if "".join(normalized) != normalize_roman(roman).replace(" ", ""):
            raise ValueError("读音分组与声学目标不一致")
        for unit in normalized:
            if not unit:
                continue
            while cursor < len(target) and target[cursor] == vocab["|"]:
                cursor += 1
            for char in unit:
                while cursor < len(target) and target[cursor] == vocab["|"]:
                    cursor += 1
                if cursor >= len(target) or target[cursor] != vocab[char]:
                    raise ValueError("读音分组与词表不一致")
                cursor += 1
            allowed[cursor] = True
    return target, owners, allowed


def acoustic_gap_costs(path: np.ndarray, target: np.ndarray, group_gaps: np.ndarray,
                       separator_id: int) -> np.ndarray:
    """A soft word-internal wait prior scaled by observed pronunciation units.

    One unit of cost per median unit duration. Its scale comes from allocated
    AUDIO frames, not lyric length, tempo settings, or reference subtitles.
    Long real pauses remain possible; word/line boundaries have zero cost.
    """
    counts = np.bincount(path[path >= 0], minlength=len(target))
    durations, current = [], 0
    for i, token in enumerate(target):
        if token != separator_id:
            current += counts[i]
        if group_gaps[i + 1]:
            if current:
                durations.append(current)
            current = 0
    if not durations:
        raise ValueError("声学路径没有有效读音分组")
    median_frames = float(np.median(durations))
    return (~word_gap_mask(target, separator_id)).astype(np.float32) / median_frames


def decode_frames(log_probs: np.ndarray, target: np.ndarray, gap_id: int,
                  gap_allowed: np.ndarray | None = None,
                  gap_costs: np.ndarray | None = None, *, start_by: int | None = None,
                  background=None) -> np.ndarray:
    """Frame-supervised monotonic FA, not CTC collapse.

    Label states may follow identical labels directly. Optional gap states keep
    intro/interlude/silence independent of caption duration. Every target label
    is visited; no implicit text deletion or duration-based interpolation.
    """
    values = np.ascontiguousarray(log_probs, dtype=np.float32)
    target = np.ascontiguousarray(target, dtype=np.int32)
    allowed = (np.ones(len(target) + 1, dtype=np.bool_) if gap_allowed is None
               else np.ascontiguousarray(gap_allowed, dtype=np.bool_))
    costs = (np.zeros(len(target) + 1, dtype=np.float32) if gap_costs is None
             else np.ascontiguousarray(gap_costs, dtype=np.float32))
    if values.ndim != 2 or not len(target) or values.shape[0] < len(target):
        raise ValueError("音频帧数不足以容纳歌词")
    if not np.isfinite(values).all() or min(target.min(), gap_id) < 0 or max(target.max(), gap_id) >= values.shape[1]:
        raise ValueError("无效的声学概率或词表")
    if allowed.shape != (len(target) + 1,) or not allowed[0] or not allowed[-1]:
        raise ValueError("无效的词间空档约束")
    if costs.shape != allowed.shape or not np.isfinite(costs).all() or np.any(costs < 0):
        raise ValueError("无效的词内空档代价")
    deadline = len(values) - 1 if start_by is None else int(start_by)
    if background is None:
        return _compiled_frame_viterbi()(values, target, gap_id, allowed, costs, deadline)
    gaps, emissions, opening = background
    gaps = np.asarray(gaps, dtype=np.int32)
    emissions = np.asarray(emissions, dtype=np.float32)
    if (gaps.ndim != 1 or np.any(gaps < 0) or np.any(gaps > len(target))
            or len(np.unique(gaps)) != len(gaps) or not allowed[gaps].all()
            or emissions.shape != (len(values),) or not np.isfinite(emissions).all()
            or not math.isfinite(opening) or opening < 0):
        raise ValueError("无效的额外人声路径")
    return _compiled_frame_viterbi()(values, target, gap_id, allowed, costs, deadline,
                                     (gaps * 2, emissions, float(opening)))


@lru_cache(maxsize=1)
def _compiled_frame_viterbi():
    from numba import njit
    return njit(cache=True)(_frame_viterbi)


def _frame_viterbi(values, target, gap_id, gap_allowed, gap_costs, start_deadline, background=None):
    frames, _ = values.shape
    count = len(target)
    states = count * 2 + 1  # gap_0, label_0, gap_1, label_1, ... gap_N
    previous = np.full(states, -np.inf, dtype=np.float32)
    previous[0] = 0.0
    trace = np.zeros((frames, states), dtype=np.uint8)
    if background is not None:
        boundaries, emissions, opening = background
        active = np.full(len(boundaries), -np.inf, dtype=np.float32)
    for t in range(frames):
        current = np.full(states, -np.inf, dtype=np.float32)
        for s in range(states):
            if s % 2 == 0 and not gap_allowed[s // 2]:
                continue
            best = previous[s]
            step = 0
            if s > 0 and (s != 1 or t <= start_deadline) and previous[s - 1] > best:
                best, step = previous[s - 1], 1
            # Gap states cannot skip required label states; label states may skip optional gaps.
            if s % 2 and s > 1 and previous[s - 2] > best:
                best, step = previous[s - 2], 2
            label = target[s // 2] if s % 2 else gap_id
            current[s] = best + values[t, label] - (gap_costs[s // 2] if s % 2 == 0 else 0.0)
            trace[t, s] = step
        if background is not None:
            # Parallel to an optional gap, never to a required label. Enter
            # from the same predecessor as silence or continue an open run.
            # Bits 2 and 3 record the winner and the run's own backpointer.
            for k, s in enumerate(boundaries):
                enter = previous[s - trace[t, s]] - opening
                if active[k] > enter:
                    trace[t, s] |= 8
                    enter = active[k]
                active[k] = enter + emissions[t] - gap_costs[s // 2]
                if active[k] > current[s]:
                    current[s] = active[k]
                    trace[t, s] |= 4
        previous = current
    state = states - 1 if previous[-1] > previous[-2] else states - 2
    if not np.isfinite(previous[state]):
        raise ValueError("整曲歌词声学路径不存在")
    path = np.full(frames, -1, dtype=np.int32)
    continuing = False
    for t in range(frames - 1, -1, -1):
        if state % 2:
            path[t] = state // 2
        code = trace[t, state]
        continuing = (continuing or (code & 4) != 0) and (code & 8) != 0
        if not continuing:
            state -= code & 3
    return path


def coarse_lines(path, owners, probabilities, target, frame_times, frame_step, count) -> list[LineSpan]:
    result = []
    for line_id in range(count):
        indices = np.flatnonzero(owners == line_id)
        present = np.flatnonzero(np.isin(path, indices))
        if not len(present):
            result.append(LineSpan(line_id, None, None, "unresolved", flags=["no_acoustic_path"]))
            continue
        selected = path[present]
        score = float(np.exp(probabilities[present, target[selected]]).mean())
        result.append(LineSpan(
            line_id, float(frame_times[present[0]]), float(frame_times[present[-1]] + frame_step),
            "coarse", coverage=len(np.unique(selected)) / len(indices), acoustic_score=score,
        ))
    return result


def stretched_lines(lines: list[LineSpan]) -> set[int]:
    durations = {row.line_id: row.end - row.start for row in lines
                 if row.start is not None and row.end is not None and row.end > row.start}
    if not durations:
        return set()
    # The lower median keeps a single long outlier from setting the scale in short clips.
    ordered = sorted(durations.values())
    threshold = max(8.0, 3.0 * ordered[(len(ordered) - 1) // 2]) if len(ordered) > 1 else 8.0
    return {line_id for line_id, duration in durations.items() if duration >= threshold}


def _score_opening_word(values, times, step, word, mora_ends, blank_id, onset, lower, upper, *, levels=None):
    """Score the same word at a specific onset without rewarding background frames."""
    left = int(np.searchsorted(times, max(lower, onset - .22)))
    right = int(np.searchsorted(times, min(upper, onset + 2.6)))
    deadline = int(np.searchsorted(times, onset + .22, side="right")) - left - 1
    if right - left < len(word) or deadline < 0:
        return {"score": 0.0, "complete": False, "reason": "word_window_too_short"}
    frames = values[left:right]
    relative = frames - frames.max(axis=1, keepdims=True)
    # Gap frames receive a flat zero. In particular, weak letters no longer win
    # just because MMS also assigned a low blank probability to the accompaniment.
    local = relative + math.log(2.0)
    local[:, blank_id] = 0.0
    allowed = np.zeros(len(word) + 1, dtype=bool)
    allowed[0] = allowed[mora_ends] = True
    costs = np.full(len(word) + 1, step * 10, dtype=np.float32)
    costs[[0, -1]] = 0
    path = decode_frames(local, word, blank_id, allowed, costs, start_by=deadline)
    at = np.flatnonzero(path >= 0)
    positions = path[at]
    letter_margin = relative[at, word[positions]]
    peak_margin = np.full(len(word), -np.inf)
    peak_probability = np.full(len(word), -np.inf)
    np.maximum.at(peak_margin, positions, letter_margin)
    np.maximum.at(peak_probability, positions, frames[at, word[positions]])
    supported = at[letter_margin >= math.log(0.5)]
    support_edges = np.r_[at[0] - 1, supported, at[-1] + 1]
    max_weak_gap = float((np.diff(support_edges) - 1).max() * step)
    score = float(np.exp(np.mean(peak_probability)))
    mora_scores = [float(np.exp(np.mean(peak_probability[a:b])))
                   for a, b in zip(np.r_[0, mora_ends[:-1]], mora_ends)]
    # A sound can be well supported even when another label has a higher score
    # on the same frame. Require acoustic evidence for each mora independently.
    complete = (score >= .12 and bool(len(supported)) and max_weak_gap <= .45
                and float(peak_margin.min()) >= math.log(.25)
                and min(mora_scores) >= .08)
    result = {"score": score, "complete": complete,
              "word_start": float(times[left + at[0]]), "word_end": float(times[left + at[-1]] + step),
              "weak_gap": max_weak_gap, "letter_support": np.exp(peak_margin).tolist(), "mora_scores": mora_scores}
    if levels is not None:
        unit_levels = []
        for a, b in zip(np.r_[0, mora_ends[:-1]], mora_ends):
            evidence = at[(positions >= a) & (positions < b) & (letter_margin >= math.log(.25))]
            if len(evidence):
                unit_levels.append(float(np.median(levels[left + evidence])))
        result["level_dbfs"] = float(np.median(unit_levels)) if unit_levels else None
    return result


def merge_verified_onsets(lines, coarse, tifa_starts, first_word_units, roman_lines, vocab,
                          values, times, step):
    """Only override the start of stretched cues with independently supported first words."""
    checks, repairs = [], []
    for index in sorted(stretched_lines(coarse)):
        base, selected = coarse[index], lines[index]
        proposed = tifa_starts.get(index)
        check = {"line_id": index, "coarse_start": base.start, "coarse_end": base.end, "tifa_start": proposed}
        checks.append(check)
        if proposed is None:
            check["reason"] = "no_tifa_onset"
            continue
        lower = next((r.end for r in reversed(lines[:index]) if r.end is not None), 0.0)
        if (selected.start is None or selected.end is None or proposed < lower
                or proposed >= selected.end or proposed <= selected.start + .25):
            check["reason"] = "no_later_onset_inside_current_subtitle"
            continue
        units = [unit for unit in first_word_units[index] if unit]
        opening = roman_lines[index].split()[0] if roman_lines[index] else ""
        breaks = np.cumsum([len(unit) for unit in units])
        if len(opening) < 2 or len(opening) not in breaks:
            check["reason"] = "missing_first_word_reading"
            continue
        breaks = breaks[breaks <= len(opening)]
        if "".join(units[:len(breaks)]) != opening:
            check["reason"] = "first_word_reading_mismatch"
            continue
        word = np.asarray([vocab[char] for char in opening], dtype=np.int32)
        blank_id = vocab["[PAD]"]
        old = _score_opening_word(values, times, step, word, breaks, blank_id, base.start, lower, selected.end)
        new = _score_opening_word(values, times, step, word, breaks, blank_id, proposed, lower, selected.end)
        check.update(first_word=opening, mms_word=old, tifa_word=new)
        if not new["complete"]:
            check["reason"] = "tifa_first_word_incomplete"
            continue
        if new["score"] < old["score"] * 1.35:
            check["reason"] = "tifa_first_word_not_stronger"
            continue
        lines[index] = replace(selected, start=proposed, flags=[*selected.flags, "tifa_onset_verified"])
        check["reason"] = "repaired"
        repairs.append({"line_id": index, "old_start": selected.start, "start": proposed, "end": selected.end})
    return checks, repairs


GROUP_WINDOW_SECONDS = 24.0
SINGLE_LINE_WINDOW_SECONDS = 40.0


def plan_windows(lines: list[LineSpan], duration: float, max_seconds: float = GROUP_WINDOW_SECONDS,
                 padding: float = 2.0, *, single_line_max_seconds: float = SINGLE_LINE_WINDOW_SECONDS) -> list[Window]:
    """Keep each line once; add whole neighboring lines only when they fit.

    A line beyond the group budget gets its own larger, bounded window.
    """
    if not 0 < max_seconds <= 55 or not 0 < single_line_max_seconds <= 55 or padding < 0:
        raise ValueError("精对齐窗口必须不超过 55 秒")
    valid = [line for line in lines if line.start is not None and line.end is not None]
    windows = []
    position = 0
    while position < len(valid):
        first = position
        last = first
        left = max(0.0, valid[first].start - padding)
        right = min(duration, valid[first].end + padding)
        if right - left > max_seconds:
            if right - left <= single_line_max_seconds:
                line_ids = (valid[first].line_id,)
                windows.append(Window(left, right, line_ids, line_ids))
            position += 1
            continue
        while last + 1 < len(valid):
            proposed = min(duration, valid[last + 1].end + padding)
            if proposed - left > max_seconds - 8.0:
                break
            last += 1
            right = proposed
        keep = tuple(item.line_id for item in valid[first:last + 1])
        context_first, context_last = first, last
        if first and right - max(0.0, valid[first - 1].start - padding) <= max_seconds:
            context_first -= 1
            left = max(0.0, valid[context_first].start - padding)
        if last + 1 < len(valid) and min(duration, valid[last + 1].end + padding) - left <= max_seconds:
            context_last += 1
            right = min(duration, valid[context_last].end + padding)
        windows.append(Window(left, right, tuple(item.line_id for item in valid[context_first:context_last + 1]), keep))
        position = last + 1
    return windows


def aggregate_phones(line_id: int, spans: list[tuple[float, float]], scores: list[float], offset: float, duration: float) -> LineSpan:
    valid = [(a, b) for a, b in spans if math.isfinite(a) and math.isfinite(b) and 0 <= a < b <= duration + 0.02]
    coverage = len(valid) / len(spans) if spans else 0.0
    flags = []
    if len(valid) != len(spans):
        flags.append("skipped_phonemes")
    # Missing edge phones must not silently shrink a subtitle's boundaries.
    if not valid or len(valid) != len(spans) and (spans[0] not in valid or spans[-1] not in valid):
        return LineSpan(line_id, None, None, "unresolved", coverage, flags=flags + ["missing_edge_phoneme"])
    return LineSpan(line_id, offset + valid[0][0], offset + valid[-1][1], "refined", coverage,
                    float(np.mean(scores)) if scores else None, flags)


def line_bounds(lines: list[LineSpan], line_id: int, duration: float) -> tuple[float, float]:
    """A refiner cannot consume frames acoustically owned by another line.

    Gaps remain available for phoneme boundary refinement. These constraints
    come exclusively from the whole-song audio path, never from a reference SRT.
    """
    previous = next((item for item in reversed(lines[:line_id]) if item.end is not None), None)
    following = next((item for item in lines[line_id + 1:] if item.start is not None), None)
    return previous.end if previous else 0.0, following.start if following else duration


def merge_refinement(coarse: list[LineSpan], refined: list[LineSpan], duration: float) -> list[LineSpan]:
    by_id = {item.line_id: item for item in refined}
    if len(by_id) != len(refined):
        raise ValueError("精对齐返回了重复行号")
    merged = []
    for base in coarse:
        item = by_id.get(base.line_id)
        outside_support = (
            item is not None and item.start is not None and item.end is not None
            and base.start is not None and base.end is not None
            and (item.start < base.start - 0.02 or item.end > base.end + 0.02)
        )
        if item is None or item.start is None or item.end is None or outside_support:
            # One MMS frame is 20ms. Refinement cannot create vocal support
            # outside the independently decoded coarse interval. This prevents
            # a phoneme tail from consuming an otherwise silent interlude.
            reason = "refinement_outside_acoustic_support" if outside_support else "refinement_unresolved"
            merged.append(LineSpan(base.line_id, base.start, base.end, "coarse_only", base.coverage,
                                   base.acoustic_score, [reason] + (item.flags if item else [])))
        else:
            merged.append(item)
    for index, item in enumerate(merged):
        if item.start is None or item.end is None or not 0 <= item.start < item.end <= duration + 0.05:
            item.flags.append("invalid_span")
        if index and item.start is not None and merged[index - 1].end is not None and item.start < merged[index - 1].end - 0.02:
            item.flags.append("overlapping_lines")
            merged[index - 1].flags.append("overlapping_lines")
    return merged

