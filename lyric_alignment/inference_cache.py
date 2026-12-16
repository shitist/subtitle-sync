"""Content-keyed MMS emissions and TIFA window results."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from zipfile import BadZipFile

import numpy as np

from .core import LineSpan, line_bounds


MMS_FRAMES_PROFILE = "mms-16k-mono-norm-fp32-24s-plus2s-frame-left-v1"
# The pinned checkpoint emits 32 columns, including two IDs absent from vocab.json.
MMS_LOGIT_COLUMNS = 32
TIFA_WINDOW_PROFILE = "tifa-mono-fp32-materialized-bounded-1frame-skip05-edge-evidence-v1"


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _cache_path(folder, identity, suffix):
    key = _json(identity)
    return folder / (hashlib.sha256(key.encode("utf-8")).hexdigest() + suffix), key


def _write_atomic(path, writer):
    temporary = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as handle:
            temporary = Path(handle.name)
            writer(handle)
        os.replace(temporary, path)
    except (OSError, ValueError) as error:
        print(f"    无法保存推理缓存 {path.name}：{error}", flush=True)
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass


def _valid_frames(values, times, step, vocabulary, samples):
    return (isinstance(vocabulary, dict) and all(isinstance(key, str) and type(index) is int
                                                 for key, index in vocabulary.items())
            and {"[PAD]", "[UNK]", "|", *"abcdefghijklmnopqrstuvwxyz'"} <= vocabulary.keys()
            and len(vocabulary) == len(set(vocabulary.values()))
            and all(0 <= index < MMS_LOGIT_COLUMNS for index in vocabulary.values())
            and values.ndim == 2 and values.dtype == np.float32
            and times.ndim == 1 and times.dtype.kind == "f"
            and values.shape == (len(times), MMS_LOGIT_COLUMNS) and len(times) > 0
            and np.isfinite(values).all() and np.isfinite(times).all()
            and 0 < step <= .1 and 0 <= times[0] < step
            and samples / 16000 - .1 <= times[-1] + step <= samples / 16000 + .001
            and np.allclose(np.diff(times), step, rtol=0, atol=1e-6))


def cached_mms_frames(folder, identity, compute, *, refresh=False):
    """Return frames with their vocabulary. A hit needs no model files."""
    path, key = _cache_path(folder, {**identity, "profile": MMS_FRAMES_PROFILE}, ".npz")
    if not refresh:
        try:
            with np.load(path, allow_pickle=False) as saved:
                if str(saved["key"]) == key:
                    values, times, step = saved["values"], saved["times"], float(saved["step"].item())
                    vocabulary = json.loads(str(saved["vocabulary"]))
                    if _valid_frames(values, times, step, vocabulary, identity["samples"]):
                        return values, times, step, vocabulary, "hit"
        except (BadZipFile, EOFError, OSError, TypeError, ValueError, KeyError):
            pass
    values, times, step, vocabulary = compute()
    if _valid_frames(values, times, step, vocabulary, identity["samples"]):
        _write_atomic(path, lambda handle: np.savez(handle, key=key, values=values, times=times, step=step,
                                                   vocabulary=_json(vocabulary)))
    else:
        print(f"    MMS 帧缓存校验失败：帧矩阵 {values.shape}，词表 {len(vocabulary)} 项，帧间隔 {step}", flush=True)
        return values, times, step, vocabulary, "invalid"
    return values, times, step, vocabulary, "refreshed" if refresh else "miss"


def _word_identity(word):
    return [word.text, str(word.language),
            [[[[group.script, list(group.phonemes)] for group in path] for path in reading.paths]
             for reading in word.readings]]


def window_identity(audio, runtime, model, window, words_by_line, coarse, duration, *, ownership=None,
                    check_overlap=False):
    """Include each context pronunciation and each decode constraint."""
    return {
        "profile": TIFA_WINDOW_PROFILE, "audio": audio, "runtime": runtime, "model": model,
        "start": window.start, "end": window.end, "keep": window.keep_ids,
        "context": [(line_id, [_word_identity(word) for word in words_by_line[line_id]],
                     ownership.get(line_id, line_bounds(coarse, line_id, duration)) if ownership else
                     line_bounds(coarse, line_id, duration)) for line_id in window.context_ids],
        "overlap": [(line_id, coarse[line_id - 1].end if line_id else None,
                     "g2p_missing_start" in coarse[line_id].flags) for line_id in window.keep_ids]
                   if check_overlap else None,
    }


def _finite_or_none(value):
    return value is None or isinstance(value, (int, float)) and math.isfinite(value)


def _read_window(path, key, identity):
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["key"] != key:
            return None
        rows = [LineSpan(**item) for item in saved["rows"]]
        if tuple(row.line_id for row in rows) != identity["keep"]:
            return None
        low, high = identity["start"] - .001, identity["end"] + .04
        for row in rows:
            if not (0 <= row.coverage <= 1 and _finite_or_none(row.acoustic_score)
                    and isinstance(row.flags, list) and all(isinstance(flag, str) for flag in row.flags)
                    and (row.stage == "unresolved" and row.start is None and row.end is None
                         or row.stage == "refined" and low <= row.start < row.end <= high)):
                return None
        phones = saved["phones"]
        context = {item[0] for item in identity["context"]}
        if not isinstance(phones, list) or any(
            phone["line_id"] not in context or not isinstance(phone["word"], str) or not isinstance(phone["phone"], str)
            or not low <= phone["start"] <= phone["end"] <= high
            or not _finite_or_none(phone["score"]) or not _finite_or_none(phone["margin"])
            for phone in phones
        ):
            return None
        agreement, overlap = saved["agreement"], saved["overlap"]
        if (not isinstance(agreement, (int, float)) or not math.isfinite(agreement) or not isinstance(overlap, list)
                or any(check["line_id"] not in identity["keep"] or not isinstance(check["reason"], str)
                       or not _finite_or_none(check["candidate_start"]) for check in overlap)):
            return None
        return rows, phones, agreement, overlap
    except (OSError, ValueError, TypeError, KeyError):
        return None


def cached_window(folder, identity, compute, *, refresh=False):
    path, key = _cache_path(folder, identity, ".json")
    if not refresh and (hit := _read_window(path, key, identity)) is not None:
        return hit, True
    rows, phones, agreement, overlap = result = compute()
    _write_atomic(path, lambda handle: handle.write(_json({"key": key, "rows": [row.record() for row in rows],
                                                           "phones": phones, "agreement": agreement,
                                                           "overlap": overlap}).encode("utf-8")))
    return result, False
