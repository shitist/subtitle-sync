"""FP32 MMS frame alignment followed by context-limited TIFA phoneme alignment."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import gc
import json
import math
from pathlib import Path
import re
import sys
from threading import get_ident
from time import perf_counter
import unicodedata

import numpy as np

from . import PROFILE, COARSE_PROFILE, EXPERIMENT_PROFILE
from .core import (
    LineSpan, aggregate_phones, coarse_lines, decode_frames, make_targets,
    line_bounds, merge_refinement, merge_verified_onsets, normalize_roman, plan_windows, stretched_lines,
)
from .endpoint_search import (
    VocalEvidence, edge_observation, edge_word_evidence, endpoint_windows, merge_acoustic_edges, needs_endpoint_check,
)
from .inference_cache import cached_mms_frames, cached_window, window_identity
from .resources import (MMS_REPO, MMS_REVISION, TIFA_COMMIT, TIFA_MODEL_SHA256, TIFA_SOURCE_SHA256,
                        UNIDIC_VERSION, prepare_mms, prepare_tifa, prepare_unidic, sha256)
from .onset_levels import frame_levels, merge_level_onsets
from .overlap_onsets import check_opening_word, clipped_opening


def check_runtime() -> None:
    import importlib
    modules = ("torch", "transformers", "g2pflow", "fugashi", "unidic", "numba", "num2words", "librosa", "soundfile", "omegaconf", "pydantic", "einops", "onnxruntime")
    missing = []
    for name in modules:
        try:
            importlib.import_module(name)
        except ImportError:
            missing.append(name)
    if missing:
        raise RuntimeError("歌词对齐环境缺少: " + ", ".join(missing) + "；请在 .venv-align 中安装 requirements-align.txt")


def _load_tifa_config(source: Path, model_dir: Path):
    # Import the pinned upstream numerical backend; avoid Lightning/Trainer and
    # its global device selection. This subprocess owns these generic module names.
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    from lib.config.io import load_raw_config
    from lib.config.schema import InferenceConfig, ConfigurationScope
    raw = load_raw_config(model_dir / "config.yaml")
    config = InferenceConfig.model_validate(raw["inference"], scope=ConfigurationScope.FA)
    return raw, config


def _load_tifa(source: Path, model_dir: Path):
    import torch
    raw, config = _load_tifa_config(source, model_dir)
    from lib.config.schema import ModelConfig, ConfigurationScope
    from lib.vocabulary import Vocabulary
    from inference.backend import ForcedAlignmentInferenceModel
    model_config = ModelConfig.model_validate(raw["model"], scope=ConfigurationScope.FA)
    backend = ForcedAlignmentInferenceModel(model_config, config)
    checkpoint = torch.load(model_dir / "model.pt", map_location="cpu", weights_only=True)
    backend.load_state_dict(checkpoint["state_dict"], strict=True)
    backend.float().eval()
    vocabulary = Vocabulary.from_file(model_dir / "vocabulary.json")
    return backend, vocabulary, config


def _pipeline(config, model_dir):
    from g2pflow import G2PPipelineConfig, build_converter_from_config, build_preprocessor_from_config
    from .kanjidic2 import KanjiFallbackPipeline
    # Only build the languages needed for Japanese lyrics mixed with English.
    raw = config.g2p.model_dump()
    raw["converters"] = [item for item in raw["converters"] if
        item["id"] in {"japanese-mecab", "lstm"}
        or item["id"] == "dictionary" and "ja" in (item.get("language") or "")]
    for item in raw["converters"]:
        if item["id"] == "japanese-mecab":
            item["id"] = "subtitlesync-japanese-mecab"
            item.setdefault("kwargs", {})["unidic_dir"] = str(prepare_unidic())
    options = G2PPipelineConfig.model_validate(raw)
    return KanjiFallbackPipeline(
        preprocessors=[build_preprocessor_from_config(item, root_path=model_dir) for item in options.preprocessors],
        converters=[build_converter_from_config(item, root_path=model_dir) for item in options.converters],
    )


def _prepare_pronunciation_resources():
    source, model_dir = prepare_tifa()
    _, config = _load_tifa_config(source, model_dir)
    return source, model_dir, _pipeline(config, model_dir)


class _BatchModels:
    def __init__(self, reuse_tifa):
        self.reuse_tifa = reuse_tifa
        self.owner = get_ident()
        self.open = True
        self.resources = None
        self.refiner = None

    def prepare_pronunciations(self):
        from .kanjidic2 import KanjiFallbackConverter, KanjiFallbackPipeline

        if self.resources is None:
            self.resources = _prepare_pronunciation_resources()
        pipeline = self.resources[2]
        if isinstance(pipeline, KanjiFallbackPipeline):
            for converter in pipeline._converters:
                if isinstance(converter, KanjiFallbackConverter):
                    converter.fallback_words.clear()
        return self.resources

    def load_refiner(self, source, model_dir):
        if not self.reuse_tifa:
            return _load_tifa(source, model_dir)
        if self.refiner is None:
            self.refiner = _load_tifa(source, model_dir)
        return self.refiner

    def release_refiner(self):
        if self.refiner is not None:
            self.refiner = None
            gc.collect()


_batch_models = ContextVar("lyric_alignment_batch_models", default=None)


@contextmanager
def batch_session(*, reuse_tifa=True):
    """Reuse pronunciation resources in a synchronous batch. Evict TIFA for cold MMS."""
    current = _batch_models.get()
    if current is not None and current.open and current.owner == get_ident():
        yield
        return
    models = _BatchModels(reuse_tifa)
    token = _batch_models.set(models)
    try:
        yield
    finally:
        _batch_models.reset(token)
        models.open = False
        models.resources = None
        models.release_refiner()


def roman_units(word) -> list[str]:
    from .numbers import NumberWord
    if isinstance(word, NumberWord):
        return normalize_roman(word.romans[word.chosen]).split()
    # English labels are the original alphabetic words used by this karaoke
    # checkpoint. Japanese pronunciation groups come from the MeCab reading.
    if re.fullmatch(r"[A-Za-z0-9'’\- ]+", word.text):
        return normalize_roman(word.text).split()
    groups = word.readings[getattr(word, "chosen", 0)].paths[0]
    scripts = [group.script.casefold() for group in groups]
    result = []
    closure = ""
    for index, script in enumerate(scripts):
        if script in {"cl", "q"}:
            following = scripts[index + 1] if index + 1 < len(scripts) else ""
            closure += following[:1] if following[:1] not in "aeiou" else ""
        else:
            result.append(normalize_roman(closure + ("n" if script in {"um", "nn"} else script)))
            closure = ""
    if closure:
        result.append(normalize_roman(closure))
    return result


def _roman_word(word) -> str:
    from .numbers import NumberWord
    if isinstance(word, NumberWord):
        return normalize_roman(word.romans[word.chosen])
    if re.fullmatch(r"[A-Za-z0-9'’\- ]+", word.text):
        return normalize_roman(word.text)
    groups = word.readings[getattr(word, "chosen", 0)].paths[0]
    scripts = [group.script.casefold() for group in groups]
    result = []
    for index, script in enumerate(scripts):
        if script in {"cl", "q"}:
            following = scripts[index + 1] if index + 1 < len(scripts) else ""
            result.append(following[:1] if following[:1] not in "aeiou" else "")
        else:
            result.append("n" if script in {"um", "nn"} else script)
    return normalize_roman("".join(result))


def spoken_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).replace("’", "'").replace("‘", "'")
    # Explicit kana reading, e.g. 声明(こえ), replaces that word's reading only.
    # This normalization is internal; source/translation output is kept verbatim.
    text = re.sub(r"[一-龯々]+\(([ぁ-ゖァ-ヺー]+)\)", r"\1", text)
    from .numbers import number_spans
    numeric = {i for start, end in number_spans(text) for i in range(start, end)}
    result = []
    for index, char in enumerate(text):
        internal_apostrophe = char == "'" and 0 < index < len(text) - 1 and text[index - 1].isascii() and text[index - 1].isalpha() and text[index + 1].isascii() and text[index + 1].isalpha()
        result.append(" " if unicodedata.category(char).startswith(("S", "P"))
                      and not internal_apostrophe and index not in numeric else char)
    return "".join(result)


def _convert_available_words(pipeline, text: str, *, causes: list | None = None):
    """Retry only unclaimed input spans; retain every convertible word in order."""
    from g2pflow.converters.base import G2PConversionError
    from .numbers import convert_numbers
    remaining = spoken_text(text)
    skipped = []
    while remaining.strip():
        try:
            return convert_numbers(remaining, pipeline, _roman_word, spoken_text), remaining, skipped
        except G2PConversionError as error:
            if causes is not None and error.reason:
                causes.append(error.reason)
            previous = remaining
            for token in error.unconverted_tokens:
                pattern = r"\s+".join(re.escape(part) for part in token.split())
                if not pattern:
                    continue
                pattern = r"(?<![A-Za-z0-9])" + pattern + r"(?![A-Za-z0-9])"
                matches = list(re.finditer(pattern, remaining, flags=re.IGNORECASE))
                skipped.extend(match.group().strip() for match in matches)
                remaining = re.sub(pattern, lambda match: " " * len(match.group()), remaining,
                                   flags=re.IGNORECASE)
            if remaining == previous:
                # The converter may return a transformed token with no source
                # offsets. Mark this line unresolved rather than dropping other lines.
                skipped.append(remaining.strip())
                return [], "", skipped
    return [], "", skipped


def prepare_pronunciations(pipeline, source_lines: list[str], *, issues: list | None = None):
    words_by_line, roman_lines = [], []
    for line_id, text in enumerate(source_lines):
        if not text.strip():
            raise ValueError(f"第 {line_id + 1} 行缺少日文原词")
        try:
            causes = []
            words, alignment_text, skipped = _convert_available_words(pipeline, text, causes=causes)
            roman = normalize_roman(" ".join(_roman_word(word) for word in words))
        except Exception as error:
            raise ValueError(f"第 {line_id + 1} 行读音转换失败: {text}\n{error}") from error
        if skipped or not words or not roman:
            spoken = spoken_text(text)
            missing_start = (len(alignment_text) - len(alignment_text.lstrip())
                             > len(spoken) - len(spoken.lstrip())) if alignment_text.strip() else True
            missing_end = len(alignment_text.rstrip()) < len(spoken.rstrip()) if alignment_text.strip() else True
            issue = {"line_id": line_id, "source": text, "unconverted_tokens": skipped,
                     "alignment_text": alignment_text, "missing_start": missing_start, "missing_end": missing_end,
                     "status": "partial" if words and roman else "unresolved"}
            if issues is not None:
                issues.append(issue)
            detail = "、".join(skipped) or text
            if causes:
                reason = " ".join(dict.fromkeys(causes))
            elif any(re.search(r"[A-Za-z]", token) and re.search(r"\d", token) for token in skipped):
                reason = f"模型不支持 {detail} 中的数字。"
            elif skipped and all(re.fullmatch(r"[\d\s,.+-]+", token) for token in skipped):
                reason = "缺少数字读音规则。"
            else:
                reason = f"找不到 {detail} 的读音。"
            issue["reason"] = reason
            print(f"    第 {line_id + 1} 行：{reason}", flush=True)
            if not words or not roman:
                words, roman = [], ""
        words_by_line.append(words)
        roman_lines.append(roman)
    return words_by_line, roman_lines


def _mark_pronunciation_issues(lines, issues):
    by_id = {issue["line_id"]: issue for issue in issues}
    for line in lines:
        issue = by_id.get(line.line_id)
        if issue is None:
            continue
        if issue["status"] == "unresolved":
            if "g2p_unresolved" not in line.flags:
                line.flags.append("g2p_unresolved")
            line.start = line.end = None
            line.stage = "unresolved"
        else:
            for boundary in ("start", "end"):
                flag = "g2p_missing_" + boundary
                if issue["missing_" + boundary] and flag not in line.flags:
                    line.flags.append(flag)


def read_audio(path: Path, sample_rate: int) -> np.ndarray:
    import soundfile as sf
    import librosa
    waveform, original_rate = sf.read(path, dtype="float32", always_2d=True)
    waveform = waveform.mean(axis=1)
    if original_rate != sample_rate:
        waveform = librosa.resample(waveform, orig_sr=original_rate, target_sr=sample_rate)
    if not len(waveform) or not np.isfinite(waveform).all():
        raise ValueError("音频为空或包含无效采样")
    return np.ascontiguousarray(waveform, dtype=np.float32)


def _mms_probabilities(audio: np.ndarray, model_path: Path, progress):
    import torch
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
    model = Wav2Vec2ForCTC.from_pretrained(model_path, dtype=torch.float32).eval()
    extractor = Wav2Vec2FeatureExtractor(
        feature_size=1, sampling_rate=16000, padding_value=0.0,
        do_normalize=True, return_attention_mask=True,
    )
    stride = math.prod(model.config.conv_stride)
    receptive, scale = 1, 1
    for kernel, step in zip(model.config.conv_kernel, model.config.conv_stride):
        receptive += (kernel - 1) * scale
        scale *= step
    frame_step = stride / 16000
    # Core intervals partition the timeline; context frames are discarded once.
    core_samples, context = 24 * 16000, 2 * 16000
    all_values, all_times = [], []
    count = math.ceil(len(audio) / core_samples)
    for index, core_start in enumerate(range(0, len(audio), core_samples)):
        core_end = min(len(audio), core_start + core_samples)
        left, right = max(0, core_start - context), min(len(audio), core_end + context)
        # Extremely short final tails are covered by the previous window.
        if right - left < receptive:
            continue
        inputs = extractor(audio[left:right], sampling_rate=16000, return_tensors="pt")
        with torch.inference_mode():
            values = model(**inputs).logits[0].float().log_softmax(-1).cpu().numpy()
        centers = left + np.arange(len(values)) * stride + (receptive - 1) / 2
        selected = (centers >= core_start) & (centers < core_end)
        all_values.append(values[selected])
        all_times.append(np.maximum(0, centers[selected] / 16000 - frame_step / 2))
        progress("整曲定位", index + 1, count)
    del model
    gc.collect()
    values, times = np.concatenate(all_values), np.concatenate(all_times)
    if len(times) > 1 and not np.allclose(np.diff(times), frame_step, atol=1e-6):
        raise RuntimeError("音频窗口拼接存在缺帧或重复帧")
    return values, times, frame_step


def _refine_window(backend, vocabulary, audio, words_by_line, window, coarse, *, ownership_bounds=None,
                   overlap_checks=None):
    import torch
    from lib.g2p_encoding import encode_paths
    from lib.path_traversal import materialize_paths
    from modules.decoding import decode_alignment_flat
    words, word_lines = [], []
    for line_id in window.context_ids:
        words.extend(words_by_line[line_id])
        word_lines.extend([line_id] * len(words_by_line[line_id]))
    data, lexicon, _ = encode_paths(words, vocabulary, languages=["ja", "en"], default_language="ja")
    packed = {name: torch.from_numpy(value).unsqueeze(0) for name, value in data.items()}
    left, right = round(window.start * backend.sample_rate), round(window.end * backend.sample_rate)
    excerpt = torch.from_numpy(audio[left:right]).unsqueeze(0)
    actual_duration = excerpt.shape[-1] / backend.sample_rate
    with torch.inference_mode():
        spec = backend.spectrogram(excerpt, torch.tensor([actual_duration]))
        scored = backend.score(spec, paths=packed["paths"], words=packed["words"], candidates=packed["candidates"], unit="levenshtein")
        tokens, owners, groups = materialize_paths(packed["paths"], packed["words"], packed["groups"], scored.choices)
        aligned = backend.align(spec, tokens=tokens, groups=groups, unit="frame", skip_penalty=0.5)
        # Local phonetic decoding must respect the global line ownership. Without
        # this constraint a 40s phoneme path can slide into neighboring lyrics.
        constrained = aligned.similarity.clone()
        times = torch.arange(constrained.shape[1]) * backend.timestep + left / backend.sample_rate
        for token_index, owner in enumerate(owners[0].tolist()):
            if not owner:
                continue
            line_id = word_lines[owner - 1]
            bounds = line_bounds(coarse, line_id, len(audio) / backend.sample_rate)
            if isinstance(ownership_bounds, dict):
                bounds = ownership_bounds.get(line_id, bounds)
            elif ownership_bounds is not None:
                bounds = ownership_bounds
            low, high = bounds
            outside = (times < low - backend.timestep) | (times >= high + backend.timestep)
            constrained[0, outside, token_index] = -10000.0
        bounded = decode_alignment_flat(constrained, spec.mask.sum(-1), (tokens != 0).sum(-1), groups=groups, skip_penalty=0.5)
    spans = bounded[0].cpu().numpy()
    similarity = aligned.similarity[0].cpu().numpy()
    background = np.median(similarity[:int(spec.mask.sum())], axis=0)
    if overlap_checks is not None:
        _check_overlapping_openings(overlap_checks, window, coarse, words, word_lines, owners[0].tolist(),
                                    groups[0], spans, similarity, left / backend.sample_rate,
                                    backend.timestep, decode_alignment_flat)
    selected_phones = [phoneme for candidates, choice in zip(lexicon, scored.choices[0].tolist())
                       if choice > 0 for phoneme in candidates[choice - 1]["phonemes"]]
    phone_records = []
    by_line, scores = {}, {}
    for token_index, owner in enumerate(owners[0].tolist()):
        if not owner or not tokens[0, token_index]:
            continue
        line_id = word_lines[owner - 1]
        a, b = spans[token_index]
        by_line.setdefault(line_id, []).append((float(a * backend.timestep), float(b * backend.timestep)))
        score = float(similarity[a:b, token_index].mean()) if b > a else None
        if score is not None:
            scores.setdefault(line_id, []).append(score)
        phone_records.append({
            "line_id": line_id, "word": words[owner - 1].text, "phone": selected_phones[token_index],
            "start": left / backend.sample_rate + float(a * backend.timestep),
            "end": left / backend.sample_rate + float(b * backend.timestep),
            "score": score, "margin": None if score is None else score - float(background[token_index]),
        })
    return ([aggregate_phones(line_id, by_line.get(line_id, []), scores.get(line_id, []),
                              left / backend.sample_rate, actual_duration) for line_id in window.keep_ids],
            phone_records, float(aligned.agreement[0]))


def _check_overlapping_openings(checks, window, coarse, words, word_lines, owners, groups, spans,
                                similarity, offset, step, decode):
    import torch

    owner_tokens = {}
    for token, owner in enumerate(owners):
        if owner:
            owner_tokens.setdefault(owner, []).append(token)
    first_owners = {}
    for owner, line_id in enumerate(word_lines, 1):
        first_owners.setdefault(line_id, owner)
    for line_id in window.keep_ids:
        if not line_id or "g2p_missing_start" in coarse[line_id].flags:
            continue
        boundary = coarse[line_id - 1].end
        if boundary is None:
            continue
        first = first_owners.get(line_id)
        if first is None or first >= len(word_lines) or word_lines[first] != line_id:
            continue
        opening, following = owner_tokens.get(first), owner_tokens.get(first + 1)
        if not opening or not following or not clipped_opening(spans[opening]):
            continue
        anchor = spans[following[0]]
        if anchor[1] <= anchor[0]:
            continue

        def decode_word(scores):
            return decode(torch.from_numpy(np.ascontiguousarray(scores)).unsqueeze(0),
                          torch.tensor([len(scores)]), torch.tensor([len(opening)]),
                          groups=groups[opening].cpu().unsqueeze(0), skip_penalty=0.5)[0].numpy()

        check = check_opening_word(similarity[:, opening], spans[opening], round((boundary - offset) / step),
                                   int(anchor[0]), step, decode_word)
        if check is not None:
            start_frame = check["earlier_word"]["start_frame"]
            for key in ("bounded_word", "earlier_word"):
                for edge in ("start", "end"):
                    frame = check[key][f"{edge}_frame"]
                    check[key][edge] = None if frame is None else offset + frame * step
            checks.append({**check, "line_id": line_id, "word": words[first - 1].text, "boundary": boundary,
                           "candidate_start": None if start_frame is None else offset + start_frame * step})


def _reading_likelihood(values, roman_lines, vocab):
    targets, _ = make_targets(roman_lines, vocab, allow_empty=True)
    try:
        path = decode_frames(values, targets, vocab["[PAD]"])
    except ValueError:
        return -np.inf
    emitted = np.where(path >= 0, targets[np.maximum(path, 0)], vocab["[PAD]"])
    return float(values[np.arange(len(values)), emitted].mean())


def select_number_readings(values, times, vocab, words_by_line, coarse, progress):
    from .numbers import NumberWord
    return _select_acoustic_readings(values, times, vocab, words_by_line, coarse, progress,
                                    NumberWord, "数字读音")


def _select_acoustic_readings(values, times, vocab, words_by_line, coarse, progress, word_type, phase):
    from .numbers import NumberWord
    def choose(word):
        return isinstance(word, word_type) and (word_type is NumberWord or len(word.readings) > 1)

    duration = float(times[-1] + (times[1] - times[0] if len(times) > 1 else .02))
    candidates = [(line_id, words) for line_id, words in enumerate(words_by_line) if any(map(choose, words))]
    records = []
    for position, (line_id, words) in enumerate(candidates):
        previous = next((line for line in reversed(coarse[:line_id]) if line.start is not None), None)
        following = next((line for line in coarse[line_id + 1:] if line.end is not None), None)
        first, last = previous.line_id if previous else line_id, following.line_id if following else line_id
        low = previous.start if previous else 0.0
        high = following.end if following else duration
        low, high = max(0.0, low), min(duration, high)
        if high <= low:
            raise ValueError(f"第 {line_id + 1} 行：{phase}对应的音频区间为空")
        excerpt = values[np.searchsorted(times, low):np.searchsorted(times, high, side="right")]
        context = words_by_line[first:last + 1]
        indices = [index for index, word in enumerate(words) if choose(word)]
        def score():
            romans = [normalize_roman(" ".join(_roman_word(word) for word in row)) for row in context]
            return _reading_likelihood(excerpt, romans, vocab)
        # Beam search preserves joint pronunciation choices within a line. Each
        # candidate is scored on the same audio frames, including blank frames.
        beam = [(0.0, ())]
        for offset, index in enumerate(indices):
            expanded = []
            for _, prefix in beam:
                for previous_index, choice in zip(indices, prefix):
                    words[previous_index].chosen = choice
                for choice in range(len(words[index].readings)):
                    words[index].chosen = choice
                    expanded.append((score(), prefix + (choice,)))
            beam = sorted(expanded, key=lambda item: (-item[0], item[1]))[:8]
        best_score, choices = beam[0]
        if not np.isfinite(best_score):
            raise ValueError(f"第 {line_id + 1} 行：{phase}没有匹配读音")
        for index, choice in zip(indices, choices):
            words[index].chosen = choice
        for index, choice in zip(indices, choices):
            word = words[index]
            scores, romans = [], []
            for candidate in range(len(word.readings)):
                word.chosen = candidate
                romans.append(word.romans[candidate] if isinstance(word, NumberWord) else _roman_word(word))
                value = score()
                scores.append(value if np.isfinite(value) else None)
            word.chosen = choice
            labels = word.labels if isinstance(word, NumberWord) else romans
            records.append({"line_id": line_id, "word_index": index, "text": word.text,
                            "reading": labels[choice], "roman": romans[choice],
                            "window": [low, high], "method": "mms_frame_likelihood",
                            "candidates": [{"reading": label, "roman": roman, "score": value}
                                           for label, roman, value in zip(labels, romans, scores)]})
        for index, choice in zip(indices, choices):
            words[index].select(choice)
        progress(phase, position + 1, len(candidates))
    return records


def _pronunciation_preview(source_lines, roman_lines, words_by_line, issues):
    from g2pflow import G2PWord

    skipped = {issue["line_id"]: issue["unconverted_tokens"] for issue in issues}
    return [{"line_id": line_id, "source": text, "roman": roman, "unconverted_tokens": skipped.get(line_id, []),
             "words": [{"text": word.text, "language": str(word.language) if word.language is not None else None,
                        "reading_paths": [[[{'script': group.script, 'phonemes': list(group.phonemes)}
                                            for group in path] for path in reading.paths] for reading in word.readings]}
                       for word in words if isinstance(word, G2PWord)]}
            for line_id, (text, roman, words) in enumerate(zip(source_lines, roman_lines, words_by_line, strict=True))]


def _file_signature(path):
    state = path.stat()
    return state.st_size, state.st_mtime_ns, state.st_ctime_ns, state.st_ino


def _refinement_windows(coarse, duration, path_checks):
    """Changing one group's length must not regroup the rest of the song."""
    windows = plan_windows(coarse, duration)
    prior = {item["line_id"]: LineSpan(**item) for check in path_checks
             if check.get("applied") and check.get("reason") == "compact_phrases"
             for item in check["original"]}
    if not prior:
        return windows
    original = [prior.get(row.line_id, row) for row in coarse]
    stable = [w for w in plan_windows(original, duration) if prior.keys().isdisjoint(w.context_ids)]
    kept = {i for w in stable for i in w.keep_ids}
    for w in windows:
        ids = tuple(i for i in w.keep_ids if i not in kept)
        if ids:
            stable.append(type(w)(w.start, w.end, w.context_ids, ids))
    return sorted(stable, key=lambda w: w.keep_ids[0])


def align_audio(audio_path: Path, source_lines: list[str], progress=None, *, coarse_cache=None, checkpoint=None,
                frame_checkpoint=None, cache_dir: Path | None = None, experimental: bool = False,
                refresh: bool = False, recompute: tuple[int, int] | None = None) -> dict:
    """Align source lyrics to audio. Experimental mode adds review data to the same cues."""
    import torch
    from importlib.metadata import version
    if progress is None:
        progress = lambda phase, current, total: print(f"歌词对齐进度: {phase} {current}/{total}", flush=True)
    if recompute is not None and (len(recompute) != 2 or any(type(index) is not int for index in recompute)
                                  or not 0 <= recompute[0] <= recompute[1] < len(source_lines)):
        raise ValueError("局部重算的原词行号范围无效")
    audio_path = Path(audio_path)
    signature = _file_signature(audio_path) if cache_dir is not None or audio_path.is_file() else None
    audio_digest = sha256(audio_path) if signature is not None else None

    def ensure_unchanged_audio():
        if signature is not None and signature != _file_signature(audio_path):
            raise RuntimeError(f"对齐期间音频文件已更改：{audio_path}")

    ensure_unchanged_audio()
    check_runtime()
    torch.set_num_threads(min(6, torch.get_num_threads()))
    print("    准备歌词对齐（FP32）", flush=True)
    batch = _batch_models.get()
    if batch is not None and (not batch.open or batch.owner != get_ident()):
        batch = None
    source, model_dir, pipeline = (batch.prepare_pronunciations() if batch is not None else
                                   _prepare_pronunciation_resources())
    pronunciation_issues = []
    words_by_line, roman_lines = prepare_pronunciations(pipeline, source_lines, issues=pronunciation_issues)
    from .kanjidic2 import KanjiWord
    from .numbers import NumberWord
    has_numbers = any(isinstance(word, NumberWord) for words in words_by_line for word in words)
    kanji_words = [(line_id, index, word) for line_id, words in enumerate(words_by_line)
                   for index, word in enumerate(words) if isinstance(word, KanjiWord)]
    has_ambiguous_kanji = any(len(word.readings) > 1 for _, _, word in kanji_words)
    kanji_readings = [{"line_id": line_id, "word_index": index, "text": word.text,
                       "roman": _roman_word(word), "method": "kanjidic2"}
                      for line_id, index, word in kanji_words if len(word.readings) == 1]
    if has_numbers or has_ambiguous_kanji or refresh:
        coarse_cache = None
    elif coarse_cache is not None and audio_digest is not None and (
            coarse_cache.get("audio_sha256") != audio_digest or coarse_cache.get("coarse_profile") != COARSE_PROFILE
            or coarse_cache.get("models", {}).get("coarse_revision") != MMS_REVISION):
        coarse_cache = None
    audio16 = read_audio(audio_path, 16000)
    ensure_unchanged_audio()
    duration = len(audio16) / 16000
    stats = {"mms_frames": "bypassed", "tifa_windows": {"hits": 0, "misses": 0, "errors": 0},
             "endpoint_windows": {"hits": 0, "misses": 0, "errors": 0}}
    run_info = {"profile": PROFILE, "coarse_profile": COARSE_PROFILE, "precision": "float32", "duration": duration,
                "audio_sha256": audio_digest, "experimental": experimental,
                "experiment_profile": EXPERIMENT_PROFILE if experimental else None,
                "recompute_range": list(recompute) if recompute is not None else None, "cache_stats": stats}
    if not any(roman_lines):
        lines = [LineSpan(index, None, None, "unresolved", flags=["g2p_unresolved"])
                 for index in range(len(source_lines))]
        return {**run_info, "romanized_lines": roman_lines, "pronunciation_issues": pronunciation_issues,
                "pronunciation_preview": _pronunciation_preview(source_lines, roman_lines, words_by_line, pronunciation_issues),
                "lines": [line.record() for line in lines], "endpoint_checks": [], "repeat_checks": [], "windows": []}
    runtime = {name: version(name) for name in ("torch", "transformers", "g2pflow", "numpy", "numba", "librosa",
                                                "soundfile", "scipy", "soxr", "pydantic", "omegaconf", "einops")}
    coarse = None
    onset_data = None
    level_data = None
    level_seconds = 0.0
    number_readings = []
    if coarse_cache and coarse_cache.get("romanized_lines") == roman_lines and abs(coarse_cache.get("duration", -1) - duration) < 0.001:
        try:
            candidate = [LineSpan(**item) for item in coarse_cache["coarse"]]
            if len(candidate) == len(source_lines) and not stretched_lines(candidate) and all(
                    item.line_id == i and item.start is not None and item.end is not None
                    and 0 <= item.start < item.end <= duration + 0.05 for i, item in enumerate(candidate)):
                coarse = candidate
                print("    复用整曲声学定位缓存", flush=True)
        except (TypeError, KeyError):
            pass
    def load_acoustic_frames():
        def compute_frames():
            if batch is not None:
                batch.release_refiner()
            mms_path = prepare_mms()
            frames = _mms_probabilities(audio16, mms_path, progress)
            vocab = json.loads((mms_path / "vocab.json").read_text(encoding="utf-8"))
            return *frames, vocab

        if cache_dir is None:
            values, times, frame_step, vocab = compute_frames()
            stats["mms_frames"] = "uncached"
        else:
            mms_runtime = {name: runtime[name] for name in ("torch", "transformers", "numpy", "librosa", "soundfile", "scipy", "soxr")}
            mms_identity = {"audio": audio_digest, "repo": MMS_REPO, "model": MMS_REVISION,
                            "samples": len(audio16), "runtime": mms_runtime}
            values, times, frame_step, vocab, stats["mms_frames"] = cached_mms_frames(
                Path(cache_dir) / "mms", mms_identity, compute_frames, refresh=refresh)
            if stats["mms_frames"] == "hit":
                progress("复用 MMS 帧缓存", 1, 1)
        if frame_checkpoint:
            frame_checkpoint(values, times, frame_step)
        return values, times, frame_step, vocab

    values, times, frame_step, vocab = load_acoustic_frames()
    evidence = VocalEvidence(values, times, frame_step, vocab)
    refiner, vocabulary, refiner_audio = None, None, None

    def run_window(window, *, ownership=None, review=False):
        counters = stats["endpoint_windows" if review else "tifa_windows"]

        def calculate():
            nonlocal refiner, vocabulary, refiner_audio
            if refiner is None:
                model, phones_vocabulary, _ = (batch.load_refiner(source, model_dir) if batch is not None else
                                               _load_tifa(source, model_dir))
                waveform = read_audio(audio_path, model.sample_rate)
                ensure_unchanged_audio()
                refiner, vocabulary, refiner_audio = model, phones_vocabulary, waveform
            checks = []
            kwargs = {"ownership_bounds": ownership} if ownership is not None else {}
            rows, phones, agreement = _refine_window(refiner, vocabulary, refiner_audio, words_by_line, window, coarse,
                                                     overlap_checks=None if review else checks, **kwargs)
            return rows, phones, agreement, checks

        try:
            if cache_dir is None:
                result, hit = calculate(), False
            else:
                identity = window_identity(audio_digest, runtime, [TIFA_COMMIT, TIFA_SOURCE_SHA256, TIFA_MODEL_SHA256],
                                           window, words_by_line, coarse, duration, ownership=ownership,
                                           check_overlap=not review)
                forced = recompute is not None and any(recompute[0] <= line_id <= recompute[1]
                                                        for line_id in window.context_ids)
                result, hit = cached_window(Path(cache_dir) / "tifa", identity, calculate, refresh=refresh or forced)
        except (ValueError, RuntimeError):
            counters["errors"] += 1
            raise
        counters["hits" if hit else "misses"] += 1
        return result

    path_checks = coarse_cache.get("path_checks", []) if coarse is not None else []
    if coarse is None:
        targets, owners = make_targets(roman_lines, vocab, allow_empty=True)
        path = decode_frames(values, targets, vocab["[PAD]"])
        coarse = coarse_lines(path, owners, values, targets, times, frame_step, len(source_lines))
        if has_numbers:
            number_readings = select_number_readings(values, times, vocab, words_by_line, coarse, progress)
        if has_ambiguous_kanji:
            chosen = _select_acoustic_readings(values, times, vocab, words_by_line, coarse, progress,
                                               KanjiWord, "汉字读音")
            kanji_readings.extend({**record, "source": "kanjidic2"} for record in chosen)
        if has_numbers or has_ambiguous_kanji:
            roman_lines = [normalize_roman(" ".join(_roman_word(word) for word in words)) for words in words_by_line]
            targets, owners = make_targets(roman_lines, vocab, allow_empty=True)
            path = decode_frames(values, targets, vocab["[PAD]"])
            coarse = coarse_lines(path, owners, values, targets, times, frame_step, len(source_lines))
        from .path_search import select_paths
        path_checks = select_paths(coarse, path, targets, owners, evidence,
                                   duration, run_window)
        if stretched_lines(coarse):
            missing_onsets = {item["line_id"] for item in pronunciation_issues if item["missing_start"]}
            first_word_units = [roman_units(words[0]) if words and i not in missing_onsets else ()
                                for i, words in enumerate(words_by_line)]
            onset_data = (first_word_units, roman_lines, vocab, values, times, frame_step)
            then = perf_counter()
            prefix_units = [[unit for word in words[:4] for unit in roman_units(word)] if i not in missing_onsets else []
                            for i, words in enumerate(words_by_line)]
            level_data = (prefix_units, roman_lines, vocab, values, times, frame_step, frame_levels(audio16, times, frame_step))
            level_seconds = perf_counter() - then
        del values, path
    _mark_pronunciation_issues(coarse, pronunciation_issues)
    base_result = {
        **run_info, "runtime": runtime,
        "models": {"coarse": MMS_REPO, "coarse_revision": MMS_REVISION, "refiner": "TIFA-1.0", "tifa_code": TIFA_COMMIT,
                   "tifa_model_sha256": TIFA_MODEL_SHA256, "unidic": UNIDIC_VERSION},
        "path_checks": path_checks, "romanized_lines": roman_lines, "coarse": [item.record() for item in coarse],
        "pronunciation_issues": pronunciation_issues,
        "pronunciation_preview": _pronunciation_preview(source_lines, roman_lines, words_by_line, pronunciation_issues),
        "number_readings": number_readings,
        "kanji_readings": sorted(kanji_readings, key=lambda item: (item["line_id"], item["word_index"])),
    }
    if checkpoint:
        checkpoint(base_result)
    windows = _refinement_windows(coarse, duration, path_checks)
    del audio16
    gc.collect()
    refined = []
    window_records = []
    tifa_starts = {}
    overlap_checks = []
    owned_phones = {}
    for index, window in enumerate(windows):
        try:
            rows, phones, agreement, checks = run_window(window)
            refined.extend(rows)
            overlap_checks.extend(checks)
            for phone in phones:
                if phone["line_id"] in window.keep_ids:
                    owned_phones.setdefault(phone["line_id"], []).append(phone)
            if onset_data is not None:
                for row in rows:
                    phone = next(iter(owned_phones.get(row.line_id, ())), None)
                    if row.start is not None:
                        tifa_starts[row.line_id] = row.start
                    elif phone is not None and phone["start"] < phone["end"]:
                        # The sentence may have lost only its final phone.
                        tifa_starts[row.line_id] = phone["start"]
            window_records.append({"start": window.start, "end": window.end, "lines": list(window.keep_ids),
                                   "agreement": agreement, "phones": phones})
        except (ValueError, RuntimeError) as error:
            window_records.append({"start": window.start, "end": window.end, "lines": list(window.keep_ids), "error": str(error)})
            print(f"    精对齐窗口 {index + 1} 失败: {error}", flush=True)
        progress("逐句精对齐", index + 1, len(windows))
    preferred = merge_refinement(coarse, refined, duration) if onset_data is not None else None
    onset_checks, onset_repairs = (merge_verified_onsets(preferred, coarse, tifa_starts, *onset_data)
                                  if onset_data is not None else ([], []))
    then = perf_counter()
    level_checks, level_repairs = (merge_level_onsets(preferred, coarse, tifa_starts, *level_data)
                                  if level_data is not None else ([], []))
    level_seconds += perf_counter() - then
    overlap_candidates = [{"line_id": check["line_id"], "word": check["word"], "start": check["candidate_start"],
                           "previous_end": check["boundary"], "applied": False}
                          for check in overlap_checks if check["reason"] == "supported"]
    refined_by_id = {row.line_id: row for row in refined}
    context_attempts = {}
    review_ids = [row.line_id for row in coarse if needs_endpoint_check(refined_by_id.get(row.line_id),
                                                                        owned_phones.get(row.line_id), row)]
    for position, line_id in enumerate(review_ids):
        attempts = context_attempts[line_id] = []
        for mode, window, ownership in endpoint_windows(coarse, line_id, duration):
            record = {"mode": mode, "start_time": window.start, "end_time": window.end,
                      "context_ids": list(window.context_ids), "ownership": list(ownership[line_id])}
            try:
                rows, phones, agreement, _ = run_window(window, ownership=ownership, review=True)
                line_phones = [phone for phone in phones if phone["line_id"] == line_id]
                record.update(coverage=rows[0].coverage, agreement=agreement)
                for side in ("start", "end"):
                    record[side] = edge_observation(line_phones, side)
                    record[f"{side}_word"] = edge_word_evidence(line_phones, side)
            except (ValueError, RuntimeError) as error:
                record["error"] = str(error)
            attempts.append(record)
        progress("复查歌词句首与句尾", position + 1, len(review_ids))
    result, endpoint_checks = merge_acoustic_edges(coarse, refined, owned_phones, roman_lines, duration,
                                                   evidence, context_attempts, preferred=preferred,
                                                   overlap_candidates=overlap_checks)
    _mark_pronunciation_issues(result, pronunciation_issues)
    from .phrase_search import repeat_regions, review_repeated_phrases
    repeat_regions_found = repeat_regions(roman_lines)
    repeat_checks = review_repeated_phrases(roman_lines, coarse, duration, evidence) if experimental else []
    ensure_unchanged_audio()
    return {
        **base_result,
        "mms_onset_checks": onset_checks, "mms_onset_repairs": onset_repairs,
        "level_onset_checks": level_checks, "level_onset_repairs": level_repairs,
        "level_onset_seconds": round(level_seconds, 3),
        "overlap_onset_checks": overlap_checks,
        "overlap_onset_repairs": [], "overlap_onset_candidates": overlap_candidates,
        "endpoint_checks": endpoint_checks, "repeat_checks": repeat_checks,
        "repeat_line_ids": [index for start, end in repeat_regions_found for index in range(start, end + 1)],
        "refinement": [item.record() for item in refined],
        "lines": [item.record() for item in result], "windows": window_records,
    }

