"""General video captions: faster-whisper transcription + WhisperX alignment."""
from __future__ import annotations

import gc
import json
import math
import re
from importlib.metadata import version
from pathlib import Path

from asr_models import WHISPER_MODELS
from speech_catalog import ALIGN_MODELS, LANGUAGE_CODES, language_label
from subtitle_delivery import OutputRun, atomic_json, batch_plans, check_cancelled, plan_output, reject_conflicts
from subtitle_delivery import run_batch, stage, timeline_warnings
from subtitle_media import TIMELINE_PROFILE
from subtitle_style import DEFAULT_FONT

PROFILE = "speech-whisperx-v2-timeline"
NO_SPACE_LANGUAGES = {"ja", "zh", "yue", "th", "lo", "my"}


def _valid_span(word: dict) -> bool:
    start, end = word.get("start"), word.get("end")
    return (isinstance(start, (int, float)) and isinstance(end, (int, float))
            and math.isfinite(start) and math.isfinite(end) and 0 <= start < end)


def _text_key(text: str) -> str:
    return re.sub(r"\s+", "", text)


def choose_words(original: dict, aligned: dict | None) -> tuple[list[dict], str]:
    """Only accept complete timed text; otherwise retain the original ASR timing."""
    if aligned is not None:
        words = aligned.get("words", [])
        if (words and all(_valid_span(w) for w in words)
                and all(a["start"] <= b["start"] for a, b in zip(words, words[1:]))
                and _text_key("".join(w["word"] for w in words)) == _text_key(original["text"])):
            return [dict(w, stage="aligned") for w in words], "aligned"
    words = original.get("words", [])
    if (words and all(_valid_span(w) for w in words)
            and all(a["start"] <= b["start"] for a, b in zip(words, words[1:]))
            and _text_key("".join(w["word"] for w in words)) == _text_key(original["text"])):
        return [dict(w, stage="asr") for w in words], "asr"
    if original["text"].strip() and _valid_span(original):
        return [{"word": original["text"].strip(), "start": original["start"],
                 "end": original["end"], "stage": "asr_segment"}], "asr_segment"
    return [], "empty"


def make_cues(words: list[dict], language: str) -> list[dict]:
    """Group timed words; no time is inferred from text length."""
    cues, current = [], []
    compact = language in NO_SPACE_LANGUAGES
    max_chars = 28 if compact else 84

    def render(items):
        return ("" if compact else " ").join(w["word"].strip() for w in items).strip()

    def flush():
        if current:
            cues.append({"start": current[0]["start"], "end": max(w["end"] for w in current),
                         "text": render(current), "stage": "aligned" if all(
                             w["stage"] == "aligned" for w in current) else "asr", "words": list(current)})
            current.clear()

    for word in words:
        if not word.get("word", "").strip() or not _valid_span(word):
            continue
        if current and (word["start"] - current[-1]["end"] >= 0.65
                        or word["end"] - current[0]["start"] > 7.0
                        or len(render(current + [word])) > max_chars
                        or word["stage"] != current[-1]["stage"]):
            flush()
        current.append(word)
        if re.search(r"[。！？!?…][\"'’”）)]*$|\.[\"'’”）)]*$", word["word"].strip()):
            flush()
    flush()
    # Do not manufacture boundary positions when independent segments overlap.
    for first, second in zip(cues, cues[1:]):
        if first["end"] > second["start"]:
            first.setdefault("flags", []).append("overlapping_cues")
            second.setdefault("flags", []).append("overlapping_cues")
    for cue in cues:
        text = cue["text"]
        speed = len(text) / (cue["end"] - cue["start"])
        cue["characters_per_second"] = round(speed, 2)
        cue["longest_line_chars"] = max(map(len, text.splitlines()), default=0)
        if speed > (13 if compact else 20):
            cue.setdefault("flags", []).append("high_reading_speed")
        if cue["longest_line_chars"] > (28 if compact else 42):
            cue.setdefault("flags", []).append("long_line")
    return cues


def transcribe(audio_path: Path, model_name: str, language: str, use_vad: bool) -> dict:
    from faster_whisper import WhisperModel
    import ctranslate2
    device = "cuda" if ctranslate2.get_cuda_device_count() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    print(f"    正在加载 Whisper 模型: {model_name} · {device}/{compute_type}", flush=True)
    model = WhisperModel(model_name, device=device, compute_type=compute_type)
    try:
        segments, info = model.transcribe(
            str(audio_path), language=None if language == "auto" else language,
            word_timestamps=True, vad_filter=use_vad, beam_size=5,
            condition_on_previous_text=False,
        )
        rows = []
        for segment in segments:
            check_cancelled()
            rows.append({"start": segment.start, "end": segment.end, "text": segment.text,
                         "words": [{"word": w.word, "start": w.start, "end": w.end,
                                    "score": w.probability} for w in (segment.words or [])]})
            progress = min(99, round(segment.end / max(info.duration, 0.001) * 100))
            print(f"视频字幕进度: 识别语音 {progress}/100", flush=True)
        return {"language": info.language, "language_probability": info.language_probability,
                "segments": rows}
    finally:
        del model
        gc.collect()


def refine(audio_path: Path, transcript: dict) -> tuple[list[dict], dict]:
    language = transcript["language"]
    model_id = ALIGN_MODELS.get(language)
    report = {"model": model_id, "aligned_segments": 0, "asr_segments": 0, "errors": [],
              "fallback_segments": [], "unresolved_segments": []}
    segments = transcript["segments"]
    if not segments:
        return [], report

    def record_fallback(index, original, mode, reason):
        if not original["text"].strip():
            return
        row = {"segment": index + 1, "start": original.get("start"), "end": original.get("end"),
               "mode": mode, "reason": reason}
        report["fallback_segments" if mode != "empty" else "unresolved_segments"].append(row)

    if not model_id:
        print(f"    对齐模型: {language_label(language)} 没有配置模型。", flush=True)
        words = []
        for index, original in enumerate(segments):
            check_cancelled()
            selected, mode = choose_words(original, None)
            record_fallback(index, original, mode, "no_alignment_model")
            words.extend(selected)
        report["asr_segments"] = len(segments)
        return words, report
    import numpy as np
    import soundfile as sf
    import torch
    import whisperx
    audio, sample_rate = sf.read(audio_path, dtype="float32")
    if sample_rate != 16000 or audio.ndim != 1:
        raise ValueError("语音对齐需要 16 kHz 单声道音频")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(min(6, torch.get_num_threads()))
    model = metadata = None
    print(f"    对齐模型: {model_id}", flush=True)
    model, metadata = whisperx.load_align_model(language, device, model_name=model_id)
    all_words = []
    try:
        for index, original in enumerate(segments):
            check_cancelled()
            aligned = None
            fallback_reason = "incomplete_word_alignment"
            if model is not None:
                # Include neighboring audio so a coarse ASR boundary can move.
                start = max(0.0, original["start"] - 0.5)
                end = min(len(audio) / 16000, original["end"] + 0.5)
                left, right = int(start * 16000), int(math.ceil(end * 16000))
                offset = left / 16000
                local = {"text": original["text"], "start": 0.0, "end": (right - left) / 16000}
                try:
                    if right <= left or right - left > 35 * 16000:
                        raise ValueError("识别片段超过精对齐窗口长度")
                    result = whisperx.align([local], model, metadata, np.ascontiguousarray(audio[left:right]),
                                            device, interpolate_method="ignore")
                    local_words = [dict(w) for row in result["segments"] for w in row.get("words", [])]
                    for word in local_words:
                        for key in ("start", "end"):
                            if isinstance(word.get(key), (int, float)):
                                word[key] += offset
                    aligned = {"words": local_words}
                except (ValueError, RuntimeError) as error:
                    report["errors"].append({"segment": index, "error": str(error)})
                    fallback_reason = "alignment_error"
            words, stage = choose_words(original, aligned)
            if aligned is not None and stage != "aligned":
                report["errors"].append({"segment": index, "error": "incomplete_word_alignment"})
            if stage != "aligned":
                record_fallback(index, original, stage, fallback_reason)
            report["aligned_segments" if stage == "aligned" else "asr_segments"] += 1
            all_words.extend(words)
            print(f"视频字幕进度: 对齐时间轴 {index + 1}/{len(segments)}", flush=True)
    finally:
        del model
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
    return all_words, report


def process_video(video: Path, output: Path | None, *, helpers, model_name="large-v3", language="auto",
                  no_vad=False, no_burn=False, refresh=False, subtitle_font=DEFAULT_FONT, subtitle_size=None,
                  return_result=False):
    if model_name not in WHISPER_MODELS:
        raise ValueError("视频自动字幕请选择 Whisper 模型")
    if language not in ("auto", *LANGUAGE_CODES):
        raise ValueError(f"不支持的识别语言: {language}")
    video = Path(video)
    plan = plan_output(video, output, no_burn=no_burn)
    cache = plan.root / "speech.json"
    reject_conflicts((cache,), (video,))
    with OutputRun(plan, inputs=(video,)) as delivery:
        if not no_burn:
            helpers.preflight_burn(video, plan.video, subtitle_font, subtitle_size)
        helpers._banner(f"处理: {video.name}")
        result, report = _process_video(video, cache, delivery, helpers, model_name, language, no_vad, no_burn,
                                        refresh, subtitle_font, subtitle_size)
    return result if return_result else report


def _process_video(video, cache, delivery, helpers, model_name, language, no_vad, no_burn,
                   refresh, subtitle_font, subtitle_size):
    metadata = {"profile": PROFILE, "video": helpers._file_fingerprint(video), "model": model_name,
                "language": language, "vad": not no_vad,
                "whisperx": version("whisperx"), "faster_whisper": version("faster-whisper")}
    cached = cached_transcript = None
    if not refresh and cache.is_file():
        try:
            candidate = json.loads(cache.read_text(encoding="utf-8"))
            if isinstance(candidate, dict) and candidate.get("metadata") == metadata:
                transcript = candidate.get("transcript")
                if isinstance(transcript, dict) and isinstance(transcript.get("language"), str):
                    if isinstance(transcript.get("segments"), list):
                        cached_transcript = transcript
                if (isinstance(transcript, dict) and isinstance(transcript.get("language"), str)
                        and isinstance(candidate.get("words"), list) and isinstance(candidate.get("alignment"), dict)):
                    cached = candidate
        except (OSError, ValueError):
            pass
    if cached is None:
        with delivery.workspace("audio") as temp:
            audio = temp / "speech.wav"
            helpers._step(1, 5, "提取音频", stage_id="prepare_audio")
            helpers.extract_audio(video, audio, sample_rate=16000, channels=1)
            helpers._step(2, 5, "复用转录缓存" if cached_transcript else "识别语音", stage_id="transcribe")
            if cached_transcript:
                transcript = cached_transcript
            else:
                transcript = transcribe(audio, model_name, language, not no_vad)
                atomic_json(cache, {"metadata": metadata, "transcript": transcript})
            print(f"    检测到语言: {language_label(transcript['language'])}", flush=True)
            helpers._step(3, 5, "对齐时间轴", stage_id="align")
            words, alignment = refine(audio, transcript)
            cached = {"metadata": metadata, "transcript": transcript, "words": words, "alignment": alignment}
            atomic_json(cache, cached)
    else:
        print("    复用视频字幕缓存", flush=True)
    helpers._step(4, 5, "生成字幕", stage_id="write_subtitles")
    cues = make_cues(cached["words"], cached["transcript"]["language"])
    aligned = [helpers.AlignmentItem(cue["start"], cue["end"], cue["text"]) for cue in cues]
    draft = bool(cached["alignment"].get("unresolved_segments"))
    compact = cached["transcript"]["language"] in NO_SPACE_LANGUAGES
    report = {"profile": PROFILE, "language": cached["transcript"]["language"], "timeline": TIMELINE_PROFILE,
              "models": {"recognizer": model_name, "aligner": cached["alignment"]["model"]},
              "summary": {"line_count": len(cues), "draft": draft, **cached["alignment"]}, "lines": cues,
              "timeline_warnings": timeline_warnings(aligned),
              "reading_limits": {"characters_per_second": 13 if compact else 20,
                                 "line_chars": 28 if compact else 42}}
    atomic_json(delivery.report, report)
    if not cues:
        raise ValueError(f"未识别到有效语音，详情见 {delivery.report}")
    helpers.generate_srt(aligned, delivery.srt, bom=True)
    artifacts = ("srt", "report")
    if not no_burn and not draft:
        helpers._step(5, 5, "导出视频", stage_id="burn")
        helpers.burn_subtitles(video, delivery.srt, delivery.video, subtitle_font=subtitle_font, subtitle_size=subtitle_size)
        artifacts += ("video",)
    stage("commit", "提交导出文件")
    outputs = delivery.publish_draft() if draft else delivery.commit(artifacts=artifacts)
    status = "draft" if draft else "success"
    print(f"    完成：{len(cues)} 条字幕", flush=True)
    return delivery.make_result(status, outputs, "部分语音缺少可用时间，已保存草稿" if draft else None), report


def process_batch(video_dir: Path, output_dir: Path | None, *, cancel_file=None, retry_results=None, **kwargs):
    plans = batch_plans(video_dir, output_dir, no_burn=kwargs.get("no_burn", False))
    entries = [(video, plan, None, None) for video, plan in plans]
    return run_batch(entries, lambda video, plan, _extra: process_video(video, plan.video, return_result=True, **kwargs),
                     cancel_file=cancel_file, retry_results=retry_results)
