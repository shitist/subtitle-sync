"""Read TIFA's frame classifier without supplying sung text to the model."""
import numpy as np


def phone_frames(engine, waveform, *, progress=None):
    import torch
    from lib.vocabulary import MASK_TOKEN

    rate, step = engine.sample_rate, engine.timestep
    hop = round(rate * step)
    samples = len(waveform)
    stride, context = 8 * rate, int(1.5 * rate)
    scores, times = [], []
    unknown = torch.full((1, 1), MASK_TOKEN, dtype=torch.long)
    for start in range(0, samples, stride):
        end = min(samples, start + stride)
        left, right = max(0, start - context), min(samples, end + context)
        clip = torch.from_numpy(waveform[left:right]).unsqueeze(0)
        with torch.inference_mode():
            spec = engine.spectrogram(clip, torch.tensor([(right - left) / rate]))
            _, logits, _, _ = engine.model(spec.features, unknown, spec.mask, unknown != 0)
        t = left + np.arange(logits.shape[1]) * hop
        valid = (t >= start) & (t < end) & spec.mask[0].cpu().numpy()
        scores.append(logits[0].float().cpu().numpy()[valid])
        times.append(t[valid] / rate)
        if progress:
            progress(end / rate, samples / rate)
    return np.concatenate(scores), np.concatenate(times), step


def phone_queries(words_by_line, vocabulary):
    import torch
    from lib.g2p_encoding import encode_paths
    from lib.path_traversal import first_choices, materialize_paths

    result = []
    for words in words_by_line:
        if not words:
            result.append(([], []))
            continue
        data, _, _ = encode_paths(words, vocabulary, oov_handling="force", languages=["ja", "en"], default_language="ja")
        data = {key: torch.from_numpy(value).unsqueeze(0) for key, value in data.items()}
        ids, owner, _ = materialize_paths(data["paths"], data["words"], data["groups"], first_choices(data["candidates"]))
        present = ids[0] != 0
        labels = ids[0, present].tolist()
        owners = owner[0, present].tolist()
        result.append((labels, [i == 0 or owner != owners[i-1] for i, owner in enumerate(owners)]))
    return result
