"""Use query-conditioned TIFA evidence to retrieve phrases in wide audio regions."""
import math

import numpy as np

from .core import coarse_lines, decode_frames, make_targets
from .phrase_search import Candidate, ordered_timeline, retrieve_candidates


def require_vocal_support(candidates, mms_frames, mms_times, mms_step, mms_vocab, step):
    """Reject a text-conditioned fit in silence, using audio-only evidence."""
    labels = [idx for char, idx in mms_vocab.items() if len(char) == 1 and char in "abcdefghijklmnopqrstuvwxyz'"]
    silence = np.maximum(mms_frames[:, mms_vocab["[PAD]"]], mms_frames[:, mms_vocab["|"]])
    stronger = np.max(mms_frames[:, labels], axis=1) > silence
    smoothing = max(1, round(.14 / mms_step))
    voice = np.convolve(stronger, np.ones(smoothing) / smoothing, mode="same") >= .3
    frames = np.flatnonzero(voice)
    count = np.concatenate(([0], voice.cumsum()))
    checked = []
    for row in candidates:
        supported = []
        for candidate in row:
            t0, t1 = candidate.start*step, candidate.end*step
            a, b = np.searchsorted(mms_times, [t0, t1])
            p, q = np.searchsorted(frames, [a, b])
            if p == q:
                continue
            inside = frames[p:q]
            edge_slack = max(1, round(.25 / mms_step))
            if inside[0] - a > edge_slack or b - 1 - inside[-1] > edge_slack:
                continue
            if len(inside) > 1 and np.max(np.diff(inside)) * mms_step > 2.:
                continue
            fraction = (count[b] - count[a]) / (b - a)
            supported.append(Candidate(candidate.start, candidate.end, candidate.score - .5*(1 - fraction)))
        checked.append(supported)
    return checked


def _evidence(engine, vocabulary, waveform, words, left, right):
    import torch
    from lib.g2p_encoding import encode_paths
    from lib.path_traversal import materialize_paths

    data, _, _ = encode_paths(words, vocabulary, oov_handling="force", languages=["ja", "en"], default_language="ja")
    data = {k: torch.from_numpy(v).unsqueeze(0) for k, v in data.items()}
    audio = torch.from_numpy(waveform[left:right]).unsqueeze(0)
    with torch.inference_mode():
        spec = engine.spectrogram(audio, torch.tensor([(right - left) / engine.sample_rate]))
        choices = engine.score(spec, paths=data["paths"], words=data["words"], candidates=data["candidates"]).choices
        tokens, owners, _ = materialize_paths(data["paths"], data["words"], data["groups"], choices)
        active = tokens != 0
        if not active.any():
            return None, None
        xf, logits, tf, _ = engine.model(spec.features, tokens, spec.mask, active)
        xf = torch.nn.functional.normalize(xf[0, spec.mask[0]].float(), dim=1)
        tf = torch.nn.functional.normalize(tf[0, active[0]].float(), dim=1)
        sim = (xf @ tf.T).cpu().numpy()
        logits = logits[0,spec.mask[0]].float().cpu().numpy()
    ids = tokens[0, active[0]].tolist()
    owners = owners[0, active[0]].tolist()
    starts = [i == 0 or o != owners[i-1] for i, o in enumerate(owners)]
    # Score identities and whole-token similarity on the same frames. A voiced
    # frame matching a different phone is weak support for a target phone.
    log_floor = np.maximum(logits[:, 0], logits.max(axis=1) - 1.)
    phone_support = np.maximum(-6., logits[:, ids] - log_floor[:, None])
    sim_support = sim - np.maximum(.05, sim.max(axis=1)[:, None] - .12)
    return .35 * phone_support + 3. * sim_support, starts


def search_conditioned(engine, vocabulary, waveform, words, roman, mms_frames, mms_times, mms_step, mms_vocab,
                       progress=None, *, guard_voice=False):
    """Seed broad search regions from audio; every returned interval is recomputed."""
    target, owner = make_targets(roman, mms_vocab, allow_empty=True)
    path = decode_frames(mms_frames, target, mms_vocab["[PAD]"])
    seeds = coarse_lines(path, owner, mms_frames, target, mms_times, mms_step, len(roman))
    rate, step = engine.sample_rate, engine.timestep
    hop = round(rate * step)
    n_frames = len(waveform) // hop
    duration = n_frames * step
    all_candidates, weights = [], []
    for i, query in enumerate(words):
        seed = seeds[i]
        if not query or seed.start is None:
            all_candidates.append([])
            weights.append(1.)
            continue
        previous = [r.start for r in seeds[max(0, i-3):i] if r.start is not None]
        after = [r.end for r in seeds[i+1:i+4] if r.end is not None]
        left = max(0., max(min(previous, default=0.) - .5, seed.start - 6.))
        right = min(duration, min(max(after, default=duration) + .5, seed.end + 6.))
        # Overlapping crops let a phrase be evaluated as a whole even if the
        # coarse pass split it, while keeping inference memory bounded.
        width = min(12., max(5.0, seed.end - seed.start + 1.))
        last_crop = max(left, right - width)
        origins = [float(t) for t in np.arange(left, last_crop, width * .5)] + [last_crop]
        combined = {}
        for origin in origins:
            start_frame = round(origin / step)
            stop_frame = min(n_frames, round(min(right, origin + width) / step))
            matrix, starts = _evidence(engine, vocabulary, waveform, query, start_frame * hop, stop_frame * hop)
            if matrix is None:
                continue
            for candidate in retrieve_candidates(matrix, list(range(matrix.shape[1])), starts, step, per_bin=3):
                a, b = candidate.start + start_frame, candidate.end + start_frame
                # Excerpts touching a crop edge are incomplete hypotheses.
                if (a == start_frame and a > 0) or (b >= stop_frame - 1 and stop_frame < n_frames):
                    continue
                key = (a, b)
                if key not in combined or combined[key].score < candidate.score:
                    combined[key] = Candidate(a, b, candidate.score)
        all_candidates.append(list(combined.values()))
        n = len(roman[i].replace(' ', ''))
        weights.append(math.sqrt(max(1, n)) * min(1., n / 8.))
        if progress:
            progress(i + 1, len(words))
    checked = require_vocal_support(all_candidates, mms_frames, mms_times, mms_step, mms_vocab, step) if guard_voice else all_candidates
    picks = ordered_timeline(checked, weights, missing_score=-1.9)
    return picks, all_candidates, step
