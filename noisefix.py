"""
Background-noise handling for edits (used by complete_speech.py).

A  fill_dead       Fill the phone's digital-silence gaps with her matching background BEFORE splicing.
A2 fill_gated     Same for gated pauses that dip far below her real background (not exactly zero).
B  side_floors     Measure the noise floor over 200 ms on each side of a seam; the clone's background
                   (and any inserted pause) is a bed that fades from the left-side floor to the right-side one.
C  level_pieces    Raise every kept piece of her audio to one common noise floor (the noisiest piece's
                   floor, per frequency band) so the background never steps up or down mid-edit.
   floor_db        Metric: noise floor (dB) in a 200 ms window, from its quietest frames.
"""
from __future__ import annotations

import numpy as np

NFFT, HOP = 1024, 256


def floor_spectrum(x: np.ndarray, sr: int, q=30) -> np.ndarray | None:
    """Median magnitude spectrum of the quietest q % of frames that are not digital silence."""
    import librosa
    if len(x) < NFFT:
        return None
    S = np.abs(librosa.stft(x, n_fft=NFFT, hop_length=HOP, center=False))
    e = S.sum(0)
    ok = e > 1e-7
    if ok.sum() < 3:
        return None
    S, e = S[:, ok], e[ok]
    return np.median(S[:, e <= np.percentile(e, q)], axis=1)


def floor_db(x: np.ndarray, sr: int) -> float | None:
    s = floor_spectrum(x, sr, q=10)
    if s is None:
        return None
    return float(20 * np.log10(np.sqrt(np.mean(s ** 2)) + 1e-12))


def shaped_noise(spec: np.ndarray, n: int, seed=0) -> np.ndarray:
    """Steady noise of n samples whose median STFT magnitude equals spec."""
    import librosa
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n + NFFT).astype(np.float32)
    for _ in range(2):
        W = librosa.stft(w, n_fft=NFFT, hop_length=HOP)
        cur = np.median(np.abs(W), axis=1) + 1e-12
        w = librosa.istft(W * (spec / cur)[:, None], hop_length=HOP, length=len(w))
    return w[NFFT // 2: NFFT // 2 + n].astype(np.float32)


def bed(spec_left: np.ndarray, spec_right: np.ndarray, n: int, seed=0) -> np.ndarray:
    """Noise bed that fades from the left-side background to the right-side one."""
    a, b = shaped_noise(spec_left, n, seed), shaped_noise(spec_right, n, seed + 7)
    if np.allclose(spec_left, spec_right):
        return a
    t = np.linspace(0, np.pi / 2, n, dtype=np.float32)
    return a * np.cos(t) + b * np.sin(t)


def fill_dead(x: np.ndarray, sr: int, spec: np.ndarray, min_s=0.003) -> tuple[np.ndarray, float]:
    """Replace runs of exact digital silence (>= 3 ms) with background noise. Returns (audio, seconds filled)."""
    dead = np.abs(x) < 1e-6
    if not dead.any():
        return x, 0.0
    k = max(1, int(min_s * sr))
    runs = np.convolve(dead.astype(np.float32), np.ones(k, np.float32), "same") >= k - 0.5
    if not runs.any():
        return x, 0.0
    h = np.hanning(2 * k)
    mask = np.clip(np.convolve(runs.astype(np.float32), h / h.sum(), "same"), 0, 1)
    return (x + shaped_noise(spec, len(x), seed=4242) * mask).astype(np.float32), float(runs.sum() / sr)


def side_floors(left_audio: np.ndarray | None, right_audio: np.ndarray | None, sr: int, fallback: np.ndarray,
                win_s=0.2):
    """Background spectrum in the last 200 ms of the audio before a seam and the first 200 ms after it."""
    w = int(win_s * sr)
    L = floor_spectrum(left_audio[-w:], sr) if left_audio is not None and len(left_audio) >= NFFT else None
    R = floor_spectrum(right_audio[:w], sr) if right_audio is not None and len(right_audio) >= NFFT else None
    L = L if L is not None else (R if R is not None else fallback)
    R = R if R is not None else L
    return L, R


def level_pieces(pieces: list[np.ndarray], sr: int, fallback: np.ndarray, seed=77):
    """Add just enough shaped noise to each piece so all share one floor (per-band max across pieces)."""
    floors = [floor_spectrum(p, sr, q=10) if len(p) >= int(0.3 * sr) else None for p in pieces]
    have = [f for f in floors if f is not None]
    target = np.max(np.stack(have), axis=0) if have else fallback
    out, added = [], []
    for i, (p, f) in enumerate(zip(pieces, floors)):
        if f is None:
            out.append(p)
            added.append(0.0)
            continue
        extra = np.sqrt(np.maximum(target ** 2 - f ** 2, 0))
        if np.sqrt(np.mean(extra ** 2)) < 1e-9:
            out.append(p)
            added.append(0.0)
            continue
        out.append((p + shaped_noise(extra, len(p), seed=seed + i)).astype(np.float32))
        added.append(round(float(20 * np.log10(np.sqrt(np.mean(target ** 2)) / np.sqrt(np.mean(f ** 2)))), 1))
    return out, target, added


def fill_gated(x: np.ndarray, sr: int, speech: list[tuple[float, float]], drop_db=12.0):
    """Phones often gate pauses: the background dips to (near) digital silence and comes back.
    Find the real background level (75th percentile of non-speech 20 ms frames), then fill every
    non-speech frame more than 12 dB below it (incl. exact silence) with matching noise.
    Returns (audio, background spectrum, seconds filled, background dB)."""
    import librosa
    f = int(0.02 * sr)
    nfr = len(x) // f
    rms = np.sqrt(np.mean(x[: nfr * f].reshape(nfr, f) ** 2, axis=1)) + 1e-12
    db = 20 * np.log10(rms)
    t = (np.arange(nfr) + 0.5) * 0.02
    ns = np.ones(nfr, bool)
    for a, b in speech:
        ns &= ~((t > a - 0.05) & (t < b + 0.05))
    if ns.sum() < 10:
        return x, floor_spectrum(x, sr), 0.0, None
    level = float(np.percentile(db[ns], 75))
    good = ns & (np.abs(db - level) < 3)
    gated = ns & (db < level - drop_db)
    # spectrum of the real background = median spectrum over the "good" non-speech frames
    S = np.abs(librosa.stft(x, n_fft=NFFT, hop_length=HOP))
    st = librosa.frames_to_time(np.arange(S.shape[1]), sr=sr, hop_length=HOP)
    gi = np.clip((st / 0.02).astype(int), 0, nfr - 1)
    spec = np.median(S[:, good[gi]], axis=1) if good[gi].sum() >= 5 else floor_spectrum(x, sr, q=50)
    if not gated.any():
        return x, spec, 0.0, level
    mask = np.repeat(gated.astype(np.float32), f)
    mask = np.concatenate([mask, np.zeros(len(x) - len(mask), np.float32)])
    h = np.hanning(int(0.01 * sr) * 2)
    mask = np.clip(np.convolve(mask, h / h.sum(), "same"), 0, 1)
    return (x + shaped_noise(spec, len(x), seed=4242) * mask).astype(np.float32), spec, float(gated.sum() * 0.02), level
