"""
Seam matching for cloned words (used by complete_speech.py).

Step 1  Regenerate a LONGER phrase: up to 2 of her real words before the new words and up to 2 after
        (same sentence only), e.g. "make sounds, so it's difficult for". Then try every possible splice
        point inside that overlap and keep the pair (left seam, right seam) where the clone's pitch and
        voice colour best match her real audio on the other side. More of the phrase may come from the
        clone if that hides the seam better.
Step 2  Bend the clone's pitch with a smooth ramp so it starts at her pitch before the left seam and
        ends at her pitch after the right seam, and stretch it to her local speaking rate
        (Praat PSOLA via parselmouth).
Metrics Pitch jump (semitones) and voice-colour jump (log-mel distance) across each seam, compared with
        the same numbers across her own natural word boundaries.
"""
from __future__ import annotations

import re

import numpy as np

SR16 = 16000
END_PUNCT = (".", "?", "!")


# ----------------------------------------------------------------------------------------------
# measuring
# ----------------------------------------------------------------------------------------------
class Track:
    """Pitch (Praat) and log-mel frames of one signal, 10 ms hop, so windows can be looked up by time."""

    def __init__(self, x: np.ndarray, sr: int):
        import librosa
        import parselmouth
        self.sr = sr
        snd = parselmouth.Sound(x.astype(np.float64), sampling_frequency=sr)
        p = snd.to_pitch(time_step=0.01, pitch_floor=65, pitch_ceiling=450)
        self.t = np.array(p.xs())
        self.f0 = p.selected_array["frequency"]  # 0 = unvoiced
        m = librosa.feature.melspectrogram(y=x, sr=sr, n_fft=2048 if sr > 24000 else 1024,
                                           hop_length=int(0.01 * sr), n_mels=64, fmax=min(8000, sr // 2))
        self.mel = np.log(m + 1e-9)

    def window(self, t: float, direction: str, n=15, search=0.6):
        """Median pitch and mean log-mel of the n voiced frames nearest t, looking back ('before') or forward."""
        if direction == "before":
            idx = np.where((self.t <= t) & (self.t >= t - search) & (self.f0 > 0))[0][-n:]
        else:
            idx = np.where((self.t >= t) & (self.t <= t + search) & (self.f0 > 0))[0][:n]
        if len(idx) < 3:
            return None
        frames = np.clip(np.round(self.t[idx] * 100).astype(int), 0, self.mel.shape[1] - 1)
        return float(np.median(self.f0[idx])), self.mel[:, frames].mean(1)


def jump(a, b) -> tuple[float, float] | None:
    """(pitch jump in semitones, voice-colour distance) between two windows."""
    if a is None or b is None:
        return None
    st = abs(12 * np.log2(b[0] / a[0]))
    # colour = shape of the spectrum only; overall loudness is matched separately, so remove it here
    da, db = a[1] - a[1].mean(), b[1] - b[1].mean()
    col = float(np.linalg.norm(da - db) / np.sqrt(len(da)))
    return float(st), col


def natural_jumps(audio: np.ndarray, sr: int, words: list[dict], track: Track | None = None) -> dict:
    """Her own pitch / colour jumps across word boundaries inside phrases (gap < 0.3 s): the target range."""
    tr = track or Track(audio, sr)
    st, col = [], []
    for i in range(len(words) - 1):
        if words[i + 1]["start"] - words[i]["end"] < 0.3 and not words[i]["raw"].endswith(END_PUNCT):
            j = jump(tr.window(words[i]["end"], "before"), tr.window(words[i + 1]["start"], "after"))
            if j:
                st.append(j[0])
                col.append(j[1])
    if not st:
        return {}
    return {"pitch_st_median": round(float(np.median(st)), 2), "pitch_st_p90": round(float(np.percentile(st, 90)), 2),
            "colour_median": round(float(np.median(col)), 2), "colour_p90": round(float(np.percentile(col, 90)), 2),
            "n": len(st)}


# ----------------------------------------------------------------------------------------------
# step 1: overlap words and splice-point search
# ----------------------------------------------------------------------------------------------
def overlap_words(words, action, slot, text, taken: set, max_n=2) -> tuple[list[int], list[int]]:
    """Kept words right before / after the insert that the clone will also say (same sentence only)."""
    left = []
    j = slot - 1
    while j >= 0 and action[j] == "del":
        j -= 1
    while j >= 0 and action[j] == "keep" and j not in taken and len(left) < max_n:
        if left and words[j]["raw"].endswith(END_PUNCT):
            break
        left.insert(0, j)
        if j - 1 >= 0 and words[j - 1]["raw"].endswith(END_PUNCT):
            break
        j -= 1
        if j >= 0 and action[j] != "keep":
            break
    if left and words[left[-1]]["raw"].endswith(END_PUNCT):
        left = []  # the new words start a new sentence: nothing to blend into
    right = []
    if not text.rstrip().endswith(END_PUNCT):
        j = slot
        while j < len(words) and action[j] == "del":
            j += 1
        while j < len(words) and action[j] == "keep" and j not in taken and len(right) < max_n:
            right.append(j)
            if words[j]["raw"].endswith((".", ",", "?", "!", ";", ":")):
                break
            j += 1
    return left, right


def _gen_bounds(G, i_from, i_to):
    """Start/end time in the generated take of generated words i_from..i_to (inclusive)."""
    s = G[i_from]["start"] - 0.03 if i_from == 0 else (G[i_from - 1]["end"] + G[i_from]["start"]) / 2
    e = G[i_to]["end"] + 0.03 if i_to == len(G) - 1 else (G[i_to]["end"] + G[i_to + 1]["start"]) / 2
    return max(0.0, s), e


def choose_seams(take: np.ndarray, sr: int, G: list[dict], orig_track: Track, words, left, right, n_new,
                 prev_kept: int | None, next_kept_after: int | None):
    """Try every left seam k (clone starts at left[k]) and right seam j (clone ends before right[j]);
    return the best (score, k, j, start_s, end_s, details)."""
    L, R = len(left), len(right)
    gt = Track(take, sr)
    best = None
    for k in range(L + 1):
        # her audio before the seam ends at the word before left[k] (or at left[-1] when k == L)
        if k < L:
            before_idx = left[k - 1] if k > 0 else prev_kept
        else:
            before_idx = left[-1] if L else prev_kept
        for j in range(R + 1):
            after_idx = right[j] if j < R else next_kept_after
            gs, ge = _gen_bounds(G, k, L + n_new + j - 1)
            sl = jump(orig_track.window(words[before_idx]["end"], "before"), gt.window(gs, "after")) if before_idx is not None else (0.0, 0.0)
            sr_ = jump(gt.window(ge, "before"), orig_track.window(words[after_idx]["start"], "after")) if after_idx is not None else (0.0, 0.0)
            sl = sl or (3.0, 3.0)
            sr_ = sr_ or (3.0, 3.0)
            score = sl[0] + 2 * sl[1] + sr_[0] + 2 * sr_[1] + 0.15 * ((L - k) + j)  # small cost per real word replaced
            if best is None or score < best[0]:
                best = (score, k, j, gs, ge, {"left_seam": {"pitch_st": round(sl[0], 2), "colour": round(sl[1], 2)},
                                              "right_seam": {"pitch_st": round(sr_[0], 2), "colour": round(sr_[1], 2)}})
    return best


# ----------------------------------------------------------------------------------------------
# step 2: pitch ramp + rhythm
# ----------------------------------------------------------------------------------------------
def syllables(text: str) -> int:
    return sum(max(1, len(re.findall(r"[aeiouy]+", w.lower()))) for w in text.split())


def reshape(y: np.ndarray, sr: int, f0_start: float | None, f0_end: float | None, stretch: float,
            max_st=4.0) -> tuple[np.ndarray, dict]:
    """Ramp the pitch so the clip starts at f0_start and ends at f0_end (each change capped at max_st
    semitones), and time-stretch by `stretch`, with Praat's overlap-add (PSOLA) resynthesis."""
    import parselmouth
    from parselmouth.praat import call
    tr = Track(y, sr)
    a, b = tr.window(0.0, "after", search=0.4), tr.window(len(y) / sr, "before", search=0.4)
    info = {"stretch": round(stretch, 3)}
    snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=sr)
    manip = call(snd, "To Manipulation", 0.01, 65, 450)
    dur = len(y) / sr
    if a and b and (f0_start or f0_end):
        def fac(target, own):
            if not target:
                return 1.0
            st = float(np.clip(12 * np.log2(target / own), -max_st, max_st))
            return 2 ** (st / 12)
        f_s, f_e = fac(f0_start, a[0]), fac(f0_end, b[0])
        info.update({"pitch_shift_start_st": round(12 * np.log2(f_s), 2), "pitch_shift_end_st": round(12 * np.log2(f_e), 2)})
        pt = call(manip, "Extract pitch tier")
        npts = call(pt, "Get number of points")
        new = call("Create PitchTier", "shaped", 0, dur)
        for i in range(1, npts + 1):
            t = call(pt, "Get time from index", i)
            f = call(pt, "Get value at index", i)
            w = min(1.0, max(0.0, t / dur))
            call(new, "Add point", t, f * (f_s * (1 - w) + f_e * w))
        call([new, manip], "Replace pitch tier")
    if abs(stretch - 1) > 0.02:
        dt = call("Create DurationTier", "rate", 0, dur)
        call(dt, "Add point", 0, stretch)
        call([dt, manip], "Replace duration tier")
    out = call(manip, "Get resynthesis (overlap-add)")
    return np.asarray(out.values[0], np.float32), info


# ----------------------------------------------------------------------------------------------
# step 3: tone colour (spectral envelope)
# ----------------------------------------------------------------------------------------------
NFFT_C, HOP_C = 2048, 256


def _envelope(x: np.ndarray, sr: int, bands: int, speech_only=True) -> np.ndarray | None:
    """Smoothed log spectral envelope (dB per mel band) of the louder (speech) frames of x."""
    import librosa
    if len(x) < NFFT_C:
        x = np.pad(x, (0, NFFT_C - len(x)))
    S = np.abs(librosa.stft(x, n_fft=NFFT_C, hop_length=HOP_C)) ** 2
    e = S.sum(0)
    if speech_only:
        S = S[:, e >= np.percentile(e, 50)]
    if S.shape[1] == 0:
        return None
    M = librosa.filters.mel(sr=sr, n_fft=NFFT_C, n_mels=bands, fmax=min(8000, sr // 2))
    return 10 * np.log10(M @ S.mean(1) + 1e-12)


def _band_gain_to_bins(g_db: np.ndarray, sr: int) -> np.ndarray:
    """Spread a per-mel-band gain (dB) smoothly over STFT bins (bins above 8 kHz keep the top band's gain)."""
    import librosa
    M = librosa.filters.mel(sr=sr, n_fft=NFFT_C, n_mels=len(g_db), fmax=min(8000, sr // 2))
    w = M.sum(0)
    out = np.where(w > 0, (M.T @ g_db) / np.maximum(w, 1e-12), np.nan)
    idx = np.where(~np.isnan(out))[0]
    out = np.interp(np.arange(len(out)), idx, out[idx])  # fill bins outside the mel range
    return out


def tone_match(y: np.ndarray, sr: int, her_ref: np.ndarray, clone_ref: np.ndarray,
               her_before: np.ndarray | None, her_after: np.ndarray | None, ramp_s=0.03) -> tuple[np.ndarray, dict]:
    """(a) Static EQ: make the clone's long-term colour equal hers, measured on the SAME words spoken by
    both (her overlap words vs the clone's version of them), smoothed over 24 bands, max +/-9 dB.
    (b) Seam blend: over the first and last 30 ms, pull the clone's broad envelope (8 bands, max +/-6 dB)
    toward the 40 ms of her speech right across each seam, fading back to (a) by 30 ms."""
    import librosa
    info = {}
    Y = librosa.stft(y, n_fft=NFFT_C, hop_length=HOP_C)
    nfr = Y.shape[1]
    gain_db = np.zeros((Y.shape[0], nfr))
    eh, ec = _envelope(her_ref, sr, 24), _envelope(clone_ref, sr, 24)
    if eh is not None and ec is not None:
        g = np.clip(eh - ec - np.mean(eh - ec), -9, 9)  # colour only: overall level is set later
        gain_db += _band_gain_to_bins(g, sr)[:, None]
        info["static_eq_db_range"] = [round(float(g.min()), 1), round(float(g.max()), 1)]
    ramp = max(1, int(ramp_s * sr / HOP_C))
    y_eq_env = lambda seg: _envelope(seg, sr, 8)  # noqa: E731
    for side, her in (("start", her_before), ("end", her_after)):
        if her is None or len(her) < int(0.02 * sr):
            continue
        n40 = int(0.04 * sr)
        clip_part = y[:n40] if side == "start" else y[-n40:]
        a, b = _envelope(her, sr, 8), y_eq_env(clip_part)
        if a is None or b is None:
            continue
        static8 = _envelope(her_ref, sr, 8) - _envelope(clone_ref, sr, 8) if eh is not None else 0
        r = np.clip((a - b) - static8 - np.mean((a - b) - static8), -6, 6)
        rb = _band_gain_to_bins(r, sr)[:, None]
        w = np.linspace(1, 0, ramp)[None, :]
        if side == "start":
            gain_db[:, :ramp] += rb * w
        else:
            gain_db[:, -ramp:] += rb * w[:, ::-1]
        info[f"seam_blend_{side}_db_range"] = [round(float(r.min()), 1), round(float(r.max()), 1)]
    out = librosa.istft(Y * 10 ** (gain_db / 20), hop_length=HOP_C, length=len(y)).astype(np.float32)
    return out, info
