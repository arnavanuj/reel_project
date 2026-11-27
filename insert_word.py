#!/usr/bin/env python3
"""
Feature 1 test: insert ONE spoken word into a ~30 s clip, in the speaker's own (cloned) voice,
and measure how audible the join is.

  python insert_word.py my_clip.wav --word really --before important
  python insert_word.py my_clip.wav --word really --after is --occurrence 2
  python insert_word.py my_clip.wav --word really --before important --candidates 5

CONSENT: only run this on a recording of YOUR OWN voice.

Pipeline
  1. Load clip (wav/mp3/m4a) at its own sample rate, plus a 16 kHz copy for analysis.
  2. Silero VAD + Whisper word timestamps (faster-whisper, reused from analyze.py). Cached to
     <out>/words.json so reruns skip Whisper.
  3. Edit point = lowest-energy 10 ms frame between the two neighbouring words.
  4. Voice reference = up to ~8 s of her speech ENDING at the edit point (whole words), with its
     transcript. F5-TTS continues from the reference, so the new word inherits her pitch/pace there.
  5. Generate N candidates (different seeds). Keep the ones Whisper hears as the right word, then
     pick the one whose loudness/pitch/duration best fits the neighbours.
  6. Splice: trim, loudness-match to neighbouring words, remove the clone's own background and lay a steady copy of HER background
     under the whole inserted stretch (same level and tone as the rest of the clip), short
     equal-power crossfades, natural gap length taken from her own median word gap.
  7. Score the joins (spectral jump vs her normal word-to-word jumps, loudness and pitch deltas).

Stateless by design: every step writes a file in --out-dir (words.json, edit.json, candidates/,
clip_inserted.wav, join_*.wav, report.json). Nothing depends on a previous process still running,
so it works the same in a fresh cloud session or Google Colab (point --out-dir at Google Drive).

Models: F5-TTS (code MIT; the public pretrained weights are CC-BY-NC because of their training
data -> fine for this test, NOT for a commercial app). Whisper (MIT). Silero VAD (MIT).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

SR16 = 16000
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze  # noqa: E402  (load_audio, detect_speech, transcribe, normalize)


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def load_native(path: str) -> tuple[np.ndarray, int]:
    import librosa
    y, sr = librosa.load(path, sr=None, mono=True)
    return y.astype(np.float32), int(sr)


def rms_db(x: np.ndarray) -> float:
    return float(20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9))


def speech_rms_db(x: np.ndarray, sr: int) -> float:
    """RMS of the louder half of 20 ms frames, so silence around a word does not drag it down."""
    n = int(0.02 * sr)
    if len(x) < n:
        return rms_db(x)
    fr = x[: len(x) // n * n].reshape(-1, n)
    e = np.sqrt(np.mean(fr ** 2, axis=1))
    top = np.sort(e)[len(e) // 2:]
    return float(20 * np.log10(np.sqrt(np.mean(top ** 2)) + 1e-9))


def median_f0(x: np.ndarray, sr: int) -> float | None:
    import librosa
    if len(x) < int(0.08 * sr):
        return None
    f0, voiced, _ = librosa.pyin(x, fmin=65, fmax=450, sr=sr, frame_length=1024 if sr <= 24000 else 2048)
    f0 = f0[voiced] if voiced is not None else f0
    f0 = f0[~np.isnan(f0)]
    return float(np.median(f0)) if len(f0) else None


def trim_word(y: np.ndarray, sr: int, top_db=35, pad_s=0.015) -> np.ndarray:
    import librosa
    _, (a, b) = librosa.effects.trim(y, top_db=top_db)
    p = int(pad_s * sr)
    y = y[max(0, a - p): min(len(y), b + p)].copy()
    k = min(int(0.008 * sr), len(y) // 4)  # short fades so the cut edges of the word don't click
    if k:
        r = np.linspace(0, 1, k, dtype=np.float32)
        y[:k] *= r
        y[-k:] *= r[::-1]
    return y


def room_tone(audio: np.ndarray, sr: int, speech: list[tuple[float, float]], seconds: float) -> np.ndarray:
    """Collect her non-speech background (room noise) and loop it to the requested length."""
    n = int(seconds * sr)
    mask = np.ones(len(audio), bool)
    for a, b in speech:
        mask[max(0, int((a - 0.05) * sr)): int((b + 0.05) * sr)] = False
    bg = audio[mask]
    if len(bg) < int(0.2 * sr):  # almost no silence in the clip: use the quietest 10 % of frames
        f = int(0.02 * sr)
        fr = audio[: len(audio) // f * f].reshape(-1, f)
        order = np.argsort(np.sqrt(np.mean(fr ** 2, axis=1)))[: max(1, len(fr) // 10)]
        bg = fr[np.sort(order)].ravel()
    if len(bg) == 0:
        return np.zeros(n, np.float32)
    reps = int(np.ceil(n / len(bg))) + 1
    out = np.tile(bg, reps)[:n].astype(np.float32)
    return out


NFFT, HOP = 1024, 256


def background_spectrum(audio: np.ndarray, sr: int, speech: list[tuple[float, float]]) -> np.ndarray:
    """Median magnitude spectrum of her background (non-speech parts; quietest 10 % of frames as fallback)."""
    import librosa
    S = np.abs(librosa.stft(audio, n_fft=NFFT, hop_length=HOP))
    t = np.arange(S.shape[1]) * HOP / sr
    quiet = np.ones(S.shape[1], bool)
    for a, b in speech:
        quiet &= ~((t > a - 0.08) & (t < b + 0.08))
    if quiet.sum() < 20:  # under ~0.1 s of real silence: fall back to quietest frames
        en = S.sum(0)
        quiet = en <= np.percentile(en, 10)
    return np.median(S[:, quiet], axis=1)


def denoise_word(y: np.ndarray, sr: int) -> np.ndarray:
    """Remove the generated word's own (different) background, so only her background remains after we add it."""
    import librosa
    Y = librosa.stft(y, n_fft=NFFT, hop_length=HOP)
    mag = np.abs(Y)
    en = mag.sum(0)
    n = np.median(mag[:, en <= np.percentile(en, 20)], axis=1, keepdims=True)
    gain = np.sqrt(np.clip(1 - (1.5 * n / (mag + 1e-12)) ** 2, 0.05, 1.0))  # Wiener-style gate, floor -26 dB
    return librosa.istft(Y * gain, hop_length=HOP, length=len(y)).astype(np.float32)


def noise_bed(spec: np.ndarray, sr: int, n: int, seed=0) -> np.ndarray:
    """Steady noise of length n whose spectrum equals her background spectrum."""
    import librosa
    w = np.random.default_rng(seed).standard_normal(n + NFFT).astype(np.float32)
    for _ in range(2):  # shape, measure, correct once
        W = librosa.stft(w, n_fft=NFFT, hop_length=HOP)
        cur = np.median(np.abs(W), axis=1) + 1e-12
        w = librosa.istft(W * (spec / cur)[:, None], hop_length=HOP, length=len(w))
    return w[NFFT // 2: NFFT // 2 + n].astype(np.float32)


def band_levels(x: np.ndarray, sr: int, quiet_only=True) -> list[float]:
    import librosa
    S = np.abs(librosa.stft(x, n_fft=NFFT, hop_length=HOP))
    if quiet_only:
        en = S.sum(0)
        S = S[:, en <= np.percentile(en, 30)]
    f = librosa.fft_frequencies(sr=sr, n_fft=NFFT)
    return [round(float(20 * np.log10(np.median(S[(f >= a) & (f < b)]) + 1e-12)), 1) for a, b in BANDS]


BANDS = [(0, 300), (300, 1000), (1000, 3000), (3000, 5000), (5000, 8000), (8000, 12000)]


def _snap_zero(x: np.ndarray, i: int, sr: int, forward: bool, max_s=0.002) -> int:
    """Nearest rising zero crossing to index i, searching up to 2 ms in one direction."""
    m = int(max_s * sr)
    lo, hi = (i, min(len(x) - 1, i + m)) if forward else (max(1, i - m), i)
    seg = x[lo - 1 if lo > 0 else lo: hi + 1]
    z = np.where((seg[:-1] <= 0) & (seg[1:] > 0))[0]
    if not len(z):
        return i
    z = z + (lo - 1 if lo > 0 else lo) + 1
    return int(z[0] if forward else z[-1])


def xfade_concat(parts: list[np.ndarray], sr: int, fade_s: float | None = None, starts: list | None = None) -> np.ndarray:
    """Join parts with equal-power crossfades.
    Adaptive: 5 ms when the join sits in a pause (quiet on both sides), 25 ms when it lands inside a
    sound, scaled in between. Each edge is first snapped to a rising zero crossing so waveforms meet
    in phase. Pass fade_s to force one fixed length."""
    out = parts[0].astype(np.float32).copy()
    if starts is not None:
        starts.append(0)
    for p in parts[1:]:
        p = p.astype(np.float32)
        if len(out) > 10 and len(p) > 10:
            out = out[: _snap_zero(out, len(out) - 1, sr, forward=False) + 1]
            p = p[_snap_zero(p, 0, sr, forward=True):]
        if fade_s is None:
            w = int(0.02 * sr)
            lvl = max(rms_db(out[-w:]) if len(out) >= w else -120, rms_db(p[:w]) if len(p) >= w else -120)
            ref = rms_db(np.concatenate([out, p]))  # overall level of the material being joined
            frac = float(np.clip((lvl - (ref - 25)) / 20, 0, 1))  # 0 = pause, 1 = loud speech
            fs = 0.005 + 0.020 * frac
        else:
            fs = fade_s
        f = min(int(fs * sr), len(out), len(p))
        if starts is not None:
            starts.append(len(out) - f)  # where this part begins in the output
        if f:
            t = np.linspace(0, np.pi / 2, f, dtype=np.float32)
            out[-f:] = out[-f:] * np.cos(t) + p[:f] * np.sin(t)
        out = np.concatenate([out, p[f:]])
    return out


def logmel(x: np.ndarray, sr: int):
    import librosa
    m = librosa.feature.melspectrogram(y=x, sr=sr, n_fft=512 if sr <= 24000 else 1024,
                                       hop_length=int(0.01 * sr), n_mels=64, fmax=min(8000, sr // 2))
    return np.log(m + 1e-8)


def spectral_jump(audio: np.ndarray, sr: int, t: float) -> float:
    """Mean log-mel distance between the 30 ms before and after time t."""
    m = logmel(audio, sr)
    i = int(t * 100)
    a, b = m[:, max(0, i - 3): i], m[:, i: i + 3]
    if a.shape[1] == 0 or b.shape[1] == 0:
        return float("nan")
    return float(np.linalg.norm(a.mean(1) - b.mean(1)) / np.sqrt(m.shape[0]))


# --------------------------------------------------------------------------------------
# steps
# --------------------------------------------------------------------------------------
def get_words(clip: str, out: Path, whisper_model: str, use_aligner: bool = True) -> list[dict]:
    """Whisper text (fillers kept) re-timed with WhisperX forced alignment. Cached in words.json."""
    cache = out / "words.json"
    words = json.loads(cache.read_text()) if cache.exists() else None
    if words is None:
        ws = analyze.transcribe(clip, whisper_model, "en", keep_fillers=True)
        words = [{"text": w.text, "raw": w.raw, "start": round(w.start, 3), "end": round(w.end, 3),
                  "prob": round(w.prob, 3)} for w in ws]
    if use_aligner and words and "whisper_start" not in words[0]:
        import align
        words = align.realign_words(analyze.load_audio(clip), words)
    cache.write_text(json.dumps(words, indent=1))
    return words


def find_slot(words: list[dict], before: str | None, after: str | None, occurrence: int, index: int | None) -> int:
    """Return i such that the new word goes between words[i-1] and words[i]."""
    if index is not None:
        return index
    target = analyze.normalize(before or after)
    hits = [i for i, w in enumerate(words) if w["text"] == target]
    if len(hits) < occurrence:
        sys.exit(f"'{before or after}' found {len(hits)} time(s) in transcript: "
                 + " ".join(w["text"] for w in words))
    i = hits[occurrence - 1]
    return i if before else i + 1


def cut_point(a16: np.ndarray, prev_w: dict | None, next_w: dict | None) -> float:
    """Quietest 30 ms stretch in the gap between two words.
    With WhisperX-aligned words (they carry 'whisper_start') the edges are trustworthy, so search only
    the gap itself plus 40 ms either side; searching word middles let the cut land inside a long word
    (e.g. at the 'ff' of 'difficult'). Plain Whisper times are looser, so then search middle to middle."""
    aligned = (prev_w or next_w or {}).get("whisper_start") is not None
    if aligned and prev_w and next_w:
        t0, t1 = sorted((prev_w["end"] - 0.04, next_w["start"] + 0.04))
    else:
        t0 = (prev_w["start"] + prev_w["end"]) / 2 if prev_w else 0.0
        t1 = (next_w["start"] + next_w["end"]) / 2 if next_w else len(a16) / SR16
    i0, i1 = max(0, int(t0 * SR16)), min(len(a16), int(t1 * SR16))
    hop, win = int(0.005 * SR16), int(0.03 * SR16)
    seg = a16[i0:i1]
    if len(seg) < win + hop:
        return (t0 + t1) / 2
    e = np.array([np.sum(seg[j: j + win] ** 2) for j in range(0, len(seg) - win, hop)])
    return (i0 + int(np.argmin(e)) * hop + win // 2) / SR16


def pick_reference(words: list[dict], slot: int, max_s=8.0, min_s=3.0) -> tuple[float, float, str]:
    """Whole words ending at the edit point; fall back to words after it if too little before."""
    j = slot - 1
    i = j
    while i > 0 and words[j]["end"] - words[i - 1]["start"] <= max_s:
        i -= 1
    if j >= 0 and words[j]["end"] - words[i]["start"] >= min_s:
        sel = words[i: j + 1]
    else:  # edit point near the start: use the words after it
        k = slot
        while k + 1 < len(words) and words[k + 1]["end"] - words[slot]["start"] <= max_s:
            k += 1
        sel = words[slot: k + 1]
    text = " ".join(w["raw"] for w in sel).strip()
    if text and text[-1] not in ".,!?;:":
        text += ","
    return max(0.0, sel[0]["start"] - 0.05), sel[-1]["end"] + 0.05, text


def context_words(words: list[dict], next_idx: int | None, target_text: str, n: int = 2) -> str:
    """The next 1-2 real words after the insert, so the clone says e.g. 'quickly check' and gives
    'quickly' the rise/fall it has mid-sentence. None at a sentence end."""
    if next_idx is None or target_text.rstrip().endswith((".", "?", "!")) or next_idx >= len(words):
        return ""
    ctx = []
    for w in words[next_idx: next_idx + n]:
        ctx.append(w["raw"])
        if w["raw"].endswith((".", ",", "?", "!", ";", ":")):
            break
    return " ".join(ctx)


def extract_target(y: np.ndarray, sr: int, target_text: str, full_text: str) -> tuple[np.ndarray, list]:
    """Cut the target words out of a take that also says the context words (WhisperX timing)."""
    import librosa
    if full_text.strip() == target_text.strip():
        return trim_word(y, sr), []
    import align
    y16 = librosa.resample(y, orig_sr=sr, target_sr=SR16) if sr != SR16 else y
    al = align.align_text(y16, full_text)
    k = len(target_text.split())
    if len(al) <= k:
        return trim_word(y, sr), al
    s = max(0.0, al[0]["start"] - 0.03)
    e = (al[k - 1]["end"] + al[k]["start"]) / 2 if al[k]["start"] > al[k - 1]["end"] else al[k - 1]["end"]
    return trim_word(y[int(s * sr): int(e * sr)], sr), al


def loudness_ramp(y: np.ndarray, sr: int, start_db: float, end_db: float) -> np.ndarray:
    """Shape the new word's volume: first half matches the word before, second half the word after,
    with a smooth slope between (people get softer or louder across a phrase; a flat word sticks out)."""
    h = len(y) // 2
    if h < int(0.05 * sr):
        return y * 10 ** ((((start_db + end_db) / 2) - speech_rms_db(y, sr)) / 20)
    g0 = start_db - speech_rms_db(y[:h], sr)
    g1 = end_db - speech_rms_db(y[h:], sr)
    g = np.interp(np.arange(len(y)), [0, len(y) * 0.25, len(y) * 0.75, len(y) - 1], [g0, g0, g1, g1])
    return (y * 10 ** (g / 20)).astype(np.float32)


def edge_db(audio: np.ndarray, sr: int, w: dict | None, side: str, fallback: float) -> float:
    """Speech level of the last (side='end') or first (side='start') 150 ms of a word."""
    if not w:
        return fallback
    a, b = w["start"], w["end"]
    a, b = (max(a, b - 0.15), b) if side == "end" else (a, min(b, a + 0.15))
    x = audio[int(a * sr): int(b * sr)]
    return speech_rms_db(x, sr) if len(x) > int(0.02 * sr) else fallback


def generate_candidates(ref_wav: Path, ref_text: str, word: str, n: int, out: Path, speed: float) -> list[Path]:
    import soundfile as sf
    from f5_tts.api import F5TTS
    tts = F5TTS(device="cpu")
    paths = []
    cdir = out / "candidates"
    cdir.mkdir(exist_ok=True)
    key = cdir / "gen_text.txt"
    if not key.exists() or key.read_text() != word:  # unknown or different text: old takes are stale
        for old in cdir.glob("cand_*.wav"):
            old.unlink()
    key.write_text(word)
    for seed in range(n):
        p = cdir / f"cand_{seed}.wav"
        if not p.exists():
            wav, sr, _ = tts.infer(str(ref_wav), ref_text, word, seed=1000 + seed, speed=speed,
                                   nfe_step=32, remove_silence=False, show_info=lambda *a, **k: None)
            wav = np.asarray(wav, np.float32)
            pad = np.zeros(int(0.25 * sr), np.float32)  # padding helps the Whisper check on a single word
            sf.write(p, np.concatenate([pad, wav * (0.89 / (np.max(np.abs(wav)) + 1e-9)), pad]), sr)
        paths.append(p)
    return paths


def whisper_check(paths: list[Path], whisper_model: str) -> list[str]:
    from faster_whisper import WhisperModel
    m = WhisperModel(whisper_model, device="cpu", compute_type="int8")
    heard = []
    for p in paths:
        segs, _ = m.transcribe(str(p), language="en", beam_size=5, condition_on_previous_text=False)
        heard.append(" ".join(s.text for s in segs).strip())
    return heard


# --------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clip")
    ap.add_argument("--word", required=True, help="word (or short phrase) to insert")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--before", help="insert before this existing word")
    g.add_argument("--after", help="insert after this existing word")
    g.add_argument("--index", type=int, help="insert before transcript word number N (0-based)")
    ap.add_argument("--occurrence", type=int, default=1, help="which occurrence of --before/--after word")
    ap.add_argument("--candidates", type=int, default=4)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--whisper-model", default="small.en")
    ap.add_argument("--accent", default="", help="free text, recorded in the report (e.g. 'Indian English')")
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args(argv)

    import librosa
    import soundfile as sf

    clip = Path(a.clip)
    out = Path(a.out_dir) if a.out_dir else clip.parent / f"{clip.stem}_insert"
    out.mkdir(parents=True, exist_ok=True)

    audio, sr = load_native(str(clip))
    a16 = analyze.load_audio(str(clip))
    speech = analyze.detect_speech(a16)
    words = get_words(str(clip), out, a.whisper_model)
    if len(words) < 3:
        sys.exit("Whisper found fewer than 3 words; check the recording.")

    slot = find_slot(words, a.before, a.after, a.occurrence, a.index)
    prev_w = words[slot - 1] if slot > 0 else None
    next_w = words[slot] if slot < len(words) else None
    t_cut = cut_point(a16, prev_w, next_w)

    # her own word-gap habit (median gap between words in the same phrase)
    gaps = [words[i + 1]["start"] - words[i]["end"] for i in range(len(words) - 1)]
    gaps = [g for g in gaps if 0 <= g < 0.3]
    gap = float(np.clip(np.median(gaps) if gaps else 0.06, 0.03, 0.12))

    # reference for the clone
    r0, r1, ref_text = pick_reference(words, slot)
    ref_wav = out / "reference.wav"
    ref = audio[int(r0 * sr): int(r1 * sr)]
    sf.write(ref_wav, ref * (0.89 / (np.max(np.abs(ref)) + 1e-9)), sr)  # quiet phone clips confuse the clone: peak-normalize to -1 dBFS

    edit = {"clip": str(clip), "sample_rate": sr, "word": a.word, "slot": slot,
            "between": [prev_w["raw"] if prev_w else None, next_w["raw"] if next_w else None],
            "cut_at_s": round(t_cut, 3), "reference": {"from_s": round(r0, 2), "to_s": round(r1, 2), "text": ref_text},
            "gap_s": round(gap, 3), "accent": a.accent}
    (out / "edit.json").write_text(json.dumps(edit, indent=1))
    print(f"Inserting '{a.word}' between {edit['between']} at {t_cut:.2f}s; reference {r0:.1f}-{r1:.1f}s: {ref_text!r}")

    # generate + choose
    ctx = context_words(words, slot if next_w else None, a.word)
    gen_text = f"{a.word} {ctx}".strip()
    edit["generated_text"] = gen_text
    (out / "edit.json").write_text(json.dumps(edit, indent=1))
    cands = generate_candidates(ref_wav, ref_text, gen_text, a.candidates, out, a.speed)
    heard = whisper_check(cands, a.whisper_model)
    target = analyze.normalize(a.word.split()[0])

    nb = [w for w in (words[max(0, slot - 2): slot] + words[slot: slot + 2])]
    nb_audio = [audio[int(w["start"] * sr): int(w["end"] * sr)] for w in nb]
    nb_db = float(np.mean([speech_rms_db(x, sr) for x in nb_audio])) if nb_audio else -20.0
    nb_f0s = [f for f in (median_f0(x, sr) for x in nb_audio) if f]
    nb_f0 = float(np.median(nb_f0s)) if nb_f0s else None
    syl = max(1, len(re.findall(r"[aeiouy]+", a.word.lower())))
    sec_per_syl = np.median([(w["end"] - w["start"]) / max(1, len(re.findall(r"[aeiouy]+", w["text"]))) for w in words])

    scored = []
    for p, h in zip(cands, heard):
        y, csr = sf.read(p, dtype="float32")
        if y.ndim > 1:
            y = y.mean(1)
        if csr != sr:
            y = librosa.resample(y, orig_sr=csr, target_sr=sr)
        y, _al = extract_target(y, sr, a.word, gen_text)
        ok = target in [analyze.normalize(t) for t in h.split()]
        f0 = median_f0(y, sr)
        f0_pen = abs(12 * np.log2(f0 / nb_f0)) if (f0 and nb_f0) else 3.0  # semitones
        dur_pen = abs(np.log((len(y) / sr) / (syl * sec_per_syl)))
        score = (0 if ok else 100) + f0_pen + 4 * dur_pen
        scored.append({"file": p.name, "heard": h, "correct": ok, "dur_s": round(len(y) / sr, 3),
                       "f0_hz": round(f0, 1) if f0 else None, "score": round(float(score), 2), "_y": y})
    scored.sort(key=lambda s: s["score"])
    best = scored[0]
    y = best["_y"]

    # loudness match (speech frames), strip the clone's own background, then lay HER background under
    # the whole inserted stretch at the same level and tone as the rest of the clip
    y = loudness_ramp(y, sr, edge_db(audio, sr, prev_w, "end", nb_db), edge_db(audio, sr, next_w, "start", nb_db))
    y = denoise_word(y, sr)
    pad = int(gap * sr)
    seg = np.concatenate([np.zeros(pad, np.float32), y, np.zeros(pad, np.float32)])
    ic = int(t_cut * sr)
    # background right around the edit (quietest 15 % of frames within 2 s), never below her true silence
    import librosa
    near = audio[max(0, ic - 2 * sr): ic + 2 * sr]
    Sn = np.abs(librosa.stft(near, n_fft=NFFT, hop_length=HOP))
    local_spec = np.median(Sn[:, Sn.sum(0) <= np.percentile(Sn.sum(0), 15)], axis=1)
    bg_spec = np.maximum(background_spectrum(audio, sr, speech), local_spec)
    seg = seg + noise_bed(bg_spec, sr, len(seg))

    edited = xfade_concat([audio[:ic], seg, audio[ic:]], sr)
    peak = np.max(np.abs(edited))
    if peak > 0.99:
        edited = edited * (0.99 / peak)
    sf.write(out / "clip_inserted.wav", edited, sr)

    # join snippets for easy listening: 3 s around the edit, before and after
    j0 = max(0, ic - int(1.5 * sr))
    sf.write(out / "join_original.wav", audio[j0: ic + int(1.5 * sr)], sr)
    sf.write(out / "join_edited.wav", edited[j0: ic + len(seg) + int(1.5 * sr)], sr)

    # objective join scores
    fade = int(0.012 * sr)
    t_in = ic / sr
    t_out = (ic + len(seg) - fade) / sr
    normal = [spectral_jump(audio, sr, (words[i]["end"] + words[i + 1]["start"]) / 2)
              for i in range(len(words) - 1) if words[i + 1]["start"] - words[i]["end"] < 0.3]
    normal = [x for x in normal if not np.isnan(x)]
    report = {
        "edit": edit,
        "chosen": {k: v for k, v in best.items() if k != "_y"},
        "all_candidates": [{k: v for k, v in s.items() if k != "_y"} for s in scored],
        "neighbour_loudness_db": round(nb_db, 1),
        "neighbour_f0_hz": round(nb_f0, 1) if nb_f0 else None,
        "pitch_offset_semitones": round(12 * np.log2(best["f0_hz"] / nb_f0), 2) if (best["f0_hz"] and nb_f0) else None,
        "join_spectral_jump": {"into_word": round(spectral_jump(edited, sr, t_in), 3),
                               "out_of_word": round(spectral_jump(edited, sr, t_out), 3),
                               "her_normal_median": round(float(np.median(normal)), 3) if normal else None,
                               "her_normal_p90": round(float(np.percentile(normal, 90)), 3) if normal else None},
        "background_db_by_band": {"bands_hz": [f"{a}-{b}" for a, b in BANDS],
                                   "her_background": band_levels(noise_bed(bg_spec, sr, sr), sr, quiet_only=False),
                                   "inserted_gaps": band_levels(np.concatenate([seg[:pad], seg[-pad:]]), sr, quiet_only=False)},
        "length_s": {"original": round(len(audio) / sr, 2), "edited": round(len(edited) / sr, 2)},
        "files": ["clip_inserted.wav", "join_original.wav", "join_edited.wav", "reference.wav", "candidates/"],
    }
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("chosen", "pitch_offset_semitones", "join_spectral_jump")}, indent=1))
    print(f"\nWrote {out/'clip_inserted.wav'}")


if __name__ == "__main__":
    main()
