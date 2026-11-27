#!/usr/bin/env python3
"""
Throwaway speech-feedback prototype (step 1 of the Voice Reel plan).

  python analyze.py my_speech.wav                 # report only
  python analyze.py my_speech.wav --edit          # report + cleaned audio (fillers cut, long pauses shortened)

Pipeline
  1. Load audio as 16 kHz mono.
  2. Silero VAD (the ONNX copy bundled with faster-whisper, so no PyTorch needed) -> speech / silence.
  3. Whisper via faster-whisper (CTranslate2, int8-quantized) -> words with timestamps.
  4. Plain signal processing -> pace, pauses, fillers, loudness, pitch variation.
  5. Simple rules -> flags. Every threshold marked GUESS is a placeholder until real users rate speeches.
  6. Optional edit: cut fillers, shorten long pauses, normalize volume. Output is still your own voice.

Everything runs offline once the Whisper model has been downloaded the first time.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

SR = 16000

# --------------------------------------------------------------------------------------
# Thresholds. All of these are GUESSES until validated against 10-20 rated speeches.
# --------------------------------------------------------------------------------------
PACE_MIN_WPM = 120          # GUESS (from the plan)
PACE_MAX_WPM = 160          # GUESS (from the plan)
PAUSE_COUNT_S = 0.30        # gaps shorter than this are normal word joins, not pauses. GUESS
LONG_PAUSE_S = 1.50         # GUESS (from the plan)
FILLERS_PER_MIN_MAX = 3.0   # GUESS: more than ~3 fillers/minute gets flagged
MONOTONE_SEMITONES = 2.0    # GUESS: pitch std below this (in semitones) reads as flat
LOUDNESS_STD_MIN_DB = 2.0   # GUESS: loudness that barely moves also reads as flat
QUIET_DBFS = -35.0          # GUESS: average speech level below this is probably too far from the mic
CLIP_FRACTION_MAX = 0.001   # >0.1% clipped samples = recording too hot

# Single-word fillers we are confident about, plus ambiguous ones we report separately.
FILLERS_SURE = {"um", "umm", "uh", "uhh", "uhm", "er", "erm", "ah", "eh", "hmm", "mm", "mhm"}
FILLERS_MAYBE = {"like", "basically", "actually", "literally", "so", "right", "okay"}
FILLER_PHRASES = [("you", "know"), ("i", "mean"), ("kind", "of"), ("sort", "of")]  # reported as "maybe"

# Whisper is trained on cleaned-up transcripts and tends to silently drop "um"/"uh".
# Priming it with a disfluent prompt is a known trick that makes it keep them. Not guaranteed.
DISFLUENT_PROMPT = "Umm, let me think like, hmm... Okay, here's what I'm, like, thinking. Uh, so, um, yeah."


@dataclass
class Word:
    text: str          # normalized: lowercase, no punctuation
    raw: str           # as Whisper wrote it
    start: float
    end: float
    prob: float = 1.0
    filler: str = ""   # "", "sure" or "maybe"


# --------------------------------------------------------------------------------------
# 1. Audio
# --------------------------------------------------------------------------------------
def load_audio(path: str) -> np.ndarray:
    from faster_whisper.audio import decode_audio  # uses PyAV, reads wav/mp3/m4a/ogg/...
    return decode_audio(path, sampling_rate=SR).astype(np.float32)


# --------------------------------------------------------------------------------------
# 2. VAD
# --------------------------------------------------------------------------------------
def detect_speech(audio: np.ndarray) -> list[tuple[float, float]]:
    from faster_whisper.vad import get_speech_timestamps, VadOptions
    opts = VadOptions(threshold=0.5, min_silence_duration_ms=250, speech_pad_ms=60)
    chunks = get_speech_timestamps(audio, opts, sampling_rate=SR)
    return [(c["start"] / SR, c["end"] / SR) for c in chunks]


# --------------------------------------------------------------------------------------
# 3. Transcription
# --------------------------------------------------------------------------------------
def normalize(token: str) -> str:
    return re.sub(r"[^a-z']", "", token.lower())


def transcribe(path: str, model_name: str, language: str | None, keep_fillers: bool) -> list[Word]:
    from faster_whisper import WhisperModel
    model = WhisperModel(model_name, device="cpu", compute_type="int8")
    segments, _info = model.transcribe(
        path,
        language=language,
        word_timestamps=True,
        vad_filter=True,                       # skip silence: faster and fewer hallucinations
        initial_prompt=DISFLUENT_PROMPT if keep_fillers else None,
        condition_on_previous_text=False,
        beam_size=5,
    )
    words: list[Word] = []
    for seg in segments:
        for w in seg.words or []:
            t = normalize(w.word)
            if t:
                words.append(Word(text=t, raw=w.word.strip(), start=float(w.start), end=float(w.end), prob=float(w.probability)))
    return words


def load_words_json(path: str) -> list[Word]:
    """Bypass Whisper with a ready-made word list: [{"word": "hello", "start": 0.1, "end": 0.4}, ...].
    Useful for testing, and for plugging in another recognizer later (e.g. Android ML Kit)."""
    data = json.loads(Path(path).read_text())
    return [Word(text=normalize(d["word"]), raw=d["word"], start=float(d["start"]), end=float(d["end"])) for d in data if normalize(d["word"])]


def tag_fillers(words: list[Word]) -> None:
    for i, w in enumerate(words):
        if w.text in FILLERS_SURE:
            w.filler = "sure"
        elif w.text in FILLERS_MAYBE:
            w.filler = "maybe"
    for i in range(len(words) - 1):
        if (words[i].text, words[i + 1].text) in FILLER_PHRASES and not words[i].filler:
            words[i].filler = words[i + 1].filler = "maybe"


# --------------------------------------------------------------------------------------
# 4. Metrics
# --------------------------------------------------------------------------------------
def frame_db(audio: np.ndarray, frame_s=0.05) -> tuple[np.ndarray, np.ndarray]:
    n = int(frame_s * SR)
    k = len(audio) // n
    frames = audio[: k * n].reshape(k, n)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    times = (np.arange(k) + 0.5) * frame_s
    return 20 * np.log10(rms), times


def in_any(t: np.ndarray, spans: list[tuple[float, float]]) -> np.ndarray:
    mask = np.zeros_like(t, dtype=bool)
    for a, b in spans:
        mask |= (t >= a) & (t < b)
    return mask


def measure(audio: np.ndarray, speech: list[tuple[float, float]], words: list[Word], skip_pitch=False) -> dict:
    dur = len(audio) / SR
    speech_s = sum(b - a for a, b in speech)
    m: dict = {"duration_s": round(dur, 2), "speech_s": round(speech_s, 2)}

    # Pace. "Content" words exclude sure fillers so ums don't inflate the speed.
    content = [w for w in words if w.filler != "sure"]
    if words:
        span = words[-1].end - words[0].start
        m["words"] = len(content)
        m["wpm"] = round(len(content) / span * 60, 1) if span > 0 else 0.0           # includes pauses
        m["articulation_wpm"] = round(len(content) / speech_s * 60, 1) if speech_s else 0.0  # pauses removed
    # Pace over time: 30 s windows, to spot rushing at the end etc.
    m["wpm_by_30s"] = []
    for t0 in np.arange(0, dur, 30.0):
        n = sum(1 for w in content if t0 <= w.start < t0 + 30)
        width = min(30.0, dur - t0)
        if width >= 10:
            m["wpm_by_30s"].append({"from_s": float(t0), "wpm": round(n / width * 60, 1)})

    # Pauses from word gaps (more meaningful than raw VAD silence inside a sentence).
    gaps = [(words[i].end, words[i + 1].start) for i in range(len(words) - 1)]
    pauses = [(a, b) for a, b in gaps if b - a >= PAUSE_COUNT_S]
    lens = [b - a for a, b in pauses]
    m["pauses"] = {
        "count": len(pauses),
        "per_min": round(len(pauses) / dur * 60, 1) if dur else 0,
        "mean_s": round(float(np.mean(lens)), 2) if lens else 0,
        "max_s": round(max(lens), 2) if lens else 0,
        "long": [{"at_s": round(a, 2), "len_s": round(b - a, 2)} for a, b in pauses if b - a > LONG_PAUSE_S],
        "lead_silence_s": round(words[0].start, 2) if words else round(dur, 2),
        "trail_silence_s": round(dur - words[-1].end, 2) if words else 0,
    }

    # Fillers
    sure = [w for w in words if w.filler == "sure"]
    maybe = [w for w in words if w.filler == "maybe"]
    count_by = lambda ws: dict(sorted({t: sum(1 for w in ws if w.text == t) for t in {w.text for w in ws}}.items(), key=lambda kv: -kv[1]))
    m["fillers"] = {
        "sure_count": len(sure),
        "sure_per_min": round(len(sure) / dur * 60, 1) if dur else 0,
        "sure": count_by(sure),
        "maybe_count": len(maybe),
        "maybe": count_by(maybe),
        "where": [{"word": w.raw, "at_s": round(w.start, 2)} for w in sure],
    }

    # Loudness on speech frames only (dBFS, not calibrated LUFS).
    db, times = frame_db(audio)
    sp = in_any(times, speech) & (db > -60)
    if sp.any():
        m["loudness"] = {
            "mean_dbfs": round(float(10 * np.log10(np.mean(10 ** (db[sp] / 10)))), 1),  # power average
            "std_db": round(float(np.std(db[sp])), 1),
            "peak_dbfs": round(float(20 * np.log10(np.max(np.abs(audio)) + 1e-12)), 1),
            "clipped_fraction": round(float(np.mean(np.abs(audio) >= 0.999)), 5),
        }

    # Pitch (pYIN). Variation in semitones so it's comparable across low and high voices.
    if not skip_pitch and speech_s > 1:
        import librosa
        f0, voiced, _ = librosa.pyin(audio, fmin=65, fmax=450, sr=SR, frame_length=1024, hop_length=320)
        f0 = f0[voiced & ~np.isnan(f0)]
        if len(f0) > 20:
            st = 12 * np.log2(f0 / np.median(f0))
            m["pitch"] = {
                "median_hz": round(float(np.median(f0)), 1),
                "std_semitones": round(float(np.std(st)), 2),
                "range_semitones_p5_p95": round(float(np.percentile(st, 95) - np.percentile(st, 5)), 2),
            }
    return m


# --------------------------------------------------------------------------------------
# 5. Rules -> flags
# --------------------------------------------------------------------------------------
def flags(m: dict) -> list[dict]:
    out = []
    def add(level, key, msg): out.append({"level": level, "key": key, "msg": msg})
    wpm = m.get("wpm")
    if wpm is None or m.get("words", 0) == 0:
        add("warn", "no_speech", "No words were recognized.")
        return out
    if wpm < PACE_MIN_WPM:
        add("warn", "slow", f"Pace {wpm:.0f} wpm is below {PACE_MIN_WPM}. Try tightening pauses or picking up speed.")
    elif wpm > PACE_MAX_WPM:
        add("warn", "fast", f"Pace {wpm:.0f} wpm is above {PACE_MAX_WPM}. Slow down and let key points land.")
    else:
        add("ok", "pace", f"Pace {wpm:.0f} wpm is in the {PACE_MIN_WPM}-{PACE_MAX_WPM} range.")
    win = [x["wpm"] for x in m["wpm_by_30s"]]
    if len(win) >= 2 and max(win) - min(win) > 40:
        add("info", "pace_drift", f"Pace swings from {min(win):.0f} to {max(win):.0f} wpm across the talk.")
    lp = m["pauses"]["long"]
    if lp:
        add("warn", "long_pauses", f"{len(lp)} pause(s) over {LONG_PAUSE_S}s (longest {m['pauses']['max_s']}s). Could read as losing your place.")
    f = m["fillers"]
    if f["sure_per_min"] > FILLERS_PER_MIN_MAX:
        top = ", ".join(f'"{k}" x{v}' for k, v in f["sure"].items())
        add("warn", "fillers", f"{f['sure_count']} filler words ({f['sure_per_min']}/min): {top}.")
    elif f["sure_count"]:
        add("ok", "fillers", f"{f['sure_count']} filler word(s), {f['sure_per_min']}/min. Low.")
    if f["maybe_count"] >= 5:
        top = ", ".join(f'"{k}" x{v}' for k, v in list(f["maybe"].items())[:4])
        add("info", "maybe_fillers", f"Possible verbal habits: {top}. Context decides whether these are fillers.")
    L = m.get("loudness")
    if L:
        if L["mean_dbfs"] < QUIET_DBFS:
            add("warn", "quiet", f"Recording is quiet (avg {L['mean_dbfs']} dBFS). Move closer to the mic.")
        if L["clipped_fraction"] > CLIP_FRACTION_MAX:
            add("warn", "clipping", "Audio is clipping. Move the mic back or lower input gain.")
        if L["std_db"] < LOUDNESS_STD_MIN_DB:
            add("info", "flat_volume", f"Volume barely varies (std {L['std_db']} dB). Emphasis can add energy.")
    P = m.get("pitch")
    if P:
        if P["std_semitones"] < MONOTONE_SEMITONES:
            add("warn", "monotone", f"Pitch varies little ({P['std_semitones']} semitones std). May sound monotone.")
        else:
            add("ok", "pitch", f"Pitch variation {P['std_semitones']} semitones std.")
    return out


# --------------------------------------------------------------------------------------
# 6. Edit: cut fillers, shorten long pauses, normalize
# --------------------------------------------------------------------------------------
def plan_cuts(words: list[Word], dur: float, max_pause: float, keep_pause: float, cut_maybe: bool,
              edge_keep: float = 0.3) -> list[tuple[float, float, str]]:
    """Return sorted (start, end, reason) spans to remove.

    Works gap by gap between the words we keep. Inside each gap any fillers go entirely, and
    the silence left is shortened if it is longer than max_pause. The cut is placed so it
    swallows the whole filler: Whisper's word boundaries are only roughly right (+/-0.1 s),
    so cutting from silence to silence is safer than cutting exactly at the filler's edges."""
    is_cut = lambda w: w.filler == "sure" or (cut_maybe and w.filler == "maybe")
    cuts = []
    # Gap boundaries: (prev kept word end, next kept word start, fillers in between)
    gaps, prev_end, pending = [], 0.0, []
    for w in words:
        if is_cut(w):
            pending.append(w)
        else:
            gaps.append((prev_end, w.start, pending, "lead" if not gaps else "mid"))
            prev_end, pending = w.end, []
    gaps.append((prev_end, dur, pending, "trail" if gaps else "only"))

    for a, b, fill, kind in gaps:
        if b <= a:
            continue
        fill_s = sum(max(0.0, f.end - f.start) for f in fill)
        silence = max(0.0, (b - a) - fill_s)
        if kind == "mid":
            target = keep_pause if silence > max_pause else silence
        else:
            target = min(silence, edge_keep)
        if not fill and silence - target < 0.05:
            continue
        # Silence available before the first filler and after the last one.
        before = (fill[0].start - a) if fill else (b - a) / 2
        after = (b - fill[-1].end) if fill else (b - a) / 2
        if kind == "lead":
            left, right = 0.0, min(after, target)
        elif kind == "trail":
            left, right = min(before, target), 0.0
        else:
            left = min(max(before, 0.0), target / 2)
            right = min(max(after, 0.0), target - left)
            left = min(max(before, 0.0), target - right)
        ca, cb = a + left, b - right
        if cb - ca < 0.02:
            continue
        why = [f"filler '{f.raw}'" for f in fill]
        if kind in ("lead", "trail", "only"):
            why.append("trim edge silence")
        elif silence > max_pause:
            why.append(f"pause {silence:.2f}s -> {target:.2f}s")
        cuts.append((ca, cb, " + ".join(why)))
    return sorted(cuts)


def apply_cuts(audio: np.ndarray, cuts: list[tuple[float, float, str]], fade_s=0.012) -> np.ndarray:
    """Splice out the cut spans with short crossfades so joins don't click."""
    keep, t = [], 0
    for a, b, _ in cuts:
        ia, ib = int(a * SR), int(b * SR)
        if ia > t:
            keep.append(audio[t:ia])
        t = max(t, ib)
    keep.append(audio[t:])
    keep = [k for k in keep if len(k)]
    if not keep:
        return audio[:0]
    n = int(fade_s * SR)
    out = keep[0].copy()
    for k in keep[1:]:
        f = min(n, len(out), len(k))
        if f:
            ramp = np.linspace(0, 1, f, dtype=np.float32)
            out[-f:] = out[-f:] * (1 - ramp) + k[:f] * ramp
        out = np.concatenate([out, k[f:]])
    return out


def normalize_loudness(audio: np.ndarray, target_dbfs=-20.0, peak_ceiling_dbfs=-1.0) -> np.ndarray:
    """Simple RMS normalization on louder frames, with a peak ceiling. Not a real limiter/LUFS meter."""
    db, _ = frame_db(audio)
    active = db[db > np.percentile(db, 30)] if len(db) else db
    if not len(active):
        return audio
    level = 10 * np.log10(np.mean(10 ** (active / 10)))
    gain = 10 ** ((target_dbfs - level) / 20)
    peak = np.max(np.abs(audio)) * gain
    ceiling = 10 ** (peak_ceiling_dbfs / 20)
    if peak > ceiling:
        gain *= ceiling / peak
    return (audio * gain).astype(np.float32)


# --------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------
def print_report(path, m, fl, words, cuts=None, out_path=None):
    icon = {"ok": "  ok ", "warn": "  !! ", "info": "  -- "}
    print(f"\n=== {path} ===")
    print(f"Length {m['duration_s']}s, speech {m['speech_s']}s, {m.get('words', 0)} words")
    if "wpm" in m:
        print(f"Pace {m['wpm']} wpm (articulation {m['articulation_wpm']} wpm without pauses)")
    p = m["pauses"]
    print(f"Pauses >= {PAUSE_COUNT_S}s: {p['count']} ({p['per_min']}/min), mean {p['mean_s']}s, longest {p['max_s']}s")
    f = m["fillers"]
    print(f"Fillers: {f['sure_count']} sure {f['sure'] or ''}, {f['maybe_count']} maybe {f['maybe'] or ''}")
    if "loudness" in m:
        L = m["loudness"]; print(f"Loudness: avg {L['mean_dbfs']} dBFS, variation {L['std_db']} dB, peak {L['peak_dbfs']} dBFS")
    if "pitch" in m:
        P = m["pitch"]; print(f"Pitch: median {P['median_hz']} Hz, variation {P['std_semitones']} semitones std")
    print("\nFeedback (thresholds are guesses):")
    for x in fl:
        print(icon[x["level"]] + x["msg"])
    print("\nTranscript ([] = filler, {} = maybe filler, | = pause >= %.1fs):" % LONG_PAUSE_S)
    line = []
    for i, w in enumerate(words):
        if i and w.start - words[i - 1].end > LONG_PAUSE_S:
            line.append("|")
        line.append(f"[{w.raw}]" if w.filler == "sure" else f"{{{w.raw}}}" if w.filler == "maybe" else w.raw)
    print("  " + " ".join(line))
    if cuts is not None:
        removed = sum(b - a for a, b, _ in cuts)
        print(f"\nEdit: {len(cuts)} cuts, {removed:.1f}s removed -> {out_path}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Speech feedback prototype")
    ap.add_argument("audio")
    ap.add_argument("--model", default="base.en", help="tiny.en | base.en | small.en | small (multilingual) ... (default base.en)")
    ap.add_argument("--language", default=None, help="e.g. en. Leave empty with .en models")
    ap.add_argument("--words-json", help="skip Whisper and use this word list instead")
    ap.add_argument("--no-filler-prompt", action="store_true", help="don't prime Whisper to keep um/uh")
    ap.add_argument("--no-pitch", action="store_true", help="skip pitch analysis (it is the slowest step)")
    ap.add_argument("--edit", action="store_true", help="write a cleaned-up copy of the audio")
    ap.add_argument("--cut-maybe", action="store_true", help="also cut ambiguous fillers like 'like', 'you know' (risky)")
    ap.add_argument("--max-pause", type=float, default=1.0, help="pauses longer than this get shortened (s)")
    ap.add_argument("--keep-pause", type=float, default=0.6, help="...down to this length (s)")
    ap.add_argument("--out", help="edited audio path (default <name>_edited.wav)")
    ap.add_argument("--json", help="also write the full report as JSON here")
    a = ap.parse_args(argv)

    audio = load_audio(a.audio)
    speech = detect_speech(audio)
    words = load_words_json(a.words_json) if a.words_json else transcribe(a.audio, a.model, a.language, not a.no_filler_prompt)
    tag_fillers(words)
    m = measure(audio, speech, words, skip_pitch=a.no_pitch)
    fl = flags(m)

    cuts = out_path = None
    if a.edit:
        import soundfile as sf
        cuts = plan_cuts(words, len(audio) / SR, a.max_pause, a.keep_pause, a.cut_maybe)
        edited = normalize_loudness(apply_cuts(audio, cuts))
        out_path = a.out or str(Path(a.audio).with_name(Path(a.audio).stem + "_edited.wav"))
        sf.write(out_path, edited, SR)

    print_report(a.audio, m, fl, words, cuts, out_path)
    if a.json:
        Path(a.json).write_text(json.dumps({
            "metrics": m, "flags": fl, "vad_speech": speech,
            "words": [asdict(w) for w in words],
            "cuts": [{"start": a_, "end": b_, "reason": r} for a_, b_, r in (cuts or [])],
        }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
