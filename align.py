"""
Exact word timing with WhisperX forced alignment (wav2vec2), used for every cut.

Whisper's own word timestamps can be 0.2-0.5 s off. WhisperX re-times each word against the sound
itself. The English aligner is loaded from Hugging Face (facebook/wav2vec2-base-960h) rather than
the torchaudio default, so it only needs huggingface.co to be reachable on first run.

  words = transcribe_aligned("clip.wav")            # Whisper text + WhisperX timing
  words = align_text(audio16, "to quickly check")   # time a KNOWN text (e.g. a generated take)
"""
from __future__ import annotations

import numpy as np

SR16 = 16000
ALIGN_MODEL = "facebook/wav2vec2-base-960h"
_cache: dict = {}


class _OneSentence:
    """WhisperX splits each segment into sentences with NLTK punkt data, which must be downloaded
    separately. Our segments are already short, so treat each one as a single sentence instead."""
    @staticmethod
    def span_tokenize(text):
        return [(0, len(text))]


def _aligner():
    if "align" not in _cache:
        import whisperx
        import whisperx.alignment as wa
        wa.nltk_load = lambda *a, **k: _OneSentence()
        _cache["align"] = whisperx.load_align_model(language_code="en", device="cpu", model_name=ALIGN_MODEL)
    return _cache["align"]


def _align(segments: list[dict], audio16: np.ndarray) -> list[dict]:
    import whisperx
    model, meta = _aligner()
    res = whisperx.align(segments, model, meta, audio16.astype(np.float32), "cpu", return_char_alignments=False)
    out = []
    for seg in res["segments"]:
        for w in seg.get("words", []):
            out.append({"raw": w["word"], "start": w.get("start"), "end": w.get("end"), "score": w.get("score")})
    # words the aligner could not place (numbers, symbols) inherit their neighbours' edges
    for i, w in enumerate(out):
        if w["start"] is None:
            prev_end = next((out[j]["end"] for j in range(i - 1, -1, -1) if out[j]["end"] is not None), 0.0)
            nxt = next((out[j]["start"] for j in range(i + 1, len(out)) if out[j]["start"] is not None), prev_end)
            w["start"], w["end"] = prev_end, nxt
    return out


def align_text(audio16: np.ndarray, text: str) -> list[dict]:
    """Force-align a known text to a (short) audio clip."""
    return _align([{"text": text, "start": 0.0, "end": len(audio16) / SR16}], audio16)


def realign_words(audio16: np.ndarray, words: list[dict], seg_s: float = 6.0) -> list[dict]:
    """Re-time Whisper's words with WhisperX, keeping Whisper's text (incl. fillers and restarts).
    Words are grouped into ~6 s chunks around Whisper's rough times so alignment stays local."""
    segs, cur = [], []
    for w in words:
        if cur and w["end"] - cur[0]["start"] > seg_s:
            segs.append(cur)
            cur = []
        cur.append(w)
    if cur:
        segs.append(cur)
    dur = len(audio16) / SR16
    # give each chunk a little slack on both sides (Whisper's edges are what we don't trust)
    segments = []
    for k, g in enumerate(segs):
        s = max(0.0, g[0]["start"] - 0.3) if k == 0 else (segs[k - 1][-1]["end"] + g[0]["start"]) / 2
        e = min(dur, g[-1]["end"] + 0.3) if k == len(segs) - 1 else (g[-1]["end"] + segs[k + 1][0]["start"]) / 2
        segments.append({"text": " ".join(w["raw"] for w in g), "start": s, "end": e})
    aligned = _align(segments, audio16)
    if len(aligned) != len(words):  # tokenisation mismatch: keep Whisper's times rather than guess
        return words
    out = []
    for w, a in zip(words, aligned):
        out.append({**w, "start": round(float(a["start"]), 3), "end": round(float(a["end"]), 3),
                    "whisper_start": w["start"], "whisper_end": w["end"],
                    "align_score": round(float(a["score"]), 3) if a["score"] is not None else None})
    return out
