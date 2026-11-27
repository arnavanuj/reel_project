#!/usr/bin/env python3
"""
Build a synthetic "speech" with known fillers and pauses, plus its exact word timestamps,
so analyze.py can be checked without Whisper:

  python tests/make_test_clip.py tests/clip.wav          (needs espeak-ng on PATH)
  python analyze.py tests/clip.wav --words-json tests/clip.words.json --edit

Robot voice, so pitch/loudness numbers are meaningless here. It only checks pace, pauses,
filler detection and the cutting logic.
"""
import json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np, soundfile as sf, librosa

SR = 16000
# (text, gap after in seconds). "um"/"uh" are the fillers we expect to be cut.
SCRIPT = [
    ("good", .12), ("morning", .12), ("everyone", .5), ("um", .25), ("today", .12), ("I", .1), ("want", .1),
    ("to", .1), ("talk", .1), ("about", .1), ("why", .1), ("sleep", .1), ("matters", 2.2),
    ("uh", .3), ("most", .1), ("of", .1), ("us", .1), ("like", .1), ("sleep", .1), ("less", .1), ("than", .1),
    ("we", .1), ("should", .6), ("and", .1), ("um", .3), ("that", .1), ("costs", .1), ("us", .1),
    ("focus", .1), ("and", .1), ("mood", 1.8), ("so", .2), ("tonight", .1), ("try", .1), ("going", .1),
    ("to", .1), ("bed", .1), ("thirty", .1), ("minutes", .1), ("earlier", .1),
]


def say(word, tmp):
    p = Path(tmp) / "w.wav"
    subprocess.run(["espeak-ng", "-s", "175", "-w", str(p), word], check=True)
    y, sr = sf.read(p, dtype="float32")
    y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    y, _ = librosa.effects.trim(y, top_db=35)
    return y


def main(out):
    out = Path(out)
    parts, words, t = [np.zeros(int(.8 * SR), np.float32)], [], .8
    with tempfile.TemporaryDirectory() as tmp:
        for w, gap in SCRIPT:
            y = say(w, tmp)
            words.append({"word": w, "start": round(t, 3), "end": round(t + len(y) / SR, 3)})
            parts += [y, np.zeros(int(gap * SR), np.float32)]
            t += len(y) / SR + gap
    parts.append(np.zeros(int(1.0 * SR), np.float32))
    audio = np.concatenate(parts)
    audio += np.random.default_rng(0).normal(0, 0.002, len(audio)).astype(np.float32)  # room noise
    sf.write(out, audio * 0.5, SR)
    out.with_suffix(".words.json").write_text(json.dumps(words, indent=1))
    print(f"wrote {out} ({len(audio)/SR:.1f}s) and {out.with_suffix('.words.json')}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "tests/clip.wav")
