#!/usr/bin/env python3
"""
Feature 1, step 2: turn broken / rambling speech into complete sentences in the speaker's own voice.

  python complete_speech.py clip.wav --plan plan.json            # render an approved edit plan
  python complete_speech.py clip.wav                              # transcribe only -> <out>/words.json

The edit plan is a word-level list of changes against <out>/words.json (indices shown as [i]):
  {
    "delete":  [[0, 0], [19, 29]],                         # inclusive word-index ranges to cut
    "replace": [{"from": 63, "to": 66, "text": "the election in the lower house."}],
    "insert":  [{"before": 40, "text": "really"}]          # optional, new words with no word removed
  }
Rules the plan should follow (whoever writes it: for now Claude, later a small on-device LLM):
  * prefer cutting (restarts, fillers, abandoned fragments): cut audio is 100 % her real voice
  * add the fewest words that make a sentence complete; never add facts or opinions she didn't say
  * if the intent of a fragment is unclear, delete it rather than guess
  * if several small additions sit close together, replace the whole phrase so it is voiced in one go

Every cut lands at the quietest 30 ms between word middles, joins get a pause matched to the punctuation
(her own word gap / comma / full stop), and all new audio is cloned with F5-TTS from her own speech just
before the edit, loudness-matched, with her background laid under it (functions shared with insert_word.py).
All state is in files in --out-dir, so it can be rerun in a fresh session.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze  # noqa: E402
import insert_word as iw  # noqa: E402

SR16 = 16000


def words_overlap(heard: str, want: str) -> float:
    h = [analyze.normalize(t) for t in heard.split()]
    w = [analyze.normalize(t) for t in want.split()]
    w = [x for x in w if x]
    return sum(1 for x in w if x in h) / max(1, len(w))


def gap_after(raw: str, gap: float) -> float:
    if raw.endswith((".", "?", "!")):
        return 0.45
    if raw.endswith((",", ";", ":")):
        return 0.22
    return gap


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clip")
    ap.add_argument("--plan", help="edit plan JSON (see above)")
    ap.add_argument("--candidates", type=int, default=3)
    ap.add_argument("--no-tone", action="store_true", help="skip step 3 (tone colour match), for A/B checks")
    ap.add_argument("--simple", action="store_true",
                    help="old method: clone only the new words (+ right context), no seam search / pitch ramp")
    ap.add_argument("--whisper-model", default="small.en")
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args(argv)

    import librosa
    import soundfile as sf

    clip = Path(a.clip)
    out = Path(a.out_dir) if a.out_dir else clip.parent / f"{clip.stem}_complete"
    out.mkdir(parents=True, exist_ok=True)
    audio, sr = iw.load_native(str(clip))
    a16 = analyze.load_audio(str(clip))
    speech = analyze.detect_speech(a16)
    words = iw.get_words(str(clip), out, a.whisper_model)
    if not a.plan:
        print(" ".join(f"[{i}]{w['raw']}" for i, w in enumerate(words)))
        return
    plan = json.loads(Path(a.plan).read_text())
    n = len(words)

    # word gap habit, background, loudness reference
    gaps = [words[i + 1]["start"] - words[i]["end"] for i in range(n - 1)]
    gaps = [g for g in gaps if 0 <= g < 0.3]
    gap = float(np.clip(np.median(gaps) if gaps else 0.06, 0.03, 0.12))
    filled_s = 0.0
    if not a.simple:
        import noisefix
        # A: fill the phone's gated / digital-silence gaps with her real background BEFORE any splicing
        audio, _bgs, filled_s, _bg_level = noisefix.fill_gated(audio, sr, speech)
    bg_spec = iw.background_spectrum(audio, sr, speech)

    # ---- turn the plan into a sequence of: ("orig", i0, i1) runs of kept words, ("new", text, slot) ----
    action = ["keep"] * n
    for d0, d1 in plan.get("delete", []):
        for i in range(d0, d1 + 1):
            action[i] = "del"
    new_at: dict[int, list[dict]] = {}
    for r in plan.get("replace", []):
        for i in range(r["from"], r["to"] + 1):
            action[i] = "del"
        new_at.setdefault(r["from"], []).append({"text": r["text"], "slot": r["from"]})
    for ins in plan.get("insert", []):
        new_at.setdefault(ins["before"], []).append({"text": ins["text"], "slot": ins["before"]})

    # ---- seam matching (step 1 + 2): clone a longer phrase, pick splice points, bend pitch ----
    seam_rows = []
    if not a.simple and new_at:
        import align
        import seam
        otrack = seam.Track(audio, sr)
        taken: set = set()
        her_secsyl = None
        for slot in sorted(new_at):
            for it in new_at[slot]:
                left, right = seam.overlap_words(words, action, slot, it["text"], taken)
                prev_kept = next((j for j in range((left[0] if left else slot) - 1, -1, -1) if action[j] == "keep"), None)
                next_after = next((j for j in range((right[-1] + 1) if right else slot, n) if action[j] == "keep"), None)
                gen_words = [words[i]["raw"] for i in left] + it["text"].split() + [words[i]["raw"] for i in right]
                gen_text = " ".join(gen_words)
                n_new = len(it["text"].split())
                sub = out / f"seam_{slot:03d}"
                sub.mkdir(exist_ok=True)
                r0, r1, ref_text = iw.pick_reference(words, left[0] if left else slot)
                ref = audio[int(r0 * sr): int(r1 * sr)]
                sf.write(sub / "reference.wav", ref * (0.89 / (np.max(np.abs(ref)) + 1e-9)), sr)
                cands = iw.generate_candidates(sub / "reference.wav", ref_text, gen_text, a.candidates, sub, 1.0)
                heard = iw.whisper_check(cands, a.whisper_model)
                best = None
                for p, h in zip(cands, heard):
                    y, csr = sf.read(p, dtype="float32")
                    y = y.mean(1) if y.ndim > 1 else y
                    y = librosa.resample(y, orig_sr=csr, target_sr=sr) if csr != sr else y
                    G = align.align_text(librosa.resample(y, orig_sr=sr, target_sr=SR16), gen_text)
                    if len(G) != len(gen_words):
                        continue
                    ov = words_overlap(h, gen_text)
                    res = seam.choose_seams(y, sr, G, otrack, words, left, right, n_new, prev_kept, next_after)
                    total = res[0] + (1 - ov) * 100
                    if best is None or total < best[0]:
                        best = (total, y, G, res, p.name, h, ov)
                if best is None:
                    continue  # no usable take: fall back to the simple method for this item
                _, y, G, (score, k, j, gs, ge, det), name, h, ov = best
                L = len(left)
                before_idx = (left[k - 1] if k > 0 else prev_kept) if k < L else (left[-1] if L else prev_kept)
                after_idx = right[j] if j < len(right) else next_after
                for i in left[k:] + right[:j]:
                    action[i] = "del"
                    taken.add(i)
                span_words = gen_words[k: L + n_new + j]
                seg = iw.trim_word(y[int(gs * sr): int(ge * sr)], sr)
                # step 2: pitch ramp to her pitch on both sides + her local speaking rate
                f0_b = otrack.window(words[before_idx]["end"], "before") if before_idx is not None else None
                f0_a = otrack.window(words[after_idx]["start"], "after") if after_idx is not None else None
                if her_secsyl is None:
                    # her speaking rate from real words only (fillers like a long "uh" would make it look slow)
                    real = [w for w in words if w["text"] not in analyze.FILLERS_SURE and w["end"] - w["start"] < 1.0]
                    her_secsyl = sum(w["end"] - w["start"] for w in real) / max(1, sum(seam.syllables(w["raw"]) for w in real))
                # tempo: compare how long the clone took for HER overlap words with how long she took for
                # the same words (exact local tempo); without overlap words, use her average rate
                ov_idx = [(gi, wi) for gi, wi in enumerate(left)] + [(L + n_new + gi, wi) for gi, wi in enumerate(right)]
                her_d = sum(words[wi]["end"] - words[wi]["start"] for _, wi in ov_idx)
                gen_d = sum(G[gi]["end"] - G[gi]["start"] for gi, _ in ov_idx)
                if her_d > 0.15 and gen_d > 0.1:
                    stretch = float(np.clip(her_d / gen_d, 0.8, 1.25))
                else:
                    g_dur = sum(G[i]["end"] - G[i]["start"] for i in range(k, L + n_new + j))
                    stretch = float(np.clip(her_secsyl / (g_dur / max(1, seam.syllables(" ".join(span_words)))), 0.8, 1.25))
                seg2, info = seam.reshape(seg, sr, f0_b[0] if f0_b else None, f0_a[0] if f0_a else None, stretch)
                # step 3: tone colour. Reference = the same words said by both her and the clone
                ov_all = [(gi, wi) for gi, wi in enumerate(left)] + [(L + n_new + gi, wi) for gi, wi in enumerate(right)]
                if ov_all:
                    her_ref = np.concatenate([audio[int(words[wi]["start"] * sr): int(words[wi]["end"] * sr)] for _, wi in ov_all])
                    clone_ref = np.concatenate([y[int(G[gi]["start"] * sr): int(G[gi]["end"] * sr)] for gi, _ in ov_all])
                else:
                    her_ref = np.concatenate([audio[int(w["start"] * sr): int(w["end"] * sr)] for w in words[max(0, slot - 3): slot + 3]])
                    clone_ref = seg2
                hb = audio[int((words[before_idx]["end"] - 0.06) * sr): int((words[before_idx]["end"] - 0.01) * sr)] if before_idx is not None else None
                ha = audio[int((words[after_idx]["start"] + 0.01) * sr): int((words[after_idx]["start"] + 0.06) * sr)] if after_idx is not None else None
                cb = seam.jump(otrack.window(words[before_idx]["end"], "before"), seam.Track(seg2, sr).window(0, "after")) if before_idx is not None else None
                ca = seam.jump(seam.Track(seg2, sr).window(len(seg2) / sr, "before"), otrack.window(words[after_idx]["start"], "after")) if after_idx is not None else None
                seg2, tinfo = (seg2, {"skipped": True}) if a.no_tone else seam.tone_match(seg2, sr, her_ref, clone_ref, hb, ha)
                tr2 = seam.Track(seg2, sr)
                cb2 = seam.jump(otrack.window(words[before_idx]["end"], "before"), tr2.window(0, "after")) if before_idx is not None else None
                ca2 = seam.jump(tr2.window(len(seg2) / sr, "before"), otrack.window(words[after_idx]["start"], "after")) if after_idx is not None else None
                tinfo["colour_jump_left_before_after"] = [round(cb[1], 2) if cb else None, round(cb2[1], 2) if cb2 else None]
                tinfo["colour_jump_right_before_after"] = [round(ca[1], 2) if ca else None, round(ca2[1], 2) if ca2 else None]
                info["tone"] = tinfo
                info["clone_len_s"] = round(len(seg2) / sr, 3)
                it.update({"audio": seg2, "label_text": " ".join(span_words), "prv": before_idx, "nxt": after_idx,
                           "info": {"generated_text": gen_text, "spoken_by_clone": " ".join(span_words),
                                    "replaced_her_words": [words[i]["raw"] for i in left[k:] + right[:j]],
                                    "chosen": f"{sub.name}/candidates/{name}", "heard": h, "word_match": round(ov, 2),
                                    "predicted_seams_before_reshape": det, "reshape": info, "reference_text": ref_text}})
                seam_rows.append(it["info"])

    seq = []
    i = 0
    while i <= n:
        for item in new_at.get(i, []):
            seq.append(("new", item))
        if i == n:
            break
        if action[i] == "keep":
            j = i
            while j + 1 < n and action[j + 1] == "keep" and not new_at.get(j + 1):
                j += 1
            seq.append(("orig", i, j))
            i = j + 1
        else:
            i += 1

    # ---- render each piece ----
    # Whisper word edges can be 0.2-0.5 s off (worst on low-confidence words like a mumbled "okay"),
    # so every kept piece is re-transcribed on its own; if it starts or ends with a word that should
    # have been cut, its edge moves to the next real silence until it says exactly the kept words.
    from faster_whisper import WhisperModel
    wm = WhisperModel(a.whisper_model, device="cpu", compute_type="int8")
    hop, win = int(0.01 * SR16), int(0.03 * SR16)
    env = np.array([np.sqrt(np.mean(a16[j: j + win] ** 2)) + 1e-9 for j in range(0, len(a16) - win, hop)])
    env_db = 20 * np.log10(env)
    # candidate cut times: dips at least 10 dB below the loudest point within 150 ms (gaps between words)
    sil = [(k * hop + win // 2) / SR16 for k in range(1, len(env_db) - 1)
           if env_db[k] <= env_db[k - 1] and env_db[k] <= env_db[k + 1]
           and env_db[k] < env_db[max(0, k - 15): k + 16].max() - 10]
    sil = sorted(set(round(t, 2) for t in sil))

    def heard_words(s, e):
        seg = np.concatenate([np.zeros(4000, np.float32), a16[int(s * SR16): int(e * SR16)], np.zeros(4000, np.float32)])
        segs, _ = wm.transcribe(seg, language="en", beam_size=5, condition_on_previous_text=False)
        return [t for t in (analyze.normalize(x) for x in " ".join(z.text for z in segs).split()) if t]

    def orig_piece(i0, i1):
        s = iw.cut_point(a16, words[i0 - 1], words[i0]) if i0 > 0 else max(0.0, words[0]["start"] - 0.3)
        e = iw.cut_point(a16, words[i1], words[i1 + 1]) if i1 + 1 < n else min(len(audio) / sr, words[-1]["end"] + 0.4)
        first, last = words[i0]["text"], words[i1]["text"]
        log = []
        def check(s, e):
            h = heard_words(s, e)
            log.append({"start": round(s, 2), "end": round(e, 2), "heard": " ".join(h)})
            return h

        h = check(s, e)
        if i0 > 0 and h and first in h and h.index(first) > 0:  # extra word(s) at the start
            for t in [t for t in sil if s + 0.03 < t < min(e, s + 1.5)]:
                h2 = check(t, e)
                if h2 and h2[0] == first:
                    s, h = t, h2
                    break
        if i1 + 1 < n and h and last in h and h[::-1].index(last) > 0:  # extra word(s) at the end
            for t in [t for t in sil if max(s, e - 1.5) < t < e - 0.03][::-1]:
                h2 = check(s, t)
                if h2 and h2[-1] == last:
                    e = t
                    break
        return audio[int(s * sr): int(e * sr)], (s, e), log

    report_new = []
    pieces, labels = [], []
    for k, item in enumerate(seq):
        if item[0] == "orig":
            y, span, log = orig_piece(item[1], item[2])
            pieces.append(y)
            labels.append({"kind": "her audio", "words": f"{item[1]}-{item[2]}",
                           "text": " ".join(w["raw"] for w in words[item[1]: item[2] + 1]), "span_s": [round(span[0], 2), round(span[1], 2)], "edge_checks": log,
                           "last_raw": words[item[2]]["raw"]})
            continue
        it = item[1]
        slot = it["slot"]
        if "audio" in it:  # seam-matched above
            nb_db = float(np.mean([iw.speech_rms_db(audio[int(w["start"] * sr): int(w["end"] * sr)], sr)
                                   for w in words[max(0, slot - 3): slot + 3]]))
            y = iw.loudness_ramp(it["audio"], sr,
                                 iw.edge_db(audio, sr, words[it["prv"]] if it["prv"] is not None else None, "end", nb_db),
                                 iw.edge_db(audio, sr, words[it["nxt"]] if it["nxt"] is not None else None, "start", nb_db))
            pieces.append(iw.denoise_word(y, sr))
            labels.append({"kind": "cloned", "text": it["label_text"], **it["info"], "last_raw": it["label_text"]})
            report_new.append(labels[-1])
            continue
        sub = out / f"new_{k:02d}"
        sub.mkdir(exist_ok=True)
        r0, r1, ref_text = iw.pick_reference(words, slot)
        ref = audio[int(r0 * sr): int(r1 * sr)]
        ref_wav = sub / "reference.wav"
        sf.write(ref_wav, ref * (0.89 / (np.max(np.abs(ref)) + 1e-9)), sr)
        nxt = next((j for j in range(slot, n) if action[j] == "keep"), None)
        prv = next((j for j in range(slot - 1, -1, -1) if action[j] == "keep"), None)
        ctx = iw.context_words(words, nxt, it["text"])
        gen_text = f"{it['text']} {ctx}".strip()
        cands = iw.generate_candidates(ref_wav, ref_text, gen_text, a.candidates, sub, 1.0)
        heard = iw.whisper_check(cands, a.whisper_model)
        nb = words[max(0, slot - 3): slot] + words[slot: slot + 3]
        nb_db = float(np.mean([iw.speech_rms_db(audio[int(w["start"] * sr): int(w["end"] * sr)], sr) for w in nb]))
        best = None
        for p, h in zip(cands, heard):
            y, csr = sf.read(p, dtype="float32")
            y = y.mean(1) if y.ndim > 1 else y
            y = librosa.resample(y, orig_sr=csr, target_sr=sr) if csr != sr else y
            y, _al = iw.extract_target(y, sr, it["text"], gen_text)
            ov = words_overlap(h, gen_text)
            want_s = len(it["text"].split()) * float(np.median([w["end"] - w["start"] for w in words]))
            score = (1 - ov) * 100 + abs(np.log((len(y) / sr) / want_s))
            if best is None or score < best[0]:
                best = (score, y, p.name, h, ov)
        _, y, name, h, ov = best
        y = iw.loudness_ramp(y, sr, iw.edge_db(audio, sr, words[prv] if prv is not None else None, "end", nb_db),
                             iw.edge_db(audio, sr, words[nxt] if nxt is not None else None, "start", nb_db))
        y = iw.denoise_word(y, sr)
        pieces.append(y)
        labels.append({"kind": "cloned", "text": it["text"], "chosen": f"{sub.name}/candidates/{name}", "heard": h,
                       "word_match": round(ov, 2), "reference_text": ref_text, "generated_text": gen_text, "last_raw": it["text"]})
        report_new.append(labels[-1])

    # ---- assemble: background bed under cloned parts and under every inserted pause ----
    noise_info = {"phone_silence_filled_s": round(filled_s, 3)}
    if not a.simple:
        # C: one common noise floor for all of her pieces, so the background never steps mid-edit
        her_idx = [k for k, l in enumerate(labels) if l["kind"] == "her audio"]
        lev, target, added = noisefix.level_pieces([pieces[k] for k in her_idx], sr, bg_spec)
        for k, p_ in zip(her_idx, lev):
            pieces[k] = p_
        noise_info["noise_added_to_her_pieces_db"] = added

    def her_side(k, direction):
        rng = range(k - 1, -1, -1) if direction == "left" else range(k + 1, len(pieces))
        return next((pieces[j] for j in rng if labels[j]["kind"] == "her audio"), None)

    def bed_for(k, n_samples, seed, between=False):
        if a.simple:
            return iw.noise_bed(bg_spec, sr, n_samples, seed=seed)
        # B: background fades from the noise measured 200 ms before the seam to 200 ms after it
        left = pieces[k] if between and labels[k]["kind"] == "her audio" else her_side(k, "left")
        right = her_side(k, "right")
        Ls, Rs = noisefix.side_floors(left, right, sr, noisefix.floor_spectrum(audio, sr, q=15))
        return noisefix.bed(Ls, Rs, n_samples, seed=seed)

    parts, part_of = [], []
    for k, (y, lab) in enumerate(zip(pieces, labels)):
        if lab["kind"] == "cloned":
            y = y + bed_for(k, len(y), seed=k)
        parts.append(y)
        part_of.append(k)
        if k + 1 < len(pieces):
            g = gap_after(lab["last_raw"], gap)
            # cut points already sit inside the original gap, so only top up to the target pause
            have = 0.0 if lab["kind"] == "cloned" or labels[k + 1]["kind"] == "cloned" else 0.04
            pause = max(0.0, g - have)
            if pause > 0:
                parts.append(bed_for(k, int(pause * sr), seed=100 + k, between=True))
                part_of.append(None)
    starts: list = []
    edited = iw.xfade_concat(parts, sr, starts=starts)
    # Phone recorders often gate quiet moments to pure digital silence; those holes make the background
    # drop out. Fill every run of exact silence (>= 3 ms) with her background so it stays constant.
    dead = np.abs(edited) < 1e-6
    if dead.any():
        bed = iw.noise_bed(bg_spec, sr, len(edited), seed=999)
        m = dead.astype(np.float32)
        k = int(0.003 * sr)
        runs = np.convolve(m, np.ones(k, np.float32), "same") >= k - 0.5  # inside runs of >= 3 ms
        mask = np.convolve(runs.astype(np.float32), np.hanning(k * 2) / np.hanning(k * 2).sum(), "same")
        edited = edited + bed * np.clip(mask, 0, 1)
    peak = np.max(np.abs(edited))
    if peak > 0.99:
        edited *= 0.99 / peak
    out_name = "clip_completed_simple.wav" if a.simple else ("clip_completed_notone.wav" if a.no_tone else "clip_completed.wav")
    sf.write(out / out_name, edited, sr)

    # ---- measure every seam around cloned audio in the final output, vs her natural word joins ----
    import seam
    import noisefix
    etrack = seam.Track(edited, sr)
    seams = []
    for pi, k in enumerate(part_of):
        if k is None or labels[k]["kind"] != "cloned":
            continue
        t0 = starts[pi] / sr
        t1 = (starts[pi + 1] if pi + 1 < len(starts) else len(edited)) / sr
        for side, t in (("into clone", t0), ("out of clone", t1)):
            jmp = seam.jump(etrack.window(t, "before"), etrack.window(t, "after"))
            nb_, na_ = noisefix.floor_db(edited[max(0, int((t - 0.2) * sr)): int(t * sr)], sr), noisefix.floor_db(edited[int(t * sr): int((t + 0.2) * sr)], sr)
            seams.append({"clone": labels[k]["text"], "seam": side, "at_s": round(t, 2),
                          "pitch_jump_st": round(jmp[0], 2) if jmp else None, "colour_jump": round(jmp[1], 2) if jmp else None,
                          "noise_floor_db_before_after": [round(nb_, 1) if nb_ else None, round(na_, 1) if na_ else None],
                          "noise_jump_db": round(abs(na_ - nb_), 1) if (nb_ and na_) else None})
    natural = seam.natural_jumps(audio, sr, words)
    fl = [noisefix.floor_db(edited[i: i + int(0.2 * sr)], sr) for i in range(0, len(edited) - int(0.2 * sr), int(0.1 * sr))]
    fl = [f for f in fl if f is not None]
    noise_info["noise_floor_200ms_p10_p90_db"] = [round(float(np.percentile(fl, 10)), 1), round(float(np.percentile(fl, 90)), 1)]

    final_text = " ".join(l["text"] for l in labels)
    report = {"clip": str(clip), "plan": plan, "final_text": final_text, "method": "simple" if a.simple else "seam-matched",
              "seams": seams, "her_natural_word_joins": natural, "noise": noise_info, "pieces": labels,
              "cloned_parts": report_new, "length_s": {"original": round(len(audio) / sr, 2), "edited": round(len(edited) / sr, 2)}}
    (out / ("report_simple.json" if a.simple else ("report_notone.json" if a.no_tone else "report.json"))).write_text(json.dumps(report, indent=1))
    print(final_text)
    print(json.dumps({"seams": seams, "her_natural_word_joins": natural, "noise": noise_info}))
    print(f"Wrote {out / out_name}")


if __name__ == "__main__":
    main()
