"""
Voice Edit demo backend on Modal.

  modal deploy webdemo/modal_app.py        (run from the speech-prototype/ folder)

Two pieces:
  * Pipeline (L4 GPU, scales to zero): Whisper + WhisperX timing, an LLM edit planner, F5-TTS cloning
    and the existing complete_speech.py renderer. Models are baked into the image, loaded once per
    container start.
  * api (small CPU web endpoint): checks the demo key, enforces the daily limits in a modal.Dict,
    then calls the GPU. The GPU never starts for a request that is over the limit.

Nothing is stored: audio arrives in the request body, is processed in a temp folder that is deleted
before the response is sent, and only the per-day request counters (hashed visitor ids) are kept.
"""
from __future__ import annotations

import os
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
PROTO = HERE.parent  # speech-prototype/

APP_NAME = "voice-edit-demo"
PLANNER_MODEL = os.environ.get("PLANNER_MODEL", "Qwen/Qwen3-8B")
WHISPER_MODEL = "small.en"
PER_VISITOR = int(os.environ.get("DAILY_PER_VISITOR", "3"))
TOTAL_PER_DAY = int(os.environ.get("DAILY_TOTAL", "20"))
MAX_SECONDS = 35  # 30 s product limit plus a little slack for the recorder

app = modal.App(APP_NAME)
secret = modal.Secret.from_name("voice-edit-demo")  # DEMO_KEY (shared with the Space)
limits = modal.Dict.from_name("voice-edit-limits", create_if_missing=True)

PY = "3.13"
SITE = f"/usr/local/lib/python{PY}/site-packages"


def _download_models():
    """Runs once at image build time, so cold starts don't download anything."""
    from huggingface_hub import snapshot_download
    snapshot_download(PLANNER_MODEL, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])
    snapshot_download("facebook/wav2vec2-base-960h")
    snapshot_download(f"Systran/faster-whisper-{WHISPER_MODEL}")
    from f5_tts.api import F5TTS
    F5TTS(device="cpu")  # pulls F5-TTS + Vocos weights


gpu_image = (
    modal.Image.debian_slim(python_version=PY)
    .apt_install("ffmpeg", "git")
    .pip_install_from_requirements(str(PROTO / "requirements.txt"))
    .pip_install("transformers>=4.51", "accelerate", "fastapi[standard]")
    .env({"LD_LIBRARY_PATH": f"{SITE}/nvidia/cudnn/lib:{SITE}/nvidia/cublas/lib",
          "HF_HUB_DISABLE_TELEMETRY": "1", "PLANNER_MODEL": PLANNER_MODEL})
    .run_function(_download_models)
    .add_local_dir(str(PROTO), "/root/sp", ignore=["clips", "tests", "**/__pycache__", "venv", "**/*.wav", "**/*.m4a", "**/*.png", "webdemo/page"])
)

web_image = modal.Image.debian_slim(python_version=PY).pip_install("fastapi[standard]")


def _patch_for_gpu():
    """The prototype scripts create their models on CPU each call. On the GPU box, hand them one
    cached CUDA instance of each instead (no change to the scripts themselves)."""
    import faster_whisper
    import whisperx
    import f5_tts.api

    cache: dict = {}
    RealWhisper = faster_whisper.WhisperModel

    def whisper_factory(name, device="cpu", compute_type="int8", **kw):
        if name not in cache:
            try:
                cache[name] = RealWhisper(name, device="cuda", compute_type="float16")
            except Exception as e:  # missing CUDA libs: fall back to CPU rather than fail the request
                print("faster-whisper on CUDA failed, using CPU:", e)
                cache[name] = RealWhisper(name, device="cpu", compute_type="int8")
        return cache[name]

    faster_whisper.WhisperModel = whisper_factory

    tts = f5_tts.api.F5TTS(device="cuda")
    f5_tts.api.F5TTS = lambda *a, **k: tts

    real_load, real_align = whisperx.load_align_model, whisperx.align
    whisperx.load_align_model = lambda *a, **k: real_load(*a, **{**k, "device": "cuda"})
    whisperx.align = lambda seg, model, meta, audio, device, **k: real_align(seg, model, meta, audio, "cuda", **k)


@app.cls(gpu="L4", image=gpu_image, timeout=300, scaledown_window=60, max_containers=1, memory=16384)
class Pipeline:
    @modal.enter()
    def load(self):
        import sys
        import time
        t0 = time.time()
        sys.path.insert(0, "/root/sp")
        sys.path.insert(0, "/root/sp/webdemo")
        _patch_for_gpu()
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(PLANNER_MODEL)
        self.llm = AutoModelForCausalLM.from_pretrained(PLANNER_MODEL, torch_dtype=torch.bfloat16, device_map="cuda")
        import align
        align._aligner()  # load WhisperX aligner now
        import faster_whisper
        faster_whisper.WhisperModel(WHISPER_MODEL)
        self.load_s = round(time.time() - t0, 1)
        self.cold = True
        print(f"models loaded in {self.load_s}s")

    def _generate(self, msgs, sample=False, max_new_tokens=500):
        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                           enable_thinking=False).to("cuda")  # Qwen3: answer directly
        kw = {"do_sample": True, "temperature": 0.3, "top_p": 0.9} if sample else {"do_sample": False}
        out = self.llm.generate(ids, max_new_tokens=max_new_tokens, **kw)
        return self.tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()

    def _llm_plan(self, words):
        """Text-first: the LLM writes the cleaned transcript, the plan is the word diff against the
        original. A plan that cuts inside sentences or adds too much is rejected and retried once;
        if both tries fail, only fillers and repeated words are cut (always safe)."""
        import planner
        msgs = planner.build_text_messages(words)
        log = []
        for attempt in range(2):
            text = self._generate(msgs, sample=attempt > 0)
            plan = planner.sanitize(planner.plan_from_text(words, text), words)
            why = planner.check_plan(words, plan)
            log.append({"text": text, "rejected": why})
            if why is None:
                return plan, log
        return planner.filler_only_plan(words), log

    def _prepare(self, audio_bytes: bytes, tmp: Path) -> Path:
        import subprocess
        src = tmp / "input"
        src.write_bytes(audio_bytes)
        clip = tmp / "clip.wav"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(src), "-ac", "1", "-ar", "44100", str(clip)], check=True)
        src.unlink()
        return clip

    @modal.method()
    def run(self, audio_bytes: bytes, mode: str = "clean", words: list | None = None, corrected: str = "", slim: bool = False) -> dict:
        """mode: 'clean' (LLM plan), 'correct' (plan from the user's text), 'transcribe' (dictation)."""
        import base64
        import json
        import shutil
        import tempfile
        import time

        import soundfile as sf

        import analyze
        import complete_speech
        import insert_word as iw
        import planner

        t0 = time.time()
        cold, self.cold = self.cold, False
        tmp = Path(tempfile.mkdtemp())
        try:
            clip = self._prepare(audio_bytes, tmp)
            dur = sf.info(str(clip)).duration
            if dur > MAX_SECONDS:
                return {"error": f"The recording is {dur:.0f} seconds. Please keep it to 30 seconds."}
            if mode == "transcribe":
                ws = analyze.transcribe(str(clip), WHISPER_MODEL, "en", keep_fillers=False)
                return {"text": " ".join(w.raw for w in ws), "timing": {"total_s": round(time.time() - t0, 1), "cold_start": cold}}

            out = tmp / "out"
            out.mkdir()
            if words:  # the browser sends back the transcript from the first Clean, so Whisper is skipped
                (out / "words.json").write_text(json.dumps(words))
            words = iw.get_words(str(clip), out, WHISPER_MODEL)
            if len(words) < 3:
                return {"error": "I couldn't hear enough speech in that recording. Please try again a little closer to the mic."}
            t_words = time.time() - t0

            raw_llm = ""
            if mode == "correct":
                plan = planner.sanitize(planner.plan_from_text(words, corrected), words)
            else:
                plan, raw_llm = self._llm_plan(words)
            t_plan = time.time() - t0 - t_words
            if mode == "plan":  # internal test mode: plan only, no audio
                return {"plan": plan, "planner_log": raw_llm, "changes": planner.describe(words, plan),
                        "final": " ".join(("[%s]" % p["text"]) if p["added"] else p["text"] for p in planner.final_words(words, plan)),
                        "timing": {"transcribe_s": round(t_words, 1), "plan_s": round(t_plan, 1), "cold_start": cold}}
            (out / "plan.json").write_text(json.dumps(plan))

            if any(plan.values()):
                complete_speech.main([str(clip), "--plan", str(out / "plan.json"), "--out-dir", str(out)])
                edited = (out / "clip_completed.wav").read_bytes()
                report = json.loads((out / "report.json").read_text())
                pieces = [{"text": p["text"], "added": p["kind"] == "cloned"} for p in report["pieces"]]
            else:
                edited = clip.read_bytes()
                pieces = [{"text": w["raw"], "added": False} for w in words]
            total = time.time() - t0
            return {
                "words": words,
                "plan": plan,
                "pieces": pieces,
                "changes": planner.describe(words, plan),
                "original_text": " ".join(w["raw"] for w in words),
                "edited_wav_b64": "" if slim else base64.b64encode(edited).decode(),  # slim: timing tests only
                "timing": {"transcribe_s": round(t_words, 1), "plan_s": round(t_plan, 1), "total_s": round(total, 1),
                           "cold_start": cold, "model_load_s": self.load_s if cold else 0},
            }
        finally:
            shutil.rmtree(tmp, ignore_errors=True)  # nothing is kept


# ------------------------------------------------------------------------------------------------
# Web endpoint (CPU): auth + daily limits, then the GPU call
# ------------------------------------------------------------------------------------------------
def _today() -> str:
    from datetime import datetime
    from zoneinfo import ZoneInfo
    return datetime.now(ZoneInfo("Australia/Sydney")).date().isoformat()


def _left(visitor: str) -> dict:
    day = _today()
    used_v = limits.get(f"v:{day}:{visitor}", 0)
    used_t = limits.get(f"t:{day}", 0)
    left = max(0, min(PER_VISITOR - used_v, TOTAL_PER_DAY - used_t))
    return {"left": left, "limit": PER_VISITOR, "total_left": max(0, TOTAL_PER_DAY - used_t), "day": day}


@app.function(image=web_image, secrets=[secret], timeout=600, scaledown_window=30)
@modal.concurrent(max_inputs=20)
@modal.asgi_app(label="voice-edit-api")
def api():
    import base64
    import hmac
    import re
    import threading

    from fastapi import Body, FastAPI, Header, HTTPException

    from fastapi import Request
    from fastapi.exceptions import RequestValidationError
    from fastapi.responses import JSONResponse

    web = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    lock = threading.Lock()

    @web.exception_handler(RequestValidationError)
    async def bad_body(request: Request, exc: RequestValidationError):
        # Log only the shape of the problem (never the audio) so failures can be diagnosed.
        errs = [{"type": e.get("type"), "loc": list(e.get("loc", []))} for e in exc.errors()]
        print("422", request.url.path, "content-length", request.headers.get("content-length"),
              "content-type", request.headers.get("content-type"), errs)
        return JSONResponse(status_code=422, content={"detail": f"The request could not be read ({errs[0]['type'] if errs else 'unknown'})."})

    def check(key: str | None, visitor: str | None) -> str:
        if not key or not hmac.compare_digest(key, os.environ["DEMO_KEY"]):
            raise HTTPException(401, "bad key")
        if not visitor or not re.fullmatch(r"[0-9a-f]{16,64}", visitor):
            raise HTTPException(400, "bad visitor id")
        return visitor

    # Plain dict body: with `from __future__ import annotations` FastAPI can't resolve a model class
    # defined inside this function, and would wrongly expect it as a query parameter (every POST got 422).

    @web.get("/health")
    def health():
        return {"ok": True}

    @web.get("/quota")
    def quota(x_demo_key: str | None = Header(None), x_visitor: str | None = Header(None)):
        return _left(check(x_demo_key, x_visitor))

    @web.post("/run")
    def run(job: dict = Body(...), x_demo_key: str | None = Header(None), x_visitor: str | None = Header(None)):
        visitor = check(x_demo_key, x_visitor)
        mode, words, corrected = job.get("mode", "clean"), job.get("words"), job.get("corrected") or ""
        if mode not in ("clean", "correct", "transcribe"):
            raise HTTPException(400, "bad mode")
        if not isinstance(job.get("audio_b64"), str) or (words is not None and not isinstance(words, list)) or not isinstance(corrected, str):
            raise HTTPException(400, "bad request")
        try:
            audio = base64.b64decode(job["audio_b64"], validate=True)
        except ValueError:
            raise HTTPException(400, "bad audio")
        if len(audio) > 16_000_000:
            raise HTTPException(413, "file too large")
        info = {"bytes": len(audio), "magic": audio[:4].hex()}
        if audio[:4] == b"RIFF" and len(audio) >= 44:
            import struct
            ch, rate, _, _, bits = struct.unpack("<HIIHH", audio[22:36])
            info.update(channels=ch, rate=rate, bits=bits, header_s=round((len(audio) - 44) / max(1, rate * ch * bits // 8), 1))
        print("run", mode, info)  # sizes only, never content
        day = _today()
        kv, kt = f"v:{day}:{visitor}", f"t:{day}"
        with lock:  # reserve one request before the GPU starts (refunded if the run fails)
            q = _left(visitor)
            if q["left"] <= 0:
                raise HTTPException(429, "Daily limit reached. It resets at midnight Sydney time.")
            limits[kv] = limits.get(kv, 0) + 1
            limits[kt] = limits.get(kt, 0) + 1
        try:
            res = Pipeline().run.remote(audio, mode, words, corrected)
        except Exception as e:
            res = {"error": "Processing failed. Please try again.", "detail": type(e).__name__}
        if "error" in res:
            with lock:
                limits[kv] = max(0, limits.get(kv, 1) - 1)
                limits[kt] = max(0, limits.get(kt, 1) - 1)
        res["quota"] = _left(visitor)
        return res

    return web

