# Refine My Speech

Clean up a short spoken recording **in the speaker's own voice**. Voice Edit removes fillers, false starts
and abandoned fragments, completes broken sentences with a few words spoken in a cloned copy of the
speaker's voice, and smooths every join so the result sounds like one take.

This is a research prototype and a one-week public demo, not a product.

## How it works

```
recording (≤ 30 s)
  → Silero VAD + Whisper (word timestamps, fillers kept)
  → WhisperX forced alignment (exact word edges)
  → edit plan: delete / replace / insert, written by a small LLM (Qwen3-8B; it writes the cleaned text and the edit is the word diff, checked for cuts inside sentences)
  → cuts at the quietest point between words
  → new words voiced by F5-TTS, cloned from the speaker's own audio around the edit
  → seam matching: pitch ramp (PSOLA), tempo, tone colour, loudness curve
  → background noise levelled and laid under every edit
  → edited WAV + list of changes
```

| File | What it does |
|---|---|
| `analyze.py` | Speech report (pace, pauses, fillers, loudness), VAD and transcription |
| `align.py` | WhisperX forced alignment |
| `insert_word.py` | Insert one word in the cloned voice; shared helpers |
| `complete_speech.py` | Render an edit plan into finished audio |
| `seam.py` | Seam matching and seam metrics |
| `noisefix.py` | Background noise filling and levelling |
| `webdemo/planner.py` | LLM edit planner, plan validation, text-diff corrections |
| `webdemo/modal_app.py` | Modal backend: L4 GPU pipeline + rate-limited API |
| `webdemo/page/app.py` | Streamlit page (Streamlit Community Cloud) |

## Run locally (CPU)

```bash
python3 -m venv venv && venv/bin/pip install -r requirements.txt
venv/bin/python complete_speech.py clip.wav                      # prints numbered transcript
venv/bin/python complete_speech.py clip.wav --plan plan.json     # renders an edit plan
```

## Web demo

**Backend (Modal).** The API checks a shared key and the daily limits (20 requests a day in total,
3 per visitor, reset at midnight Australia/Sydney), then runs the pipeline on one L4 GPU that scales to zero. Modal needs a payment method on file for GPUs; usage comes out of the monthly free credit first.
Audio is processed in a temp folder and deleted before the response; nothing is stored.

```bash
pip install modal
modal token set --token-id <id> --token-secret <secret>
modal secret create voice-edit-demo DEMO_KEY=<random string>
modal deploy webdemo/modal_app.py      # prints https://<workspace>--voice-edit-api.modal.run
```

**Page (Streamlit Community Cloud).** New app → this repo → main file `webdemo/page/app.py`.
In the app's *Secrets* add:

```toml
MODAL_API_URL = "https://<workspace>--voice-edit-api.modal.run"
DEMO_KEY = "<same random string>"
VISITOR_SALT = "<another random string>"
```

The page sends only a keyed hash of the visitor's IP to the backend, never the IP itself.

## Teardown after the demo week

1. `modal app stop voice-edit-demo`
2. `modal secret delete voice-edit-demo` and `modal dict delete voice-edit-limits`
3. Modal → Settings → API Tokens → delete the token
4. Streamlit Community Cloud → the app → Settings → Delete app
5. Check Modal → Usage shows no further spend

## Consent and licences

Only process a voice whose owner agreed; the demo asks for consent before every run.
F5-TTS pretrained weights are CC-BY-NC (non-commercial). Whisper, WhisperX and Silero VAD are MIT / BSD.
Qwen3-8B is Apache-2.0.
