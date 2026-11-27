"""
Refine My Speech: Streamlit page (Streamlit Community Cloud). All processing happens on the Modal backend.

The recording stays in this browser session until the visitor presses Clean. It is passed to Modal,
processed and discarded; nothing is stored here or there. The visitor id sent to the backend is a
keyed hash of the IP address, so no personal detail leaves this page.

Secrets (Streamlit settings): MODAL_API_URL, DEMO_KEY, VISITOR_SALT.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import os
import threading
import time

import requests
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="Refine My Speech", page_icon="🎙️", layout="centered")


def setting(name: str, default: str = "") -> str:
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:  # no secrets file (e.g. local run)
        pass
    return os.environ.get(name, default)


API = setting("MODAL_API_URL").rstrip("/")
KEY = setting("DEMO_KEY")
SALT = setting("VISITOR_SALT", "change-me")

RED, GREEN, GREY, INK = "#c5221f", "#137333", "#9aa0a6", "#111111"
st.markdown(f"""
<style>
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {{background:#ffffff !important; color:{INK} !important;}}
.stApp p, .stApp label, .stApp span, .stApp h1, .stApp h2 {{color:{INK};}}
[data-testid="stAppViewContainer"] {{overflow-y:auto;}}
.block-container {{max-width: 760px; padding-top: 2rem; padding-bottom: 2rem;}}
.st-key-clean button {{background:{RED} !important; border:none; font-weight:700; font-size:1.1rem; padding:0.7rem 0;}}
.st-key-clean button p {{color:#fff !important;}}
.st-key-clean button:hover {{background:#a50e0e !important;}}
.st-key-clean button:disabled {{background:{GREY} !important;}}
.st-key-clean_done button {{background:{GREEN} !important; border:none; font-weight:700; font-size:1.1rem; padding:0.7rem 0;}}
.st-key-clean_done button p {{color:#fff !important;}}
.st-key-rec [data-testid="stAudioInput"] {{border:2px solid {RED}; border-radius:12px; background:#fff;}}
.st-key-rec svg {{fill:{RED}; color:{RED};}}
.st-key-rec [data-testid="stAudioInput"] > div {{min-height:0 !important; padding-top:2px !important; padding-bottom:2px !important;}}
.st-key-rec [data-testid="stAudioInput"] {{cursor:pointer;}}
.st-key-rec [data-testid="stAudioInput"] > div {{height:44px !important; overflow:hidden;}}
.st-key-rec [data-testid="stAudioInput"] > div > div {{max-height:44px;}}
.st-key-rec [data-testid="stAudioInput"] > div > div:not([data-testid]) > div:not([data-testid]) {{height:44px !important;}}
.st-key-del button {{border:1px solid {RED}; color:{RED}; background:#fff;}}
.st-key-del button p {{color:{RED} !important;}}
.why {{color:{RED}; font-weight:600; text-align:center; margin-top:-0.4rem;}}
.quota {{text-align:center; color:#3c4043; font-size:0.95rem;}}
</style>""", unsafe_allow_html=True)


def visitor_id() -> str:
    h = st.context.headers
    ip = (h.get("X-Forwarded-For") or h.get("X-Real-Ip") or getattr(st.context, "ip_address", None) or "local").split(",")[0].strip()
    return hmac.new(SALT.encode(), ip.encode(), hashlib.sha256).hexdigest()[:32]


HEADERS = {"X-Demo-Key": KEY, "X-Visitor": visitor_id()}
ss = st.session_state
for k, v in {"result": None, "quota": None, "src": None}.items():
    ss.setdefault(k, v)


def get_quota():
    try:
        r = requests.get(f"{API}/quota", headers=HEADERS, timeout=20)
        r.raise_for_status()
        ss.quota = r.json()
    except Exception:
        ss.quota = None


def clean(audio: bytes) -> dict | None:
    """Send the clip and show a progress bar while the server works."""
    box = {}

    def work():
        try:
            box["r"] = requests.post(f"{API}/run", headers=HEADERS, timeout=600,
                                     json={"mode": "clean", "audio_b64": base64.b64encode(audio).decode()})
        except requests.RequestException as e:
            box["e"] = e

    t = threading.Thread(target=work, daemon=True)
    t.start()
    bar = st.progress(0, text="Uploading your clip...")
    steps = [(3, "Working on your speech (the first clean of the day also starts the GPU, which takes a few minutes)..."),
             (240, "Almost done...")]
    start = time.time()
    while t.is_alive():
        el = time.time() - start
        pct = min(95, int(el / 240 * 100))  # paced for a cold start (~4 min); a warm run finishes early
        label = next((txt for s, txt in reversed(steps) if el >= s), "Uploading your clip...")
        bar.progress(pct, text=label)
        time.sleep(0.5)
    bar.empty()
    if "e" in box:
        st.error("The server didn't answer. Please try again in a minute.")
        return None
    r = box["r"]
    if r.status_code == 429:
        ss.quota = {"left": 0, "limit": (ss.quota or {}).get("limit", 3), "total_left": 0}
        st.error(r.json().get("detail", "Daily limit reached."))
        return None
    if not r.ok:
        try:
            detail = r.json().get("detail")
        except ValueError:
            detail = None
        st.error(f"Something went wrong on the server (code {r.status_code}). " + (f"{detail} " if isinstance(detail, str) else "") + "Please try again.")
        return None
    res = r.json()
    if res.get("quota"):
        ss.quota = res["quota"]
    if res.get("error"):
        st.error(res["error"])
        return None
    return res


if ss.quota is None and API:
    get_quota()

st.markdown("## Refine My Speech")

ss.setdefault("clip_n", 0)


def delete_clip():
    """Forget the recording or upload: new widget keys give empty widgets."""
    ss.clip_n += 1
    ss.src, ss.result = None, None


with st.container(key="rec"):
    recorded = st.audio_input("● Record: speak at least 8 to 10 sentences in English, about anything. "
                              "Recording stops by itself at 30 seconds.", key=f"mic_{ss.clip_n}")
del_slot = st.empty()
# Clicking anywhere on the record box starts recording, and recording stops by itself at 30 seconds.
components.html("""<script>
const doc = window.parent.document;
const LIMIT = 30;
function hook() {
  const box = doc.querySelector('.st-key-rec [data-testid="stAudioInput"]');
  if (!box || box.dataset.hooked) return;
  box.dataset.hooked = "1";
  box.addEventListener("click", (e) => {
    if (e.target.closest("button, audio, a, input")) return;
    if (box.querySelector('button[aria-label="Play"], button[aria-label="Pause"]')) return;  // a clip exists: leave the player alone
    const btn = box.querySelector('button[aria-label*="ecord"]');
    if (btn) btn.click();
  });
}
function autoStop() {
  const stop = doc.querySelector('.st-key-rec button[aria-label="Stop recording"]');
  const tc = doc.querySelector('.st-key-rec [data-testid="stAudioInputWaveformTimeCode"]');
  if (!stop || !tc) return;
  const m = tc.textContent.trim().match(/(\\d+):(\\d+)/);
  if (m && (+m[1]) * 60 + (+m[2]) >= LIMIT) stop.click();
}
hook(); new MutationObserver(hook).observe(doc.body, {childList: true, subtree: true});
setInterval(autoStop, 200);
</script>""", height=0)
uploaded = st.file_uploader("or upload a file (up to 15 MB)", type=["wav", "mp3", "m4a", "ogg", "webm"], key=f"up_{ss.clip_n}")
src = recorded or uploaded
audio = src.getvalue() if src else None
audio_type = (getattr(src, "type", None) or "audio/wav") if src else None
sig = hashlib.sha1(audio).hexdigest() if audio else None
if sig != ss.src:  # new recording: start over
    ss.src, ss.result = sig, None
if audio:
    del_slot.button("🗑 Delete this clip", key="del", on_click=delete_clip,
                    help="Removes the recording or upload from this page without cleaning it.")

consent = st.checkbox("This clip is used for processing through Streamlit and the model, then discarded. Nothing gets stored.")

q = ss.quota
left = q["left"] if q else None
done = ss.result is not None
MAX_BYTES = 15 * 1024 * 1024
clicked = st.button("✓ Cleaned" if done else "Clean my speech", key="clean_done" if done else "clean",
                    use_container_width=True)
why = None
if clicked and not done:
    if audio is None:
        why = "Please record or upload a clip first."
    elif len(audio) > MAX_BYTES:
        why = "This file is over 15 MB. A 30-second clip is usually 1 to 5 MB."
    elif not consent:
        why = "Please tick the box above to agree before cleaning."
    elif not API:
        why = "The server isn't set up yet."
    elif left is not None and left <= 0:
        why = ("You've used your 3 cleans for today. Come back after midnight (Sydney time)."
               if (q or {}).get("total_left", 1) > 0 else
               "The demo has reached its 20 cleans for today. Come back after midnight (Sydney time).")
if why:
    st.markdown(f'<div class="why">{why}</div>', unsafe_allow_html=True)
st.caption("The first clean can take up to about 5 minutes while the GPU starts up. After that, each clean takes about 20 seconds.")
if clicked and not done and not why:
    res = clean(audio)
    if res:
        ss.result = res
        st.rerun()

if not API:
    st.warning("The demo backend isn't configured yet.")
elif q is None:
    st.markdown('<div class="quota">Couldn\'t check today\'s limit.</div>', unsafe_allow_html=True)
elif left <= 0:
    msg = "You've used your cleans for today." if q.get("total_left", 1) > 0 else "The demo has reached its limit for today."
    st.markdown(f'<div class="quota">{msg} Come back after midnight (Sydney time).</div>', unsafe_allow_html=True)
else:
    st.markdown(f'<div class="quota">{left} of {q["limit"]} left today</div>', unsafe_allow_html=True)

st.divider()
a1, a2 = st.columns(2)
a1.markdown("**Hear your original speech**")
if audio:
    a1.audio(audio, format=audio_type)  # played as recorded/uploaded, no conversion
    if audio[:4] == b"RIFF":  # the true length from the WAV header, since some players misreport it
        try:
            import io, wave
            with wave.open(io.BytesIO(audio)) as w:
                secs = w.getnframes() / w.getframerate()
            a1.caption(f"Length: {int(secs) // 60}:{int(secs) % 60:02d}")
        except Exception:
            pass
a2.markdown("**Hear your refined speech**")
if ss.result:
    a2.audio(base64.b64decode(ss.result["edited_wav_b64"]), format="audio/wav")

