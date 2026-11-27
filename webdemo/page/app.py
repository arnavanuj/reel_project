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
            box["r"] = requests.post(f"{API}/run", headers=HEADERS, timeout=330,
                                     json={"mode": "clean", "audio_b64": base64.b64encode(audio).decode()})
        except requests.RequestException as e:
            box["e"] = e

    t = threading.Thread(target=work, daemon=True)
    t.start()
    bar = st.progress(0, text="Uploading your clip...")
    steps = [(5, "Waking up the server..."), (20, "Listening to your speech..."), (35, "Finding fillers and false starts..."),
             (55, "Voicing missing words in your voice..."), (75, "Smoothing the joins..."), (90, "Almost done...")]
    start = time.time()
    while t.is_alive():
        el = time.time() - start
        pct = min(95, int(el / 90 * 100))  # paced for ~90 s, holds at 95 % until the answer arrives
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
        st.error("Something went wrong on the server. Please try again.")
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

with st.container(key="rec"):
    recorded = st.audio_input("● Record", key="mic")
uploaded = st.file_uploader("or upload a file", type=["wav", "mp3", "m4a", "ogg", "webm"])
src = recorded or uploaded
audio = src.getvalue() if src else None
audio_type = (getattr(src, "type", None) or "audio/wav") if src else None
sig = hashlib.sha1(audio).hexdigest() if audio else None
if sig != ss.src:  # new recording: start over
    ss.src, ss.result = sig, None

consent = st.checkbox("This clip is used only for processing. It is passed through Streamlit and Modal, "
                      "then discarded. Nothing is stored.")

q = ss.quota
left = q["left"] if q else None
done = ss.result is not None
blocked = (audio is None) or (not consent) or (left is not None and left <= 0) or (not API)
clicked = st.button("✓ Cleaned" if done else "Clean my speech", key="clean_done" if done else "clean",
                    use_container_width=True, disabled=blocked and not done)
if clicked and not done:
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
a1.markdown("**Original**")
if audio:
    a1.audio(audio, format=audio_type)  # played as recorded/uploaded, no conversion
a2.markdown("**Edited**")
if ss.result:
    a2.audio(base64.b64decode(ss.result["edited_wav_b64"]), format="audio/wav")

st.caption("Demo for testing only. Use only your own voice.")
