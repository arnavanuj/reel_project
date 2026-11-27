"""
Voice Edit: Streamlit front end (Hugging Face Space). All processing happens on the Modal backend.

Audio stays in this browser session until the visitor presses Clean. Nothing is written to disk here
or on the backend. The visitor id sent to the backend is a keyed hash of the IP address, so no
personal detail leaves this page.

Space secrets: MODAL_API_URL, DEMO_KEY, VISITOR_SALT.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import html
import json
import os

import requests
import streamlit as st

API = os.environ.get("MODAL_API_URL", "").rstrip("/")
KEY = os.environ.get("DEMO_KEY", "")
SALT = os.environ.get("VISITOR_SALT", "change-me")

st.set_page_config(page_title="Voice Edit", page_icon="🎙️", layout="centered")

RED, GREEN, GREY = "#d93025", "#1e8e3e", "#9aa0a6"
st.markdown(f"""
<style>
.block-container {{max-width: 760px; padding-top: 2rem;}}
.st-key-clean button {{background:{RED}; color:white; border:none; font-weight:600; font-size:1.1rem; padding:0.7rem 0;}}
.st-key-clean button:hover {{background:#b3261e; color:white;}}
.st-key-clean_done button {{background:{GREEN}; color:white; border:none; font-weight:600; font-size:1.1rem; padding:0.7rem 0;}}
.st-key-clean button:disabled, .st-key-clean_done button:disabled {{background:{GREY}; color:white;}}
.st-key-rec [data-testid="stAudioInput"] {{border:2px solid {RED}; border-radius:12px;}}
.st-key-rec button {{color:{RED} !important;}}
.st-key-rec svg {{fill:{RED}; color:{RED};}}
.added {{background:#fff3b0; color:#202124; border-radius:3px; padding:0 2px; font-weight:600;}}
.cleaned {{font-size:1.15rem; line-height:1.7; padding:0.8rem 1rem; border:1px solid #dadce0; border-radius:10px;}}
.quota {{text-align:center; color:#5f6368; font-size:0.95rem;}}
</style>""", unsafe_allow_html=True)


def visitor_id() -> str:
    h = st.context.headers
    ip = (h.get("X-Forwarded-For") or h.get("X-Real-Ip") or getattr(st.context, "ip_address", None) or "local").split(",")[0].strip()
    return hmac.new(SALT.encode(), ip.encode(), hashlib.sha256).hexdigest()[:32]


HEADERS = {"X-Demo-Key": KEY, "X-Visitor": visitor_id()}
ss = st.session_state
for k, v in {"result": None, "accepted": False, "correcting": False, "quota": None, "src": None}.items():
    ss.setdefault(k, v)


def get_quota():
    try:
        r = requests.get(f"{API}/quota", headers=HEADERS, timeout=20)
        r.raise_for_status()
        ss.quota = r.json()
    except Exception:
        ss.quota = None


def call(mode: str, audio: bytes, **extra) -> dict | None:
    body = {"mode": mode, "audio_b64": base64.b64encode(audio).decode(), **extra}
    try:
        r = requests.post(f"{API}/run", headers=HEADERS, json=body, timeout=330)
    except requests.RequestException:
        st.error("The server didn't answer. Please try again in a minute.")
        return None
    if r.status_code == 429:
        ss.quota = {"left": 0, "limit": 5, "total_left": 0}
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


if ss.quota is None:
    get_quota()

# ---------------- header ----------------
st.markdown("## Voice Edit")
st.caption("Record up to 30 seconds. Voice Edit removes fillers and false starts, finishes broken sentences "
           "in your own voice, and gives the cleaned recording back.")

# ---------------- record ----------------
with st.container(key="rec"):
    recorded = st.audio_input("● Record (30 seconds max)", key="mic")
uploaded = st.file_uploader("or upload a file", type=["wav", "mp3", "m4a", "ogg", "webm"], label_visibility="visible")
src = recorded or uploaded
audio = src.getvalue() if src else None
sig = hashlib.sha1(audio).hexdigest() if audio else None
if sig != ss.src:  # new recording: start over
    ss.src, ss.result, ss.accepted, ss.correcting = sig, None, False, False
    ss.pop("fix_box", None)

consent = st.checkbox("This is my own voice, and I agree to it being processed and cloned to make this edit. "
                      "Nothing is stored after processing.")

q = ss.quota
left = q["left"] if q else None
done = ss.result is not None
disabled = (audio is None) or (not consent) or (left is not None and left <= 0) or (not API)
label = "✓ Cleaned" if done else "Clean my speech"
clicked = st.button(label, key="clean_done" if done else "clean", use_container_width=True, disabled=disabled and not done)
if clicked and not done:
    with st.spinner("Cleaning your speech. This takes about a minute, a little longer if the server is waking up."):
        res = call("clean", audio)
    if res:
        ss.result = res
        st.rerun()

if not API:
    st.warning("The demo backend isn't configured yet.")
elif q is None:
    st.markdown('<div class="quota">Couldn\'t check today\'s limit.</div>', unsafe_allow_html=True)
elif left <= 0:
    msg = "You've used your 5 cleans for today." if q.get("total_left", 1) > 0 else "The demo has reached its limit for today."
    st.markdown(f'<div class="quota">{msg} Come back after midnight (Sydney time).</div>', unsafe_allow_html=True)
else:
    st.markdown(f'<div class="quota">{left} of {q["limit"]} left today</div>', unsafe_allow_html=True)

# ---------------- review ----------------
st.divider()
res = ss.result
st.markdown("**Cleaned text**")
if res:
    text = " ".join(f'<span class="added">{html.escape(p["text"])}</span>' if p["added"] else html.escape(p["text"])
                    for p in res["pieces"])
    st.markdown(f'<div class="cleaned">{text}</div>', unsafe_allow_html=True)
    st.caption("Highlighted words are spoken in your cloned voice. Everything else is your real recording.")
else:
    st.markdown('<div class="cleaned" style="color:#9aa0a6">Your cleaned text will appear here.</div>', unsafe_allow_html=True)

c1, c2 = st.columns(2)
if c1.button("Accept", use_container_width=True, disabled=not res or ss.accepted):
    ss.accepted, ss.correcting = True, False
    st.rerun()
if c2.button("Correct", use_container_width=True, disabled=not res or ss.accepted):
    ss.correcting = True

if res and ss.accepted:
    st.success("Accepted. Download your edited recording below.")

if res and ss.correcting and not ss.accepted:
    st.caption("Say or type the text the way you want it. Words you remove are cut from your recording; "
               "new words are spoken in your cloned voice. A correction uses one of today's requests.")
    plain = " ".join(p["text"] for p in res["pieces"])
    dictated = st.audio_input("Dictate the corrected text", key="dictate")
    if dictated and st.button("Use my dictation", disabled=(left or 0) <= 0):
        with st.spinner("Listening..."):
            d = call("transcribe", dictated.getvalue())
        if d:
            ss["fix_box"] = d["text"]
    ss.setdefault("fix_box", plain)
    wanted = st.text_area("Corrected text", key="fix_box", height=120)
    if st.button("Apply correction", type="primary", disabled=(left or 0) <= 0 or not wanted.strip()):
        with st.spinner("Re-making the audio..."):
            r2 = call("correct", audio, words=res["words"], corrected=wanted)
        if r2:
            ss.result, ss.correcting = r2, False
            ss.pop("fix_box", None)
            st.rerun()

# ---------------- listen + download ----------------
st.divider()
a1, a2 = st.columns(2)
a1.markdown("**Original**")
if audio:
    a1.audio(audio)
a2.markdown("**Edited**")
edited = base64.b64decode(res["edited_wav_b64"]) if res else None
if edited:
    a2.audio(edited, format="audio/wav")

changes = None
if res:
    changes = json.dumps({"original_text": res["original_text"],
                          "edited_text": " ".join(p["text"] for p in res["pieces"]),
                          "changes": res["changes"], "plan": res["plan"], "timing": res["timing"]}, indent=1)
d1, d2 = st.columns(2)
d1.download_button("Download WAV", data=edited or b"", file_name="voice_edit.wav", mime="audio/wav",
                   use_container_width=True, disabled=not res)
d2.download_button("Changes", data=changes or "", file_name="voice_edit_changes.json", mime="application/json",
                   use_container_width=True, disabled=not res)
if res:
    with st.expander("What changed"):
        for line in res["changes"]:
            st.write("• " + line)

st.caption("Demo for testing only. Clone only your own voice. Voice model: F5-TTS (non-commercial licence).")
