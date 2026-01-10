import os
import numpy as np
import streamlit as st
import whisper
import sounddevice as sd
import soundfile as sf
import pyttsx3
from transformers import pipeline
from tempfile import NamedTemporaryFile
import threading
from transformers import pipeline

# ----------------------------
# FFmpeg path (Windows)
# ----------------------------
FFMPEG_PATH = r"D:\Soft file\ffmpeg\ffmpeg-8.0.1-essentials_build\bin"
os.environ["PATH"] = FFMPEG_PATH + os.pathsep + os.environ.get("PATH", "")

# ----------------------------
# Streamlit setup
# ----------------------------
st.set_page_config(page_title="ISPI", page_icon="🎤")
st.title("🎤 ISPI – Voice AI Assistant")
st.write("Tap mic → Speak → See your text → AI replies → Voice speaks")

# ----------------------------
# Load models (cached)
# ----------------------------
@st.cache_resource
def load_models():
    whisper_model = whisper.load_model("base")
    ai_model = pipeline("text-generation", model="EleutherAI/gpt-neo-1.3B")
    return whisper_model, ai_model

whisper_model, ai_model = load_models()

# ----------------------------
# Text to Speech
# ----------------------------
if "tts_engine" not in st.session_state:
    st.session_state.tts_engine = pyttsx3.init()
tts = st.session_state.tts_engine
tts.setProperty("rate", 150)

def speak_text(text):
    threading.Thread(target=lambda: tts.say(text) or tts.runAndWait(), daemon=True).start()

# ----------------------------
# Conversation memory
# ----------------------------
if "conversation" not in st.session_state:
    st.session_state.conversation = []

SYSTEM_PROMPT = """
You are ISPI, a friendly AI voice assistant.
Answer user questions clearly and helpfully.
Stay in character as an assistant.
Introduce yourself if asked.
"""

# ----------------------------
# Record audio function
# ----------------------------
def record_audio(duration=5, fs=16000, device=None):
    st.info("🎙️ Recording... speak now")
    audio = sd.rec(int(duration*fs), samplerate=fs, channels=1, dtype="float32", device=device)
    sd.wait()
    audio = audio / np.max(np.abs(audio))  # normalize
    temp_file = NamedTemporaryFile(delete=False, suffix=".wav")
    sf.write(temp_file.name, audio, fs)
    return temp_file.name, audio

# ----------------------------
# UI
# ----------------------------
duration = st.slider("Recording time (seconds)", 3, 10, 5)
device_index = st.selectbox("Select microphone device (if unsure leave default)", [None, 0, 1, 2, 3], index=0)

if st.button("🎤 Tap to Speak"):
    audio_path, raw_audio = record_audio(duration, device=device_index)

    # Silence check
    if np.max(np.abs(raw_audio)) < 0.01:
        st.error("❌ Mic detected silence. Speak louder or check mic.")
        st.stop()

    # --------------------------
    # Speech → Text
    # --------------------------
    st.info("🧠 Converting speech to text...")
    result = whisper_model.transcribe(audio_path)
    user_text = result["text"].strip()

    st.subheader("📝 You said:")
    st.write(user_text)

    if len(user_text) < 2:
        st.error("❌ Too quiet. Try again.")
        st.stop()

    # --------------------------
    # Add to conversation
    # --------------------------
    st.session_state.conversation.append(f"User: {user_text}")
    context = SYSTEM_PROMPT + "\n" + "\n".join(st.session_state.conversation) + "\nAssistant:"

    # --------------------------
    # AI Response
    # --------------------------
    st.info("🤖 ISPI is thinking...")
    reply = ai_model(
        context,
        max_length=150,
        do_sample=True,
        temperature=0.7
    )[0]["generated_text"].replace(context, "").strip()  # clean up prompt

    st.session_state.conversation.append(f"Assistant: {reply}")

    st.subheader("💬 ISPI replies:")
    st.write(reply)

    # --------------------------
    # Speak response
    # --------------------------
    speak_text(reply)
