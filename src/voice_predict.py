import os
import whisper
from predict_text import predict_text

# ---------------- FFMPEG PATH ----------------
os.environ["PATH"] += os.pathsep + r"C:\ffmpeg\bin"

# ---------------- LOAD WHISPER MODEL ----------------
model = whisper.load_model("tiny")

# ---------------- AUDIO FILE ----------------
audio_path = r"D:\derma-ai\src\voice.wav"

# ---------------- TRANSCRIBE AUDIO ----------------
result = model.transcribe(audio_path)

text = result["text"]

print("\nRecognized Text:")
print(text)

# ---------------- TEXT PREDICTION ----------------
results = predict_text(text)

print("\nTop 2 Predictions:\n")

for i, (label, conf) in enumerate(results):

    print(f"{i+1}. {label} → {conf*100:.2f}%")