import os
import torch
import torch.nn.functional as F
import whisper

from torchvision import models, transforms
from PIL import Image

from predict_text import predict_text
from config import CLASSES, IMAGE_SIZE

# ---------------- DEVICE ----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------- LOAD IMAGE MODEL ----------------
image_model = models.efficientnet_b0(weights=None)

image_model.classifier[1] = torch.nn.Linear(
    image_model.classifier[1].in_features,
    len(CLASSES)
)

image_model.load_state_dict(
    torch.load("../models/skin_model.pth", map_location=device)
)

image_model = image_model.to(device)
image_model.eval()

# ---------------- IMAGE TRANSFORM ----------------
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

# ---------------- IMAGE PREDICTION ----------------
def predict_image(image_path):

    image = Image.open(image_path).convert("RGB")

    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():

        outputs = image_model(image)

        probs = F.softmax(outputs, dim=1)

    top_probs, top_classes = torch.topk(probs, 2)

    results = []

    for i in range(2):

        label = CLASSES[top_classes[0][i].item()]

        confidence = top_probs[0][i].item()

        results.append((label, confidence))

    return results


# ---------------- FFMPEG PATH ----------------
os.environ["PATH"] += os.pathsep + r"C:\ffmpeg\bin"

# ---------------- LOAD WHISPER MODEL ----------------
voice_model = whisper.load_model("tiny")

# ---------------- VOICE PREDICTION ----------------
def predict_voice(audio_path):

    result = voice_model.transcribe(audio_path)

    text = result["text"]

    print("\nRecognized Text:")
    print(text)

    return predict_text(text)


# ---------------- SMART MULTIMODAL FUSION ----------------
def multimodal_fusion(image_results, voice_results):

    scores = {}

    # TOP IMAGE RESULT
    top_image_label, top_image_conf = image_results[0]

    # ---------------- CASE 1 ----------------
    # VERY HIGH IMAGE CONFIDENCE
    if top_image_conf >= 0.95:

        print("\nHigh confidence image prediction detected.")
        print("Giving more importance to image model...\n")

        image_weight = 0.95
        voice_weight = 0.05

    # ---------------- CASE 2 ----------------
    # NORMAL FUSION
    else:

        image_weight = 0.85
        voice_weight = 0.15

    # ---------------- IMAGE SCORES ----------------
    for label, conf in image_results:

        scores[label] = scores.get(label, 0) + (image_weight * conf)

    # ---------------- VOICE SCORES ----------------
    for label, conf in voice_results:

        scores[label] = scores.get(label, 0) + (voice_weight * conf)

    # ---------------- SORT ----------------
    final_results = sorted(
        scores.items(),
        key=lambda x: x[1],
        reverse=True
    )

    return final_results[:2]


# ---------------- MAIN ----------------
if __name__ == "__main__":

    # ---------------- IMAGE PATH ----------------
    image_path = r"D:\derma-ai\data\test\Acne\acne-face-4-3__ProtectWyJQcm90ZWN0Il0_FocusFillWzI5NCwyMjIsIngiLDFd.jpeg"

    # ---------------- AUDIO PATH ----------------
    audio_path = r"D:\derma-ai\src\voice.wav"

    # ---------------- IMAGE RESULTS ----------------
    image_results = predict_image(image_path)

    print("\nTop 2 Image Predictions:\n")

    for i, (label, conf) in enumerate(image_results):

        print(f"{i+1}. {label} → {conf*100:.2f}%")

    # ---------------- VOICE RESULTS ----------------
    voice_results = predict_voice(audio_path)

    print("\nTop 2 Voice Predictions:\n")

    for i, (label, conf) in enumerate(voice_results):

        print(f"{i+1}. {label} → {conf*100:.2f}%")

    # ---------------- FINAL FUSION ----------------
    final_results = multimodal_fusion(
        image_results,
        voice_results
    )

    print("\nFINAL MULTIMODAL PREDICTIONS:\n")

    for i, (label, conf) in enumerate(final_results):

        print(f"{i+1}. {label} → {conf*100:.2f}%")