# src/utils.py

import torch
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay
)

from transformers import (
    BlipProcessor,
    BlipForConditionalGeneration,
    AutoTokenizer,
    AutoModelForSeq2SeqLM
)

from PIL import Image


# -------------------------------------------------
# DEVICE
# -------------------------------------------------
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# -------------------------------------------------
# SEED
# -------------------------------------------------
def set_seed(seed=42):

    torch.manual_seed(seed)

    torch.cuda.manual_seed_all(seed)

    np.random.seed(seed)


# -------------------------------------------------
# ACCURACY
# -------------------------------------------------
def calculate_accuracy(outputs, labels):

    _, preds = torch.max(outputs, 1)

    correct = (preds == labels).sum().item()

    return correct / len(labels)


# -------------------------------------------------
# SAVE MODEL
# -------------------------------------------------
def save_model(model, path):

    torch.save(model.state_dict(), path)


# -------------------------------------------------
# LOAD MODEL
# -------------------------------------------------
def load_model(model, path):

    model.load_state_dict(
        torch.load(path, map_location=device)
    )

    model.to(device)

    model.eval()

    return model


# -------------------------------------------------
# TRAINING GRAPH
# -------------------------------------------------
def plot_training(history):

    plt.figure(figsize=(8, 5))

    plt.plot(history['loss'], label='Loss')

    plt.plot(history['accuracy'], label='Accuracy')

    plt.xlabel("Epoch")

    plt.ylabel("Value")

    plt.title("Training Performance")

    plt.legend()

    plt.show()


# -------------------------------------------------
# CONFUSION MATRIX
# -------------------------------------------------
def plot_confusion_matrix(
    y_true,
    y_pred,
    class_names
):

    cm = confusion_matrix(y_true, y_pred)

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )

    disp.plot(cmap=plt.cm.Blues)

    plt.title("Confusion Matrix")

    plt.show()


# -------------------------------------------------
# GET PREDICTIONS
# -------------------------------------------------
def get_predictions(model, loader):

    model.eval()

    all_preds = []

    all_labels = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)

            labels = labels.to(device)

            outputs = model(images)

            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())

            all_labels.extend(labels.cpu().numpy())

    return all_preds, all_labels


# =================================================
# BLIP MODEL
# =================================================
print("Loading BLIP model...")

blip_processor = BlipProcessor.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)

blip_model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base"
).to(device)


# =================================================
# FLAN-T5 MODEL
# =================================================
print("Loading FLAN-T5 model...")

flan_tokenizer = AutoTokenizer.from_pretrained(
    "google/flan-t5-base"
)

flan_model = AutoModelForSeq2SeqLM.from_pretrained(
    "google/flan-t5-base"
).to(device)


# -------------------------------------------------
# IMAGE CAPTION
# -------------------------------------------------
def generate_caption(image_path):

    image = Image.open(image_path).convert("RGB")

    inputs = blip_processor(
        images=image,
        return_tensors="pt"
    ).to(device)

    output = blip_model.generate(
        **inputs,
        max_new_tokens=40
    )

    caption = blip_processor.decode(
        output[0],
        skip_special_tokens=True
    )

    return caption


# -------------------------------------------------
# MEDICAL EXPLANATION
# -------------------------------------------------
def generate_medical_explanation(
    image_path,
    disease,
    confidence
):

    caption = generate_caption(image_path)

    prompt = f"""
    Dermatology Diagnosis

    Predicted Disease:
    {disease}

    Confidence:
    {confidence:.2f}%

    Visual Observation:
    {caption}

    Explain medically why this disease
    may have been predicted.
    """

    inputs = flan_tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True
    ).to(device)

    outputs = flan_model.generate(
        **inputs,
        max_new_tokens=120
    )

    explanation = flan_tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    return explanation