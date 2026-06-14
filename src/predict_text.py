import torch
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification
)

# ---------------- CLASSES ----------------
CLASSES = [
    "Acne",
    "Actinic_Keratosis",
    "DrugEruption",
    "Infestations_Bites",
    "Lichen",
    "SkinCancer",
    "Vitiligo",
    "Warts"
]

# ---------------- LOAD MODEL ----------------
model_path = "../text_model"

tokenizer = DistilBertTokenizerFast.from_pretrained(model_path)

model = DistilBertForSequenceClassification.from_pretrained(model_path)

model.eval()


# ---------------- PREDICT FUNCTION ----------------
def predict_text(text):

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True
    )

    with torch.no_grad():
        outputs = model(**inputs)

    probs = torch.softmax(outputs.logits, dim=1)

    # TOP 2 PREDICTIONS
    top_probs, top_classes = torch.topk(probs, 2)

    results = []

    for i in range(2):

        label = CLASSES[top_classes[0][i].item()]
        confidence = top_probs[0][i].item()

        results.append((label, confidence))

    return results


# ---------------- TEST ----------------
if __name__ == "__main__":

    sample_text = "white patches with itching"

    results = predict_text(sample_text)

    print("\nTop 2 Predictions:\n")

    for i, (label, conf) in enumerate(results):

        print(f"{i+1}. {label} → {conf*100:.2f}%")