from transformers import BlipProcessor, BlipForConditionalGeneration
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from PIL import Image
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------- BLIP MODEL ----------------
blip_processor = BlipProcessor.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)

blip_model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base"
).to(device)


# ---------------- FLAN-T5 MODEL ----------------
flan_tokenizer = AutoTokenizer.from_pretrained(
    "google/flan-t5-base"
)

flan_model = AutoModelForSeq2SeqLM.from_pretrained(
    "google/flan-t5-base"
).to(device)


# ---------------- IMAGE CAPTION ----------------
def generate_caption(image_path):

    image = Image.open(image_path).convert("RGB")

    inputs = blip_processor(images=image, return_tensors="pt").to(device)

    output = blip_model.generate(**inputs, max_new_tokens=50)

    caption = blip_processor.decode(
        output[0],
        skip_special_tokens=True
    )

    return caption


# ---------------- MEDICAL EXPLANATION ----------------
def generate_medical_explanation(
    image_path,
    disease,
    confidence
):

    caption = generate_caption(image_path)

    prompt = f"""
    Dermatology Diagnosis:

    Predicted Disease: {disease}
    Confidence: {confidence:.2f}%

    Visual Observation:
    {caption}

    Explain medically why this skin disease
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