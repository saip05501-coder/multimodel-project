import pandas as pd
import torch
from datasets import Dataset
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    Trainer,
    TrainingArguments
)
from sklearn.preprocessing import LabelEncoder

# ---------------- LOAD DATA ----------------
df = pd.read_csv("../symptoms_dataset.csv")

# ---------------- LABEL ENCODING ----------------
label_encoder = LabelEncoder()
df["label"] = label_encoder.fit_transform(df["label"])

# Save label classes
classes = list(label_encoder.classes_)
print(classes)

# ---------------- TOKENIZER ----------------
tokenizer = DistilBertTokenizerFast.from_pretrained(
    "distilbert-base-uncased"
)

# ---------------- TOKENIZATION ----------------
def tokenize(batch):
    return tokenizer(
        batch["text"],
        padding=True,
        truncation=True
    )

dataset = Dataset.from_pandas(df)

dataset = dataset.map(tokenize, batched=True)

dataset = dataset.rename_column("label", "labels")

dataset.set_format(
    "torch",
    columns=["input_ids", "attention_mask", "labels"]
)

# ---------------- MODEL ----------------
model = DistilBertForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=len(classes)
)

# ---------------- TRAINING ----------------
training_args = TrainingArguments(
    output_dir="../text_model",
    num_train_epochs=3,
    per_device_train_batch_size=8,
    save_steps=100,
    logging_steps=10
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset
)

# ---------------- TRAIN ----------------
trainer.train()

# ---------------- SAVE MODEL ----------------
model.save_pretrained("../text_model")
tokenizer.save_pretrained("../text_model")

print("Text model trained successfully!")