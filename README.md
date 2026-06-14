# 🧠 AI-Based Dermatological Diagnosis System

## 📌 Overview
This project aims to develop an AI-powered dermatological decision support system using multimodal data such as skin images and clinical information. The system focuses on early detection and classification of skin diseases while providing interpretable insights using Explainable AI (XAI).

---

## 🎯 Objectives

- Build an AI model for skin disease classification using image data
- Improve early detection using intelligent decision-support techniques
- Provide confidence-aware predictions
- Integrate Explainable AI (LIME/SHAP) for transparency
- Assist clinicians with interpretable outputs

---

## 📊 Dataset

Dataset used:
👉 https://www.kaggle.com/datasets/pacificrm/skindiseasedataset

### Selected Classes (8):
- Acne (593)
- Actinic Keratosis (748)
- Drug Eruption (547)
- Infestations & Bites (524)
- Lichen (553)
- Skin Cancer (693)
- Vitiligo (714)
- Warts (580)

---

## 🏗️ Project Structure
derma-ai/
│
├── data/
│ ├── train/
│ └── test/
│
├── models/
│ └── skin_model.pth
│
├── src/
│ ├── train.py
│ ├── test.py
│ ├── dataset.py
│ ├── utils.py
│ └── config.py
│
├── requirements.txt
└── README.md


---

## ⚙️ Installation

```bash
git clone <your-repo-link>
cd derma-ai
pip install -r requirements.txt