# 📷 Image Caption Generator with Audio Speech

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](https://opensource.org/licenses/MIT)

A modern, deep-learning-powered web application that generates descriptive captions for uploaded images and reads them aloud using text-to-speech. Built with **Streamlit**, **Keras/TensorFlow** (VGG16 & LSTM) trained on the **Kaggle Flickr8k dataset**, and **gTTS (Google Text-to-Speech)**.

---

## ✨ Features

- 🖼️ **Seamless Image Upload**: Upload any PNG, JPG, or JPEG image.
- 🧠 **AI Caption Generation**: Extracts image features using **VGG16** (pre-trained on ImageNet) and processes them through a custom **LSTM network** to generate high-quality natural language captions.
- 🔊 **Voice Narration (TTS)**: Converts the generated text captions into clear spoken English audio files (`.mp3`) instantly playable inside the browser.
- ⚡ **Interactive UI**: User-friendly Streamlit web interface with loading states, responsive buttons, and clean layouts.

---

## 🏗️ How It Works (Architecture)

```mermaid
graph TD
    A[User Uploads Image] --> B[VGG16 Feature Extractor]
    B -->|4096-dim Vector| C[LSTM Captioning Model]
    D[Tokenizer / Current Sequence] --> C
    C -->|Argmax Greedy Search| E[Generated Text Caption]
    E --> F[gTTS Audio Engine]
    F --> G[MP3 Audio Output + Browser Player]
```

1. **Feature Extraction**: The uploaded image is resized to `224x224` and processed by the pre-trained **VGG16** model. The last classification layer is discarded, extracting a 4096-dimensional bottleneck feature representation from the `fc2` layer.
2. **Caption Generator (LSTM)**: The image features and the tokenized text sequence generated so far are fed into the trained network. It predicts the next word in the sequence iteratively until it hits the `endseq` token or reaches maximum length.
3. **Text-to-Speech**: The final caption is converted into speech using **Google Text-to-Speech (gTTS)**.

---

## 🛠️ Technology Stack

- **Frontend Interface:** [Streamlit](https://streamlit.io/)
- **Deep Learning Framework:** [TensorFlow 2.x](https://www.tensorflow.org/) & [Keras](https://keras.io/)
- **Feature Extractor:** VGG16 (CNN)
- **Sequence Generator:** LSTM (RNN)
- **Text-to-Speech Engine:** [gTTS](https://github.com/pndurette/gTTS)
- **Data Handling & Preprocessing:** NumPy, Pillow (PIL), Pickle

---

## 🚀 Getting Started

### 1. Prerequisites
Make sure you have Python 3.9 or higher installed.

### 2. Installation
Clone the repository and install the dependencies:

```bash
# Clone the repository
git clone https://github.com/Harmanp456/image-caption-generator.git
cd image-caption-generator

# Ensure your virtual environment is active, then run:
pip install -r requirements.txt
```

### 3. Running the Application
Launch the Streamlit app locally:

```bash
streamlit run app.py
```

After launching, open your browser and navigate to the address shown in your terminal (usually `http://localhost:8501`).

---

## 📁 Repository Structure

```text
├── app.py                # Main Streamlit application file
├── requirements.txt      # Project dependencies and libraries
├── model.h5              # Trained LSTM Captioning Model (gitignored)
├── tokenizer.pkl         # Trained Tokenizer file (gitignored)
└── README.md             # Project documentation
```

---

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
