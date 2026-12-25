<p align="center">
  <img src="assets/github-banner.png" width="100%" alt="GlobalSign-AI Banner">
</p>

# 🌍 Global AI Sign Language Translator

### AI-Powered Sign Language Recognition and Translation

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange.svg)](https://scikit-learn.org/)
[![Computer Vision](https://img.shields.io/badge/Computer%20Vision-OpenCV-green.svg)](https://opencv.org/)
[![Status](https://img.shields.io/badge/Status-Research%20%26%20Development-blue.svg)]()
[![License](https://img.shields.io/badge/License-Not%20Specified-lightgrey.svg)]()

**Global AI Sign Language Translator** is an AI-powered research and development project focused on recognizing sign language gestures using computer vision and machine learning.

The project initially focuses on **Bangladesh Sign Language (BdSL)**, with experimental work toward supporting additional sign languages.

Its goal is to make sign language recognition more accessible and explore ways to bridge communication gaps between Deaf and hearing communities.

---

## ✨ Key Features

- **BdSL Alphabet Recognition:** Recognition of 37 alphabet classes.
- **BdSL Digit Recognition:** Recognition of 10 digit classes.
- **BdSL Word Recognition:** Recognition of 126 word classes.
- **Hand Landmark Extraction:** MediaPipe-based hand landmark processing.
- **Pose Landmark Extraction:** Body and pose feature processing.
- **Continuous Sign Recognition:** Webcam-based sign recognition.
- **Sentence Builder:** Accumulate recognized signs into a sentence.
- **Text-to-Speech:** Bengali and English speech output using gTTS.
- **Multiple ML Models:** SVM and tree-based classifiers.

## 🚀 Project Status

| Component | Status |
|---|---|
| BdSL Alphabet Recognition | Implemented |
| BdSL Digit Recognition | Implemented |
| BdSL Word Recognition | Implemented |
| Hand Landmark Extraction | Implemented |
| Pose Landmark Extraction | Implemented |
| Webcam Recognition | Implemented |
| Continuous Sign Recognition | Implemented |
| Sentence Builder | Implemented |
| Bengali Text-to-Speech | Implemented |
| English Text-to-Speech | Implemented |
| English Translation | Implemented |
| ASL Support | Experimental / Future Development |

## 🧠 Machine Learning Models

### 1. BdSL Alphabet Recognition

- Dataset: BdSL47
- Classes: 37
- Input features: 63 hand landmark coordinates
- Feature processing: Wrist-relative landmark normalization
- Model: Support Vector Machine (RBF kernel)

**Evaluation:**
- Five-fold signer-independent GroupKFold evaluation
- Out-of-fold accuracy: approximately **73.95%**
- Macro F1-score: approximately **0.7385**

### 2. BdSL Digit Recognition

- Dataset: BdSL47
- Classes: 10
- Features: Normalized hand landmarks
- Model: ExtraTrees classifier

**Evaluation:**
- Accuracy: **96%**
- Evaluation used two held-out signers.

### 3. BdSL Word Recognition

- Dataset: BdSL126
- Classes: 126
- Features: Hand and body pose landmarks
- Model: ExtraTrees-based classifier

**Reported validation accuracy: 95.82%**

**Important evaluation limitation:** This result comes from the dataset's existing train/validation split. A frame-group overlap audit identified related frame sequences across both splits. Therefore, this result should not be interpreted as independent signer-level performance or real-world webcam accuracy.

Further independent evaluation is required.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core development |
| OpenCV | Image and video processing |
| MediaPipe | Hand landmark extraction |
| Scikit-learn | Machine learning |
| NumPy | Numerical computation |
| Pandas | Dataset processing |
| Joblib | Model serialization |
| YOLO | Computer vision experiments |
| Streamlit | Application interface |
| gTTS | Text-to-speech |

## 📂 Project Structure

```text
global-sign-language-translator/
│
├── app.py
├── collect_data.py
├── train.py
├── config_loader.py
├── requirements.txt
├── README.md
│
├── config/
│   └── languages.json
│
├── datasets/
│   └── processed/
│
├── models/
│   └── trained model artifacts
│
├── scripts/
│   ├── analyze_bdsl47_confusion.py
│   ├── check_svm_load.py
│   ├── check_svm_models.py
│   ├── evaluate_bdsl47_5fold.py
│   └── other training and evaluation scripts
│
├── src/
│   ├── features.py
│   ├── model_loader.py
│   └── asl_cnn.py
│
├── external/
│   └── asl_landmark_project/
│
└── reports/
    └── model evaluation reports
```

*Note: Large datasets and trained model files are excluded from the Git source repository. Their distribution will be documented separately.*

## ⚙️ Installation

### Prerequisites

- Python 3.10 or compatible version
- Git
- Webcam
- Windows, Linux, or macOS

### 1. Clone the Repository

```bash
git clone https://github.com/sakib0003/global-sign-language-translator.git

cd global-sign-language-translator
```

### 2. Create a Virtual Environment

Windows PowerShell:

```powershell
py -3.10 -m venv .venv

.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip

pip install -r requirements.txt
```

### 4. Download Required Datasets and Models

Download the original research datasets:

- [BdSL47 Dataset](https://data.mendeley.com/datasets/pbb3w3f92y/3)
- [BdSL126 Dataset](https://data.mendeley.com/datasets/39j93bttsr/1)

Trained model artifacts must also be available in the expected `models/` directory.

Follow the original dataset licenses and usage conditions.

### 5. Run the Application

```bash
streamlit run app.py
```

**Note:** The application requires the corresponding trained models and dependencies to be available locally.

## 📊 Research and Evaluation

The project includes scripts for:

- Cross-signer evaluation
- Confusion matrix generation
- Class-wise performance analysis
- Model loading verification
- Model comparison

Evaluation scripts are available in the `scripts/` directory.

The project prioritizes signer-independent evaluation because ordinary random train/test splits can overestimate performance when samples from the same signer appear in both sets.

## 🗺️ Development Roadmap

- [x] BdSL alphabet recognition
- [x] BdSL digit recognition
- [x] BdSL word recognition
- [x] Hand landmark extraction
- [x] Webcam-based recognition
- [x] Sentence builder
- [x] Bengali text-to-speech
- [x] English text-to-speech
- [x] Signer-independent alphabet evaluation
- [ ] Improve recognition robustness
- [ ] Improve signer-independent word recognition
- [ ] Develop sentence-level linguistic translation
- [ ] Expand support for American Sign Language (ASL)
- [ ] Explore additional sign languages
- [ ] Conduct broader real-world evaluation

## ⚠️ Limitations

- Recognition performance may vary with lighting, camera position, background, and signer.
- Dataset validation accuracy does not guarantee real-world performance.
- Recognizing individual signs is not equivalent to understanding complete sign-language grammar.
- Full sentence-level linguistic translation remains future work.
- Each sign language requires its own datasets, linguistic understanding, and evaluation.

## 🤝 Ethical Considerations

Sign languages are complete natural languages with their own grammar, vocabulary, and linguistic structures.

This project aims to support accessibility and communication. Dataset usage and future data collection should respect:

- Consent and privacy
- Dataset licensing
- Deaf community participation
- Linguistic accuracy
- Responsible AI development

This project is a research prototype, not an authoritative interpreter for medical, legal, or emergency communication.

## 🤝 Contributing

Contributions, suggestions, research collaboration, and feedback are welcome.

If you would like to contribute:

1. Fork the repository.
2. Create a feature branch.
3. Make your changes.
4. Submit a pull request.

## 📄 License

A license has not yet been selected. Until a license is added, reuse and redistribution permissions are not granted by this repository.

---

## 👨‍💻 Project Information

**Project:** Global AI Sign Language Translator  
**Initial Focus:** Bangladesh Sign Language (BdSL)  
**Development Area:** Artificial Intelligence, Machine Learning, and Computer Vision

**GitHub Repository:**  
https://github.com/sakib0003/global-sign-language-translator
