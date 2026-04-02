# Fall Detection System: A Comparative Study

A full-stack, end-to-end Fall Detection System developed to compare the performance of Deep Learning models (VGGNet) against traditional Machine Learning algorithms (Gradient Boosting with HOG features). 

This project aims to detect falls securely, efficiently, and with high reliability. The architecture consists of an interactive React frontend that visualises the analysis, and a FastAPI backend that runs concurrent inferences and uses an ensemble decision-making layer to return the final verdict.

---

## 🚀 Features
- **Concurrent Inference**: Evaluates images simultaneously through VGGNet and Gradient Boosting pipelines.
- **Ensemble Decision Layer**: Implements safety-first logic to resolve disagreements between the two models.
- **Modern Interactive Dashboard**: Premium frontend built using Vite + React, offering a highly responsive user experience.
- **Robust Feature Extraction**: Uses Histogram of Oriented Gradients (HOG) directly via OpenCV, effectively removing external bulky dependencies (like MediaPipe) that crash backend servers.
- **Comparative Research Notebooks**: Easily reproduce model training using the scripts provided in the `research/` directory.

---

## 📂 Project Structure

```
.
├── backend/          # FastAPI server logic and inference engine
├── frontend/         # React + Vite user interface
├── research/         # Model training, experimentation, and dataset splitting scripts
├── models/           # Generated .pkl and .h5 models (Ignored in Git)
├── data/             # Image dataset (Ignored in Git)
└── requirements.txt  # Python backend dependencies
```

---

## ⚙️ Getting Started

### Prerequisites
- **Python 3.9+**
- **Node.js 18+**

### 1. Dataset Preparation
Because datasets and trained models are large, they are excluded from this repository (`.gitignore`). To run the system from scratch, you first need data.
1. Create a `data/images/` directory.
2. Inside `images/`, create `train/`, `val/`, and `test/` folders.
3. Within each of those, create `fall/` and `no_fall/` directories and populate them with your image data.

### 2. Model Training
Once the dataset is populated, you need to generate the machine learning models.
```bash
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. Train and generate the HOG-based Gradient Boosting model
python research/GradientBoosting_HOG.py

# 3. Train and generate the VGGNet deep learning model
python research/VGGNet.py
```
*Wait for both scripts to finish. They will automatically save the necessary `.h5` and `.pkl` files into the `models/` directory.*

### 3. Running the Backend (FastAPI)
The backend loads the trained models and serves the `/predict` API.
```bash
# From the project root directory
python backend/app.py
```
*The backend should now be listening on `http://127.0.0.1:8000`.*

### 4. Running the Frontend (React Vite)
Open a **new terminal window** to start the web dashboard.
```bash
cd frontend
npm install
npm run dev
```
*The web browser will usually open automatically to `http://localhost:5173`.*

---

## 🤔 Troubleshooting

- **Backend crashing on load?** Ensure you have run both `VGGNet.py` and `GradientBoosting_HOG.py` so the `/models` directory is fully populated.
- **Dependency Conflicts:** If you encounter TensorFlow crashing, ensure you are running it in a clean virtual environment and avoid calling Google MediaPipe concurrently.

## 📄 License
This project is for academic/research purposes.
