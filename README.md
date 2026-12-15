# Optical Character Recognition (OCR) Application

Desktop application for optical character recognition (OCR) with a GUI, bundled sample images, custom image support, clipboard copying, and `.txt` export. Can be packaged as a standalone executable using PyInstaller.

## OCR Engines

1. **Template Matching** – Compares segmented characters against reference templates (`data/templates/`).
2. **HOG + k-NN** – HOG feature extraction with a distance-weighted k-NN classifier (`data/models/hog_knn_model.pkl`).
3. **Custom TensorFlow CNN** – Convolutional neural network exported to ONNX (`data/models/tf_ocr_model.onnx`) for lightweight runtime inference via `onnxruntime`.

## Project Structure

```text
ocr_application/
├── data/
│   ├── samples/            # Sample images
│   ├── dataset/            # Training dataset (git-ignored)
│   ├── templates/          # Generated character templates (git-ignored)
│   ├── models/             # Trained models (hog_knn_model.pkl, tf_ocr_model.onnx, tf_ocr_classes.json)
│   └── output/             # Default folder for saving recognized .txt files
├── locales/                # Translations (pl, en)
├── src/                    # Application source code
├── scripts/                # Training, template generation, and build scripts
├── tests/                  # Unit tests and benchmarks
├── app.py                  # Application entry point
├── OCRApplication.spec     # PyInstaller specification
├── requirements.txt        # Runtime & build dependencies
└── requirements-train.txt  # Optional training dependencies (TensorFlow, tf2onnx, kagglehub)
```

## Setup

### Virtual Environment

`requirements.txt` contains runtime and build dependencies. Install `requirements-train.txt` only if you want to train models or export ONNX.

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows:**
```cmd
py -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
```

### Run the Application
```bash
python app.py
```

### Run Tests
```bash
python -m unittest discover tests
```

## Model Preparation (Optional)

If models are not yet generated:
```bash
# 1. Generate character templates
python scripts/generate_templates.py --size 32

# 2. Train HOG + k-NN model
python scripts/train_hog_knn.py

# 3. Download dataset & train TensorFlow CNN (requires requirements-train.txt)
python scripts/download_tf_dataset.py
python scripts/train_tf_model.py

# Or export an existing .keras model to .onnx
python scripts/train_tf_model.py --export-onnx-only data/models/tf_ocr_model.keras
```

## Building Standalone Executable

Build from a clean environment with only `requirements.txt` installed:

```bash
python scripts/build_exe.py
```

The executable is created in `dist/OCRApplication/`:
- **Linux / macOS:** `./dist/OCRApplication/OCRApplication`
- **Windows:** `dist\OCRApplication\OCRApplication.exe`
