# Optical Character Recognition (OCR) Application

Desktop application for optical character recognition (OCR) with a graphical user interface (GUI), support for bundled sample materials or custom user images, and instant clipboard copying of recognized text. The end target of this project is a standalone `.exe` executable (packaged using PyInstaller).

---

## Character Recognition Methods

The application includes / plans 3 independent OCR engines:
1. **Template Matching** – A classical approach that compares cropped character segments against a set of reference character templates (`data/templates/`).
2. **HOG + k-NN** – Numba-accelerated Histogram of Oriented Gradients (HOG) feature extraction combined with a distance-weighted k-Nearest Neighbors (k-NN) classifier trained on all `32×32` images in `data/dataset/` plus `data/templates/` (`scripts/train_hog_knn.py`, cached at `data/models/hog_knn_model.pkl`).
3. **Custom TensorFlow Model + OpenCV** – A custom deep convolutional neural network (CNN) trained in TensorFlow/Keras integrated with OpenCV for document layout analysis, contour detection, and character/line segmentation.

---

## Project Structure

```text
ocr_application/
├── data/
│   ├── samples/                    # Sample images for instant testing
│   │   ├── text_sample.png         # Light-background text sample
│   │   └── text_sample1.png        # Dark-background text sample (terminal screenshot)
│   ├── dataset/                    # 32×32 white-on-black character dataset (Kaggle, git-ignored)
│   ├── templates/                  # Character templates for Template Matching & k-NN (git-ignored)
│   └── models/                     # Trained model weights (k-NN, TensorFlow/Keras)
├── locales/                        # Internationalization / Localization files
│   ├── pl/messages.json            # Polish translations (Default)
│   └── en/messages.json            # English translations
├── src/
│   ├── app/
│   │   ├── config.py               # App configuration, constants, resource paths
│   │   └── gui/
│   │       └── main_window.py      # Main GUI window (image preview, engine selector, language switcher, text copier)
│   ├── core/
│   │   ├── base.py                 # BaseOCREngine abstract base class (unified engine interface)
│   │   ├── evaluator.py            # Character & full-image accuracy evaluation and reporting
│   │   ├── ml_statistics.py        # Statistical ML tests (Shapiro-Wilk, McNemar, Wilcoxon, Kappa, MCC, ECE)
│   │   ├── postprocessor.py        # Shared typographic case, o/O/0, punctuation, and context disambiguation
│   │   └── preprocessor.py         # ImagePreprocessor: vectorized Otsu, layout/character segmentation, normalization
│   ├── engines/
│   │   ├── template_matching.py    # Engine 1: Template Matching
│   │   ├── hog_knn.py              # Engine 2: HOG + k-NN
│   │   └── tf_model.py             # Engine 3: Custom TensorFlow CNN
│   └── utils/
│       ├── helpers.py              # Resource path resolution (compatible with PyInstaller sys._MEIPASS)
│       └── language.py             # Language support manager (PL & EN)
├── tests/
│   ├── test_skeleton.py            # Skeleton / smoke tests
│   ├── test_image_preprocessor.py  # Unit tests for ImagePreprocessor pipeline
│   ├── test_hog_knn.py             # Unit & integration tests for HOG + k-NN engine
│   ├── test_template_matching.py   # Unit & integration tests for Template Matching engine
│   ├── test_postprocessor.py       # Unit tests for case, o/O/0, signs, and path evaluation
│   ├── test_tf_model.py            # Unit & integration tests for TensorFlow CNN pipeline and engine
│   ├── test_ml_statistics.py       # Statistical ML tests (Shapiro-Wilk, McNemar, Wilcoxon, Chi-square, ECE)
│   ├── test_character_accurency.py # Per-character accuracy benchmark & tests
│   └── visualize_methods.py        # Visual inspection of segmentation pipeline (paragraphs, lines, characters, normalization)
├── scripts/
│   ├── build_exe.py                # Automated build script to compile to a standalone .exe
│   ├── generate_templates.py       # Generates normalized 32×32 character templates for OCR engines
│   ├── train_hog_knn.py            # MLOps pipeline script to train and serialize the HOG + k-NN model
│   └── train_tf_model.py           # GPU-ready TensorFlow CNN training pipeline (msharathgowda/ocr-dataset)
├── app.py                          # Main application entry point
├── OCRApplication.spec             # PyInstaller build specification
├── requirements.txt                # Runtime & build dependencies (ONNX Runtime, no TensorFlow)
├── requirements-train.txt          # Training dependencies (TensorFlow, tf2onnx, kagglehub)
├── .gitignore
└── README.md
```

---

## Installation & Setup

### Virtual Environment

`requirements.txt` contains only runtime and build dependencies (using `onnxruntime` instead of TensorFlow to keep installs and builds small). If you also want to train models or download Kaggle datasets, install `requirements-train.txt`.

#### Linux / macOS
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Optional (only needed for model training / ONNX export):
pip install -r requirements-train.txt
```

#### Windows
```cmd
py -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt

REM Optional (only needed for model training / ONNX export):
pip install -r requirements-train.txt
```

### Running the Application
```bash
python app.py
```

### Running Tests
```bash
python -m unittest discover tests
```

### Character Recognition Accuracy Test & Benchmark
To evaluate per-character accuracy percentages, confusion matrices, and comparison tables for all OCR algorithms:
```bash
# Run unit tests with console accuracy report:
python -m unittest tests/test_character_accurency.py

# Or run the benchmark tool directly with formatted console output:
python tests/test_character_accurency.py

# Optional: customize samples per character or evaluate all dataset templates:
python tests/test_character_accurency.py --samples-per-char 5
python tests/test_character_accurency.py --all-samples
```

### Visualizing Preprocessing & Segmentation Pipeline
To visually inspect binarization, paragraph grouping, line isolation, character segmentation, and glyph normalization:
```bash
python tests/visualize_methods.py
```

### Generating Character Templates Dataset
To generate normalized character templates for the Template Matching and HOG + k-NN engines:
```bash
# Generate standard Latin letters (A-Z, a-z):
python scripts/generate_templates.py --letters-only --size 32

# Or generate all standard letters, digits, and punctuation:
python scripts/generate_templates.py --size 32
```
*Note: Generated image files in `data/templates/` are excluded from git via `.gitignore` to keep repository size lean. Run this script whenever you need to produce or refresh templates.*

### Training HOG + k-NN Model
The HOG + k-NN engine uses pre-trained weights serialized to `data/models/hog_knn_model.pkl`. By default, training loads **all** available `32×32` images from `data/dataset/` (`389,765` white-on-black uppercase samples) together with `data/templates/` (`6,428` samples across `102` classes including lowercase, digits, and punctuation):

```bash
# Train on all data/dataset images + data/templates and save to data/models/hog_knn_model.pkl
# (automatically downloads the Kaggle dataset via kagglehub if data/dataset/ is missing):
python scripts/train_hog_knn.py

# Force downloading the latest Kaggle dataset via kagglehub before training:
python scripts/train_hog_knn.py --download-dataset -k 3

# Optional: customize dataset/template directories, sample cap, destination path, or k neighbors:
python scripts/train_hog_knn.py --dataset-dir data/dataset --templates-dir data/templates --output-model data/models/hog_knn_model.pkl -k 3

# Optional: cap external dataset samples for fast experimentation:
python scripts/train_hog_knn.py --max-dataset-samples 10000

# Train with verbose logging:
python scripts/train_hog_knn.py -v
```

The training pipeline automatically:
1. Validates `data/templates/index.json` and loads `data/dataset/character_font/images.npy` + `labels.npy` (or `data/dataset/Images/` fallback) in memory-mapped chunks.
2. Binarizes white-on-black `32×32` glyphs to match inference normalization and extracts `324`-dimensional HOG feature vectors in parallel via Numba.
3. Fits a distance-weighted k-NN classifier (`k=3`, brute-force Euclidean distance for fast BLAS inference in 324D).
4. Executes quality gate verification on sample text (`data/samples/text-sample1.png`).
5. Serializes the trained model artifact to `data/models/hog_knn_model.pkl`.

### Training Custom TensorFlow CNN Model (GPU)
The Custom TensorFlow CNN engine uses a Keras model trained on `data/templates/` (all 102 character classes: uppercase, lowercase, digits, punctuation) combined with the local/Kaggle character dataset (`data/dataset/` or `msharathgowda/ocr-dataset`), normalized identically to `ImagePreprocessor.normalize_character()`.

> **Windows NVIDIA GPU (e.g. RTX 4060) Note:** TensorFlow 2.11+ dropped native Windows GPU support. On Windows, run training inside **WSL2 (Ubuntu)** so `pip install -r requirements-train.txt` installs `tensorflow[and-cuda]` with full RTX 4060 GPU acceleration.

```bash
# Verify GPU / CUDA detection first:
python scripts/train_tf_model.py --check-gpu

# Train on your NVIDIA GPU (enables GPU memory growth and fails fast if no GPU is detected):
python scripts/train_tf_model.py --require-gpu

# Train on GPU with mixed precision (FP16) for faster Tensor Core training:
python scripts/train_tf_model.py --require-gpu --mixed-precision

# Quick smoke test (1 epoch, 500 steps):
python scripts/train_tf_model.py --epochs 1 --steps-per-epoch 500

# Optional: customize epochs, batch size, learning rate, or use an already-downloaded dataset directory:
python scripts/train_tf_model.py --epochs 30 --batch-size 128 --learning-rate 0.001
python scripts/train_tf_model.py --require-gpu --dataset-dir /path/to/ocr-dataset

# Export an already-trained .keras model to .onnx without re-training:
python scripts/train_tf_model.py --export-onnx-only data/models/tf_ocr_model.keras

# Run the TensorFlow pipeline & ML statistical unit tests (uses temporary synthetic data, no Kaggle download):
python -m unittest tests/test_tf_model.py tests/test_ml_statistics.py -v
```

The TensorFlow training pipeline automatically:
1. Configures physical GPU devices with `set_memory_growth(gpu, True)` (and optional `mixed_float16` policy), or explains why GPU wasn't detected (e.g. native Windows vs WSL2).
2. Combines `data/templates/` (102 classes) with `data/dataset/` (`character_font.npz`) or downloads `msharathgowda/ocr-dataset` via `kagglehub`, balancing classes via stratified sampling.
3. Normalizes `32×32` grayscale glyphs to binary white-on-black `[0.0, 1.0]` tensors matching `ImagePreprocessor.normalize_character`.
4. Trains the custom 3-block CNN with `ModelCheckpoint`, `EarlyStopping`, and `ReduceLROnPlateau`.
5. Runs post-training statistical validation (`Shapiro-Wilk`, `Binomial`, `Chi-square`, Macro F1, Cohen's Kappa, MCC, Log Loss, ECE) plus a sample quality check on `data/samples/text-sample1.png`.
6. Saves artifacts to `data/models/tf_ocr_model.keras`, exports an inference-clean `data/models/tf_ocr_model.onnx`, and writes `data/models/tf_ocr_classes.json` and `data/models/tf_ocr_metadata.json`.

---

## Building Standalone Executable (.exe)

To keep the `dist/` bundle small, build from a **clean virtual environment** that has only `requirements.txt` installed (without `tensorflow`, `tf2onnx`, or `kagglehub`). [OCRApplication.spec](file:///home/kost/Projects/ocr_application/OCRApplication.spec) automatically excludes training/test packages, `data/dataset/`, and `.keras`/`.h5` checkpoints, bundling only `locales/`, `data/samples/`, `data/templates/`, and runtime model files (`hog_knn_model.pkl`, `tf_ocr_model.onnx`, `tf_ocr_classes.json`).

Before building for the first time, make sure you have:
1. Generated templates (`python scripts/generate_templates.py --size 32`).
2. Trained the HOG + k-NN model (`python scripts/train_hog_knn.py`).
3. Trained or exported the ONNX CNN model (`data/models/tf_ocr_model.onnx` via `python scripts/train_tf_model.py --export-onnx-only data/models/tf_ocr_model.keras`).

Then create/activate a clean build environment and run [scripts/build_exe.py](file:///home/kost/Projects/ocr_application/scripts/build_exe.py):

#### Linux / macOS
```bash
python3 -m venv .venv-build
source .venv-build/bin/activate
pip install -r requirements.txt
python scripts/build_exe.py
```

#### Windows
```cmd
py -m venv .venv-build
.venv-build\Scripts\activate.bat
pip install -r requirements.txt
python scripts/build_exe.py
```

The output executable along with bundled resources (`data/`, `locales/`, and `_internal/`) will be generated inside the `dist/OCRApplication/` directory.

To run the built application:
- **Linux / macOS:**
  ```bash
  ./dist/OCRApplication/OCRApplication
  ```
- **Windows:**
  ```cmd
  dist\OCRApplication\OCRApplication.exe
  ```

> **Note:** Always run the executable from `dist/OCRApplication/`, not `build/OCRApplication/`. The `build/` directory only contains intermediate PyInstaller build files and does not include the `_internal/` shared libraries.
