"""GPU-ready TensorFlow/Keras CNN training pipeline for the OCR Engine.

Downloads (or loads locally) the Kaggle OCR character dataset
(`msharathgowda/ocr-dataset` via `kagglehub`), normalizes grayscale glyph
images to 32x32 white-on-black tensors matching `ImagePreprocessor`, trains a
custom deep CNN with GPU memory growth and optional mixed precision, and saves:
- `data/models/tf_ocr_model.keras`
- `data/models/tf_ocr_classes.json`
- `data/models/tf_ocr_metadata.json`
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import platform
import sys
import time
from typing import Any

import cv2
import numpy as np
import tensorflow as tf

# Ensure project root is in sys.path when executed directly from repository root or scripts/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.ml_statistics import evaluate_model_statistics
from src.core.preprocessor import ImagePreprocessor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("train_tf_model")

DEFAULT_KAGGLE_DATASET = "msharathgowda/ocr-dataset"
DEFAULT_TEMPLATES_DIR = PROJECT_ROOT / "data" / "templates"
DEFAULT_LOCAL_DATASET_DIR = PROJECT_ROOT / "data" / "dataset"
DEFAULT_IMAGE_SIZE: tuple[int, int] = (32, 32)
DEFAULT_MODEL_PATH = PROJECT_ROOT / "data" / "models" / "tf_ocr_model.keras"
DEFAULT_CLASSES_PATH = PROJECT_ROOT / "data" / "models" / "tf_ocr_classes.json"
DEFAULT_METADATA_PATH = PROJECT_ROOT / "data" / "models" / "tf_ocr_metadata.json"

IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".gif"})


@dataclass(frozen=True)
class TrainingConfig:
    """Configuration for the TensorFlow OCR CNN training pipeline."""

    dataset_slug: str = DEFAULT_KAGGLE_DATASET
    dataset_dir: Path | None = None
    templates_dir: Path | None = None
    include_templates: bool = False
    output_model: Path = DEFAULT_MODEL_PATH
    output_classes: Path | None = None
    output_metadata: Path | None = None
    image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE
    batch_size: int = 128
    epochs: int = 30
    steps_per_epoch: int | None = None
    validation_steps: int | None = None
    max_samples_per_class: int | None = None
    min_samples_per_class: int = 0
    learning_rate: float = 1e-3
    validation_split: float = 0.2
    early_stopping_patience: int = 6
    polarity: str = "auto"
    use_augmentation: bool = True
    require_gpu: bool = False
    mixed_precision: bool = False
    cache_dataset: bool = False
    seed: int = 42
    export_onnx_only: Path | None = None
    check_gpu: bool = False
    test_sample: Path | None = None

    def resolved_classes_path(self) -> Path:
        return self.output_classes or self.output_model.with_name("tf_ocr_classes.json")

    def resolved_metadata_path(self) -> Path:
        return self.output_metadata or self.output_model.with_name("tf_ocr_metadata.json")


def configure_gpu(
    require_gpu: bool = False,
    mixed_precision: bool = False,
) -> dict[str, Any]:
    """Configures TensorFlow GPU memory growth and mixed-precision policy.

    Args:
        require_gpu: If True, raises RuntimeError when no physical GPU is detected.
        mixed_precision: If True and a GPU is present, enables `mixed_float16`.

    Returns:
        Dictionary summarizing detected GPU devices, CUDA build info, and active precision policy.
    """
    gpus = tf.config.list_physical_devices("GPU")
    gpu_names: list[str] = []
    built_with_cuda = bool(tf.test.is_built_with_cuda())
    build_info: dict[str, Any] = {}
    try:
        raw_info = tf.sysconfig.get_build_info()
        build_info = {
            "cuda_version": raw_info.get("cuda_version"),
            "cudnn_version": raw_info.get("cudnn_version"),
        }
    except Exception:
        build_info = {}

    for gpu in gpus:
        gpu_names.append(getattr(gpu, "name", str(gpu)))
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as exc:
            logger.warning("Could not set memory growth on %s: %s", gpu, exc)

    os_name = platform.system()
    if not gpus:
        if os_name == "Windows":
            hint = (
                "Native Windows TensorFlow >= 2.11 does not support NVIDIA GPUs (including RTX 4060). "
                "To train on your GPU, run inside WSL2 (Ubuntu) with: pip install -r requirements-train.txt "
                "(which installs tensorflow[and-cuda])."
            )
        elif not built_with_cuda:
            hint = (
                "This TensorFlow build lacks CUDA support. Install GPU wheels with: "
                "pip install 'tensorflow[and-cuda]>=2.16.0'."
            )
        else:
            hint = (
                "Verify NVIDIA drivers (`nvidia-smi`) and CUDA/cuDNN runtime libraries "
                "(or install `pip install 'tensorflow[and-cuda]>=2.16.0'`)."
            )

        if require_gpu:
            raise RuntimeError(
                f"GPU training was requested (--require-gpu), but TensorFlow {tf.__version__} detected "
                f"0 physical GPU devices (built_with_cuda={built_with_cuda}, os={os_name}). {hint}"
            )
        logger.warning("No GPU detected on %s (TF %s, built_with_cuda=%s). %s", os_name, tf.__version__, built_with_cuda, hint)

    if mixed_precision and gpus:
        policy_name = "mixed_float16"
    else:
        if mixed_precision and not gpus:
            logger.warning("Mixed precision requested without GPU; keeping float32 policy.")
        policy_name = "float32"

    tf.keras.mixed_precision.set_global_policy(policy_name)
    active_policy = tf.keras.mixed_precision.global_policy().name

    if gpus:
        logger.info("Configured %d GPU(s) with memory growth: %s (policy=%s)", len(gpus), gpu_names, active_policy)
    else:
        logger.warning("No GPU detected; running on CPU (policy=%s).", active_policy)

    return {
        "tf_version": tf.__version__,
        "os": os_name,
        "built_with_cuda": built_with_cuda,
        "build_info": build_info,
        "gpu_count": len(gpus),
        "gpu_names": gpu_names,
        "mixed_precision": active_policy == "mixed_float16",
        "policy": active_policy,
    }


def download_kaggle_dataset(dataset_slug: str = DEFAULT_KAGGLE_DATASET) -> Path:
    """Downloads the Kaggle OCR dataset via kagglehub and returns its local path."""
    import os

    os.environ.setdefault("KAGGLEHUB_CACHE", str(Path(__file__).resolve().parent.parent / "data" / "dataset"))
    import kagglehub

    logger.info("Downloading Kaggle dataset '%s'...", dataset_slug)
    path = Path(kagglehub.dataset_download(dataset_slug))
    logger.info("Path to dataset files: %s", path)
    return path


def _dir_contains_images(directory: Path) -> bool:
    """Returns True if `directory` directly contains at least one supported image file."""
    if not directory.is_dir():
        return False
    for item in directory.iterdir():
        if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS:
            return True
    return False


def _is_class_root(directory: Path) -> bool:
    """Returns True if `directory` has >= 2 class subdirectories containing images."""
    if not directory.is_dir():
        return False
    class_dirs = [d for d in directory.iterdir() if d.is_dir() and _dir_contains_images(d)]
    return len(class_dirs) >= 2


def discover_dataset_splits(dataset_dir: Path | str) -> tuple[Path, Path | None]:
    """Discovers training (and optional validation/testing) directories in a dataset root.

    Supports both:
    - Explicit split folders (e.g. `training_data/` + `testing_data/` or `train/` + `val/`|`test/`)
    - Single class-root folder containing `<class_label>/*.png` subdirectories.

    Args:
        dataset_dir: Root directory returned by kagglehub or specified by user.

    Returns:
        Tuple of `(train_dir, val_dir)`. `val_dir` is None when a single class root is used
        and should be split via `validation_split`.
    """
    root = Path(dataset_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")

    candidate_roots: list[Path] = [root]
    for child in sorted(root.iterdir()):
        if child.is_dir():
            candidate_roots.append(child)
            for grandchild in sorted(child.iterdir()):
                if grandchild.is_dir():
                    candidate_roots.append(grandchild)

    train_aliases = ("training_data", "train", "training")
    val_aliases = ("validation_data", "validation", "val", "testing_data", "test", "testing")

    for candidate in candidate_roots:
        subdirs = {d.name.lower(): d for d in candidate.iterdir() if d.is_dir()}
        train_match = next((subdirs[a] for a in train_aliases if a in subdirs and _is_class_root(subdirs[a])), None)
        if train_match is not None:
            val_match = next((subdirs[a] for a in val_aliases if a in subdirs and _is_class_root(subdirs[a])), None)
            logger.info("Discovered explicit split folders: train=%s, val=%s", train_match, val_match)
            return train_match, val_match

    for candidate in candidate_roots:
        if _is_class_root(candidate):
            logger.info("Discovered single class-root dataset folder: %s", candidate)
            return candidate, None

    raise RuntimeError(
        f"Could not find class image subdirectories inside '{root}'. "
        "Expected folders named by character class containing PNG/JPG images."
    )


def normalize_glyph_tensor(
    image: tf.Tensor,
    label: tf.Tensor,
    polarity: str = "auto",
    binarize: bool = True,
) -> tuple[tf.Tensor, tf.Tensor]:
    """Scales glyph images to [0.0, 1.0] float32, aligns white-on-black polarity, and binarizes.

    `ImagePreprocessor.normalize_character` outputs binary white foreground (1.0) on black
    background (0.0). In `auto` mode, border pixels (or overall mean when degenerate) are
    checked so dark-on-light images are inverted per-sample in vectorized TensorFlow ops.
    """
    img = tf.cast(image, tf.float32) / 255.0

    if polarity == "black-on-white":
        img = 1.0 - img
    elif polarity == "auto":
        rank = tf.rank(img)
        # Use border pixels (top/bottom/left/right) to detect background intensity robustly
        if rank == 4:
            top = tf.reduce_mean(img[:, 0, :, :], axis=(1, 2), keepdims=True)
            bottom = tf.reduce_mean(img[:, -1, :, :], axis=(1, 2), keepdims=True)
            left = tf.reduce_mean(img[:, :, 0, :], axis=(1, 2), keepdims=True)
            right = tf.reduce_mean(img[:, :, -1, :], axis=(1, 2), keepdims=True)
            border_mean = tf.reshape(0.25 * (top + bottom + left + right), (-1, 1, 1, 1))
            img = tf.where(border_mean > 0.5, 1.0 - img, img)
        else:
            top = tf.reduce_mean(img[0, :, :])
            bottom = tf.reduce_mean(img[-1, :, :])
            left = tf.reduce_mean(img[:, 0, :])
            right = tf.reduce_mean(img[:, -1, :])
            border_mean = 0.25 * (top + bottom + left + right)
            img = tf.where(border_mean > 0.5, 1.0 - img, img)
    elif polarity != "white-on-black":
        raise ValueError(f"Unsupported polarity mode: {polarity!r}")

    img = tf.clip_by_value(img, 0.0, 1.0)
    if binarize:
        # Match ImagePreprocessor.normalize_character (> 100/255 threshold -> binary 0.0 / 1.0)
        img = tf.where(img > (100.0 / 255.0), 1.0, 0.0)
    return img, label


def _tight_crop_and_pad_batch_np(
    images: np.ndarray,
    target_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
    is_foreground: bool = False,
) -> np.ndarray:
    """Normalizes a batch of 2D/3D glyph arrays using ImagePreprocessor.normalize_character."""
    target_h, target_w = target_size
    out = np.empty((len(images), target_h, target_w), dtype=np.uint8)
    for i, img in enumerate(images):
        arr = img[:, :, 0] if img.ndim == 3 else img
        out[i] = ImagePreprocessor.normalize_character(
            arr,
            target_size=(target_w, target_h),
            is_foreground=is_foreground,
        )
    return out


def _load_templates_arrays(
    templates_dir: Path,
    target_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
) -> tuple[np.ndarray, list[str]]:
    """Loads pre-normalized template glyphs from `<templates_dir>/index.json`."""
    index_path = templates_dir / "index.json"
    if not index_path.exists():
        return np.empty((0, target_size[0], target_size[1]), dtype=np.uint8), []

    with open(index_path, "r", encoding="utf-8") as f:
        metadata: list[dict[str, Any]] = json.load(f)

    imgs: list[np.ndarray] = []
    labels: list[str] = []
    target_h, target_w = target_size

    for entry in metadata:
        filename = entry.get("filename")
        char = entry.get("char")
        if not filename or char is None:
            continue
        img_path = templates_dir / filename
        if not img_path.exists():
            continue
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        if img.shape != (target_h, target_w):
            img = ImagePreprocessor.normalize_character(
                img, target_size=(target_w, target_h), is_foreground=True
            )
        else:
            img = np.where(img > 100, 255, 0).astype(np.uint8)
        imgs.append(img)
        labels.append(str(char))

    if not imgs:
        return np.empty((0, target_h, target_w), dtype=np.uint8), []
    return np.stack(imgs), labels


def _find_local_npz_file(root: Path) -> Path | None:
    """Finds `character_font.npz` inside `root` (including nested kagglehub cache directories)."""
    direct = root / "character_font.npz"
    if direct.is_file():
        return direct
    for candidate in sorted(root.rglob("character_font.npz")):
        if candidate.is_file():
            return candidate
    return None


def _load_local_npz_arrays(
    npz_path: Path,
    target_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
    max_samples_per_class: int | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, list[str]]:
    """Loads `character_font.npz` (26 uppercase classes) with stratified per-class sampling."""
    alphabet = [chr(ord("A") + i) for i in range(26)]
    rng = np.random.default_rng(seed)

    with np.load(npz_path) as data:
        imgs_all = data["images"]
        lbls_all = data["labels"]

        selected_indices: list[np.ndarray] = []
        for cls_idx in range(26):
            cls_pos = np.flatnonzero(lbls_all == cls_idx)
            if cls_pos.size == 0:
                continue
            if max_samples_per_class is not None and cls_pos.size > max_samples_per_class:
                cls_pos = rng.choice(cls_pos, size=max_samples_per_class, replace=False)
            selected_indices.append(cls_pos)

        if not selected_indices:
            return np.empty((0, target_size[0], target_size[1]), dtype=np.uint8), []

        idx = np.concatenate(selected_indices)
        rng.shuffle(idx)
        raw_imgs = np.asarray(imgs_all[idx], dtype=np.uint8)
        raw_lbls = np.asarray(lbls_all[idx], dtype=np.int64)

    # Binarize and tight-crop/pad to match ImagePreprocessor.normalize_character at inference
    bin_imgs = np.where(raw_imgs > 100, 255, 0).astype(np.uint8)
    norm_imgs = _tight_crop_and_pad_batch_np(bin_imgs, target_size=target_size, is_foreground=True)
    str_labels = [alphabet[int(c)] for c in raw_lbls]
    return norm_imgs, str_labels


def build_combined_tf_datasets(
    templates_dir: Path | None,
    dataset_dir: Path | None,
    image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
    batch_size: int = 128,
    validation_split: float = 0.2,
    max_samples_per_class: int | None = 1500,
    min_samples_per_class: int = 200,
    cache_dataset: bool = False,
    seed: int = 42,
) -> tuple[tf.data.Dataset, tf.data.Dataset, list[str]] | None:
    """Builds balanced, stratified train/val `tf.data.Dataset` from templates and/or local `.npz`."""
    all_imgs: list[np.ndarray] = []
    all_labels: list[str] = []

    if templates_dir is not None and (templates_dir / "index.json").exists():
        tpl_imgs, tpl_lbls = _load_templates_arrays(templates_dir, target_size=image_size)
        if len(tpl_imgs) > 0:
            logger.info("Loaded %d normalized glyphs from templates (%s).", len(tpl_imgs), templates_dir)
            all_imgs.append(tpl_imgs)
            all_labels.extend(tpl_lbls)

    if dataset_dir is not None and dataset_dir.exists():
        npz_path = _find_local_npz_file(dataset_dir)
        if npz_path is not None:
            npz_imgs, npz_lbls = _load_local_npz_arrays(
                npz_path,
                target_size=image_size,
                max_samples_per_class=max_samples_per_class,
                seed=seed,
            )
            if len(npz_imgs) > 0:
                logger.info("Loaded %d normalized glyphs from %s.", len(npz_imgs), npz_path)
                all_imgs.append(npz_imgs)
                all_labels.extend(npz_lbls)

    if not all_imgs:
        return None

    images_np = np.concatenate(all_imgs, axis=0)
    class_names = sorted(set(all_labels))
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    labels_np = np.array([class_to_idx[c] for c in all_labels], dtype=np.int32)

    # Stratified train / val split BEFORE oversampling so validation stays leak-free
    rng = np.random.default_rng(seed)
    train_idx_parts: list[np.ndarray] = []
    val_idx_parts: list[np.ndarray] = []
    for cls_idx in range(len(class_names)):
        cls_pos = np.flatnonzero(labels_np == cls_idx)
        rng.shuffle(cls_pos)
        if max_samples_per_class is not None and cls_pos.size > max_samples_per_class:
            cls_pos = cls_pos[:max_samples_per_class]
        n_val = max(1, int(round(cls_pos.size * validation_split))) if cls_pos.size >= 2 else 0
        val_idx_parts.append(cls_pos[:n_val])
        train_pos = cls_pos[n_val:]
        if min_samples_per_class > 0 and 0 < train_pos.size < min_samples_per_class:
            reps = int(np.ceil(min_samples_per_class / train_pos.size))
            train_pos = np.tile(train_pos, reps)[:min_samples_per_class]
        train_idx_parts.append(train_pos)

    train_idx = np.concatenate([p for p in train_idx_parts if p.size > 0])
    val_idx = np.concatenate([p for p in val_idx_parts if p.size > 0])
    rng.shuffle(train_idx)

    x_train = (images_np[train_idx].astype(np.float32) / 255.0)[..., np.newaxis]
    y_train = labels_np[train_idx]
    x_val = (images_np[val_idx].astype(np.float32) / 255.0)[..., np.newaxis]
    y_val = labels_np[val_idx]

    train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train))
    train_ds = train_ds.shuffle(buffer_size=min(len(x_train), 50000), seed=seed, reshuffle_each_iteration=True)
    train_ds = train_ds.batch(batch_size)
    val_ds = tf.data.Dataset.from_tensor_slices((x_val, y_val)).batch(batch_size)

    if cache_dataset:
        train_ds = train_ds.cache()
        val_ds = val_ds.cache()

    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(tf.data.AUTOTUNE)

    logger.info(
        "Prepared combined tf.data pipelines: %d classes | train=%d samples | val=%d samples",
        len(class_names),
        len(x_train),
        len(x_val),
    )
    return train_ds, val_ds, class_names


def build_tf_datasets(
    dataset_dir: Path | str,
    image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
    batch_size: int = 128,
    validation_split: float = 0.2,
    polarity: str = "auto",
    cache_dataset: bool = False,
    seed: int = 42,
) -> tuple[tf.data.Dataset, tf.data.Dataset, list[str]]:
    """Builds high-throughput `tf.data.Dataset` pipelines for training and validation.

    Args:
        dataset_dir: Root directory containing the OCR dataset.
        image_size: Target `(height, width)` for character images.
        batch_size: Mini-batch size.
        validation_split: Fraction of training samples reserved for validation when no
            explicit validation directory is present.
        polarity: Foreground polarity alignment (`'auto'`, `'white-on-black'`, `'black-on-white'`).
        cache_dataset: Whether to cache normalized batches in memory.
        seed: Random seed for reproducible shuffling and splitting.

    Returns:
        Tuple of `(train_dataset, val_dataset, class_names)`.
    """
    train_dir, val_dir = discover_dataset_splits(dataset_dir)

    if val_dir is not None:
        train_ds = tf.keras.utils.image_dataset_from_directory(
            train_dir,
            labels="inferred",
            label_mode="int",
            color_mode="grayscale",
            batch_size=batch_size,
            image_size=image_size,
            shuffle=True,
            seed=seed,
        )
        class_names = list(train_ds.class_names)
        val_ds = tf.keras.utils.image_dataset_from_directory(
            val_dir,
            labels="inferred",
            label_mode="int",
            class_names=class_names,
            color_mode="grayscale",
            batch_size=batch_size,
            image_size=image_size,
            shuffle=False,
        )
    else:
        train_ds, val_ds = tf.keras.utils.image_dataset_from_directory(
            train_dir,
            labels="inferred",
            label_mode="int",
            color_mode="grayscale",
            batch_size=batch_size,
            image_size=image_size,
            shuffle=True,
            seed=seed,
            validation_split=validation_split,
            subset="both",
        )
        class_names = list(train_ds.class_names)

    def _preprocess(img: tf.Tensor, lbl: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        return normalize_glyph_tensor(img, lbl, polarity=polarity)

    train_ds = train_ds.map(_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    val_ds = val_ds.map(_preprocess, num_parallel_calls=tf.data.AUTOTUNE)

    if cache_dataset:
        train_ds = train_ds.cache()
        val_ds = val_ds.cache()

    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(tf.data.AUTOTUNE)

    logger.info("Prepared tf.data pipelines for %d character classes: %s", len(class_names), class_names)
    return train_ds, val_ds, class_names


def build_ocr_cnn_model(
    num_classes: int,
    image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
    learning_rate: float = 1e-3,
    use_augmentation: bool = True,
) -> tf.keras.Model:
    """Builds and compiles a custom CNN tailored for 32x32 grayscale character recognition.

    Args:
        num_classes: Number of target character classes.
        image_size: Input spatial dimensions `(height, width)`.
        learning_rate: Initial Adam optimizer learning rate.
        use_augmentation: Whether to include training-only affine augmentation layers.

    Returns:
        Compiled `tf.keras.Model`.
    """
    if num_classes < 2:
        raise ValueError(f"num_classes must be >= 2, got {num_classes}.")

    inputs = tf.keras.Input(shape=(image_size[0], image_size[1], 1), name="glyph_input")
    x = inputs

    if use_augmentation:
        x = tf.keras.Sequential(
            [
                tf.keras.layers.RandomRotation(0.05, fill_mode="constant", fill_value=0.0),
                tf.keras.layers.RandomTranslation(0.06, 0.06, fill_mode="constant", fill_value=0.0),
                tf.keras.layers.RandomZoom(0.08, fill_mode="constant", fill_value=0.0),
            ],
            name="glyph_augmentation",
        )(x)

    # Convolutional feature extractor (32 -> 64 -> 128 filters)
    for block_idx, (filters, drop_rate) in enumerate(((32, 0.15), (64, 0.20)), start=1):
        x = tf.keras.layers.Conv2D(
            filters, kernel_size=3, padding="same", use_bias=False, name=f"block{block_idx}_conv1"
        )(x)
        x = tf.keras.layers.BatchNormalization(name=f"block{block_idx}_bn1")(x)
        x = tf.keras.layers.ReLU(name=f"block{block_idx}_relu1")(x)

        x = tf.keras.layers.Conv2D(
            filters, kernel_size=3, padding="same", use_bias=False, name=f"block{block_idx}_conv2"
        )(x)
        x = tf.keras.layers.BatchNormalization(name=f"block{block_idx}_bn2")(x)
        x = tf.keras.layers.ReLU(name=f"block{block_idx}_relu2")(x)

        x = tf.keras.layers.MaxPooling2D(pool_size=2, name=f"block{block_idx}_pool")(x)
        x = tf.keras.layers.Dropout(drop_rate, name=f"block{block_idx}_drop")(x)

    x = tf.keras.layers.Conv2D(
        128, kernel_size=3, padding="same", use_bias=False, name="block3_conv1"
    )(x)
    x = tf.keras.layers.BatchNormalization(name="block3_bn1")(x)
    x = tf.keras.layers.ReLU(name="block3_relu1")(x)
    x = tf.keras.layers.MaxPooling2D(pool_size=2, name="block3_pool")(x)
    x = tf.keras.layers.Dropout(0.25, name="block3_drop")(x)

    x = tf.keras.layers.Flatten(name="flatten")(x)
    x = tf.keras.layers.Dense(256, use_bias=False, name="fc1")(x)
    x = tf.keras.layers.BatchNormalization(name="fc1_bn")(x)
    x = tf.keras.layers.ReLU(name="fc1_relu")(x)
    x = tf.keras.layers.Dropout(0.4, name="fc1_drop")(x)

    # Keep logits/probabilities in float32 for mixed_float16 numerical stability
    outputs = tf.keras.layers.Dense(
        num_classes,
        activation="softmax",
        dtype="float32",
        name="class_probs",
    )(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="ocr_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    return model


def _strip_augmentation_for_inference(model: tf.keras.Model) -> tf.keras.Model:
    """Returns an inference-clean model without training-only random augmentation layers."""
    layer_names = {layer.name for layer in model.layers}
    if "glyph_augmentation" not in layer_names:
        return model

    input_shape = model.input_shape[1:3]
    num_classes = int(model.output_shape[-1])
    clean_model = build_ocr_cnn_model(
        num_classes=num_classes,
        image_size=(int(input_shape[0]), int(input_shape[1])),
        use_augmentation=False,
    )
    src_layers = {layer.name: layer for layer in model.layers}
    for dst_layer in clean_model.layers:
        if dst_layer.name in src_layers and dst_layer.weights:
            dst_layer.set_weights(src_layers[dst_layer.name].get_weights())
    return clean_model


def export_onnx_model(model: tf.keras.Model, onnx_path: Path) -> Path:
    """Exports a trained Keras model to ONNX format for lightweight runtime inference."""
    try:
        import tf2onnx
    except ImportError as exc:
        raise RuntimeError(
            "tf2onnx is required to export ONNX models. Install training dependencies: pip install -r requirements-train.txt"
        ) from exc

    export_model = _strip_augmentation_for_inference(model)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    input_shape = tuple(export_model.input_shape)
    input_spec = tf.TensorSpec(
        shape=(None, *(int(dim) for dim in input_shape[1:])),
        dtype=tf.float32,
        name="glyph_input",
    )
    infer_fn = tf.function(
        lambda x: export_model(x, training=False),
        input_signature=[input_spec],
    )
    tf2onnx.convert.from_function(
        infer_fn,
        input_signature=[input_spec],
        opset=13,
        output_path=str(onnx_path),
    )
    logger.info("Exported ONNX model to %s", onnx_path)
    return onnx_path


def save_training_artifacts(
    model: tf.keras.Model,
    class_names: list[str],
    config: TrainingConfig,
    metadata: dict[str, Any],
) -> None:
    """Persists the trained Keras model, ONNX export, class mapping JSON, and training metadata."""
    classes_path = config.resolved_classes_path()
    metadata_path = config.resolved_metadata_path()

    config.output_model.parent.mkdir(parents=True, exist_ok=True)
    classes_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    model.save(config.output_model)

    onnx_path = config.output_model.with_suffix(".onnx")
    try:
        export_onnx_model(model, onnx_path)
    except Exception as exc:
        logger.warning("Skipping ONNX export (%s): %s", onnx_path, exc)

    with open(classes_path, "w", encoding="utf-8") as f:
        json.dump(class_names, f, ensure_ascii=False, indent=2)

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    logger.info("Saved model artifact to %s", config.output_model)
    logger.info("Saved class mapping (%d classes) to %s", len(class_names), classes_path)
    logger.info("Saved training metadata to %s", metadata_path)


def _resolve_datasets(config: TrainingConfig) -> tuple[tf.data.Dataset, tf.data.Dataset, list[str]]:
    """Selects combined templates+npz pipeline when configured/available, or folder pipeline."""
    dataset_path: Path | None = Path(config.dataset_dir) if config.dataset_dir is not None else None
    templates_path: Path | None = None
    if config.templates_dir is not None:
        templates_path = Path(config.templates_dir)
    elif config.include_templates and (DEFAULT_TEMPLATES_DIR / "index.json").exists():
        templates_path = DEFAULT_TEMPLATES_DIR

    if dataset_path is None and DEFAULT_LOCAL_DATASET_DIR.exists():
        if _find_local_npz_file(DEFAULT_LOCAL_DATASET_DIR) is not None:
            dataset_path = DEFAULT_LOCAL_DATASET_DIR

    has_npz = dataset_path is not None and _find_local_npz_file(dataset_path) is not None
    if templates_path is not None or has_npz:
        combined = build_combined_tf_datasets(
            templates_dir=templates_path,
            dataset_dir=dataset_path,
            image_size=config.image_size,
            batch_size=config.batch_size,
            validation_split=config.validation_split,
            max_samples_per_class=config.max_samples_per_class,
            min_samples_per_class=config.min_samples_per_class,
            cache_dataset=config.cache_dataset,
            seed=config.seed,
        )
        if combined is not None:
            return combined

    if dataset_path is None:
        raise FileNotFoundError(
            f"No local dataset found in {DEFAULT_DATASET_DIR}. "
            "Run `python scripts/download_tf_dataset.py` first or pass `--dataset-dir`."
        )

    return build_tf_datasets(
        dataset_dir=dataset_path,
        image_size=config.image_size,
        batch_size=config.batch_size,
        validation_split=config.validation_split,
        polarity=config.polarity,
        cache_dataset=config.cache_dataset,
        seed=config.seed,
    )


def _run_sample_quality_check(
    model_path: Path,
    classes_path: Path,
    sample_path: Path,
) -> dict[str, Any] | None:
    """Runs post-training OCR recognition on a sample image and logs accuracy if ground truth exists."""
    if not sample_path.exists():
        return None
    try:
        from src.engines.tf_model import TensorFlowOCR

        engine = TensorFlowOCR(model_path=model_path, classes_path=classes_path)
        recognized = engine.recognize(sample_path)
        result: dict[str, Any] = {
            "sample_path": str(sample_path),
            "recognized_text": recognized,
        }
        gt_path = sample_path.with_suffix(".txt")
        if gt_path.exists():
            expected = gt_path.read_text(encoding="utf-8").strip()
            exp_flat = " ".join(expected.split())
            rec_flat = " ".join(recognized.split())
            matches = sum(a == b for a, b in zip(exp_flat, rec_flat))
            char_acc = matches / max(len(exp_flat), len(rec_flat), 1)
            result["expected_text"] = expected
            result["char_match_ratio"] = round(char_acc, 4)
            logger.info(
                "Sample check (%s) | char_match=%.1f%% | predicted=%r",
                sample_path.name,
                char_acc * 100.0,
                recognized,
            )
        else:
            logger.info("Sample check (%s) | predicted=%r", sample_path.name, recognized)
        return result
    except Exception as exc:
        logger.warning("Post-training sample check failed: %s", exc)
        return None


def train_tf_model(config: TrainingConfig) -> dict[str, Any]:
    """Executes the full TensorFlow OCR training pipeline and saves artifacts.

    Args:
        config: `TrainingConfig` specifying dataset, hyperparameters, GPU, and output paths.

    Returns:
        Dictionary containing validation metrics, GPU diagnostics, and artifact paths.
    """
    t_start = time.perf_counter()
    tf.keras.utils.set_random_seed(config.seed)

    gpu_info = configure_gpu(
        require_gpu=config.require_gpu,
        mixed_precision=config.mixed_precision,
    )

    train_ds, val_ds, class_names = _resolve_datasets(config)

    model = build_ocr_cnn_model(
        num_classes=len(class_names),
        image_size=config.image_size,
        learning_rate=config.learning_rate,
        use_augmentation=config.use_augmentation,
    )

    config.output_model.parent.mkdir(parents=True, exist_ok=True)
    callbacks: list[tf.keras.callbacks.Callback] = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(config.output_model),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            mode="max",
            patience=config.early_stopping_patience,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    logger.info(
        "Starting training for up to %d epochs (batch_size=%d, steps_per_epoch=%s)...",
        config.epochs,
        config.batch_size,
        config.steps_per_epoch,
    )
    fit_kwargs: dict[str, Any] = {
        "validation_data": val_ds,
        "epochs": config.epochs,
        "callbacks": callbacks,
    }
    if config.steps_per_epoch is not None:
        train_ds = train_ds.repeat()
        fit_kwargs["steps_per_epoch"] = config.steps_per_epoch
    if config.validation_steps is not None:
        fit_kwargs["validation_steps"] = config.validation_steps

    history = model.fit(train_ds, **fit_kwargs)

    # Single vectorized pass over validation dataset (avoids redundant model.evaluate pass)
    y_true_parts: list[np.ndarray] = []
    y_prob_parts: list[np.ndarray] = []
    val_iter = val_ds.take(config.validation_steps) if config.validation_steps is not None else val_ds
    for batch_x, batch_y in val_iter:
        y_true_parts.append(batch_y.numpy())
        y_prob_parts.append(model(batch_x, training=False).numpy())

    y_true_val = np.concatenate(y_true_parts, axis=0) if y_true_parts else np.empty((0,), dtype=np.int64)
    y_prob_val = np.concatenate(y_prob_parts, axis=0) if y_prob_parts else np.empty((0, len(class_names)), dtype=np.float32)
    y_pred_val = np.argmax(y_prob_val, axis=1) if y_prob_val.size else np.empty((0,), dtype=np.int64)

    if y_true_val.size > 0:
        val_accuracy = float(np.mean(y_pred_val == y_true_val))
        clipped_probs = np.clip(y_prob_val[np.arange(len(y_true_val)), y_true_val], 1e-7, 1.0)
        val_loss = float(-np.mean(np.log(clipped_probs)))
    else:
        val_accuracy = 0.0
        val_loss = 0.0

    val_acc_hist = history.history.get("val_accuracy", [])
    train_acc_hist = history.history.get("accuracy", [])
    train_loss_hist = history.history.get("loss", [])
    best_epoch_idx = int(np.argmax(val_acc_hist)) if val_acc_hist else -1
    best_train_acc = float(train_acc_hist[best_epoch_idx]) if train_acc_hist and best_epoch_idx >= 0 else None
    best_train_loss = float(train_loss_hist[best_epoch_idx]) if train_loss_hist and best_epoch_idx >= 0 else None

    stat_report_dict: dict[str, Any] | None = None
    if y_true_val.size > 0:
        stat_report = evaluate_model_statistics(
            model_name="TensorFlow Custom Model",
            y_true=y_true_val,
            y_pred=y_pred_val,
            y_prob=y_prob_val,
            num_classes=len(class_names),
            train_accuracy=best_train_acc,
            val_accuracy=float(val_accuracy),
            train_loss=best_train_loss,
            val_loss=float(val_loss),
        )
        stat_report_dict = stat_report.to_dict()
        logger.info("\n%s", stat_report.format_console_summary())

    elapsed_sec = time.perf_counter() - t_start

    serializable_cfg = {
        k: (str(v) if isinstance(v, Path) else list(v) if isinstance(v, tuple) else v)
        for k, v in asdict(config).items()
    }
    metadata: dict[str, Any] = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(elapsed_sec, 2),
        "epochs_completed": len(history.history.get("loss", [])),
        "num_classes": len(class_names),
        "image_size": list(config.image_size),
        "val_loss": float(val_loss),
        "val_accuracy": float(val_accuracy),
        "gpu_info": gpu_info,
        "statistical_evaluation": stat_report_dict,
        "config": serializable_cfg,
    }

    save_training_artifacts(
        model=model,
        class_names=class_names,
        config=config,
        metadata=metadata,
    )

    if config.test_sample is not None:
        sample_result = _run_sample_quality_check(
            model_path=config.output_model,
            classes_path=config.resolved_classes_path(),
            sample_path=Path(config.test_sample),
        )
        if sample_result is not None:
            metadata["sample_quality_check"] = sample_result

    logger.info(
        "Training finished in %.2fs | val_accuracy=%.4f | val_loss=%.4f",
        elapsed_sec,
        val_accuracy,
        val_loss,
    )
    return metadata


def parse_args(argv: list[str] | None = None) -> TrainingConfig:
    """Parses CLI arguments into a `TrainingConfig`."""
    parser = argparse.ArgumentParser(
        description="Train custom TensorFlow CNN OCR model on templates + Kaggle character datasets."
    )
    parser.add_argument(
        "--dataset-slug",
        default=DEFAULT_KAGGLE_DATASET,
        help=f"Kaggle dataset slug (default: {DEFAULT_KAGGLE_DATASET}).",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Optional local dataset directory (skips kagglehub download when provided).",
    )
    parser.add_argument(
        "--templates-dir",
        type=Path,
        default=None,
        help="Optional character templates directory (defaults to data/templates when present).",
    )
    parser.add_argument(
        "--no-templates",
        action="store_true",
        help="Exclude data/templates classes and train only on the external dataset.",
    )
    parser.add_argument(
        "--output-model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help=f"Output Keras model path (default: {DEFAULT_MODEL_PATH}).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=30,
        help="Maximum training epochs (default: 30).",
    )
    parser.add_argument(
        "--steps-per-epoch",
        type=int,
        default=None,
        help="Optional cap on training steps per epoch (useful for quick test runs).",
    )
    parser.add_argument(
        "--validation-steps",
        type=int,
        default=None,
        help="Optional cap on validation steps.",
    )
    parser.add_argument(
        "--max-samples-per-class",
        type=int,
        default=1500,
        help="Maximum samples per class from large datasets for balanced training (default: 1500).",
    )
    parser.add_argument(
        "--min-samples-per-class",
        type=int,
        default=200,
        help="Minimum training samples per class via repetition of rare classes (default: 200).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Training mini-batch size (default: 128).",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-3,
        help="Initial Adam learning rate (default: 1e-3).",
    )
    parser.add_argument(
        "--validation-split",
        type=float,
        default=0.2,
        help="Validation split fraction when dataset has no explicit test/val split (default: 0.2).",
    )
    parser.add_argument(
        "--polarity",
        choices=("auto", "white-on-black", "black-on-white"),
        default="auto",
        help="Glyph polarity alignment mode (default: auto).",
    )
    parser.add_argument(
        "--no-augmentation",
        action="store_true",
        help="Disable affine data augmentation layers during training.",
    )
    parser.add_argument(
        "--require-gpu",
        action="store_true",
        help="Fail immediately if TensorFlow cannot detect a physical GPU.",
    )
    parser.add_argument(
        "--mixed-precision",
        action="store_true",
        help="Enable mixed_float16 policy on GPU for faster Tensor Core training.",
    )
    parser.add_argument(
        "--cache-dataset",
        action="store_true",
        help="Cache normalized dataset batches in RAM between epochs.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    parser.add_argument(
        "--export-onnx-only",
        type=Path,
        default=None,
        help="Convert an existing .keras model to .onnx without training.",
    )
    parser.add_argument(
        "--check-gpu",
        action="store_true",
        help="Print TensorFlow GPU/CUDA diagnostics and exit.",
    )
    parser.add_argument(
        "--test-sample",
        type=Path,
        default=PROJECT_ROOT / "data" / "samples" / "text-sample1.png",
        help="Optional sample image path for post-training recognition check.",
    )

    args = parser.parse_args(argv)
    return TrainingConfig(
        dataset_slug=args.dataset_slug,
        dataset_dir=args.dataset_dir,
        templates_dir=args.templates_dir,
        include_templates=not args.no_templates,
        output_model=args.output_model,
        epochs=args.epochs,
        steps_per_epoch=args.steps_per_epoch,
        validation_steps=args.validation_steps,
        max_samples_per_class=args.max_samples_per_class,
        min_samples_per_class=args.min_samples_per_class,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        validation_split=args.validation_split,
        polarity=args.polarity,
        use_augmentation=not args.no_augmentation,
        require_gpu=args.require_gpu,
        mixed_precision=args.mixed_precision,
        cache_dataset=args.cache_dataset,
        seed=args.seed,
        export_onnx_only=args.export_onnx_only,
        check_gpu=args.check_gpu,
        test_sample=args.test_sample,
    )


def main() -> int:
    config = parse_args()
    if config.check_gpu:
        info = configure_gpu(require_gpu=config.require_gpu, mixed_precision=config.mixed_precision)
        print(json.dumps(info, indent=2))
        return 0
    if config.export_onnx_only is not None:
        keras_path = Path(config.export_onnx_only)
        model = tf.keras.models.load_model(keras_path, compile=False)
        onnx_path = (
            config.output_model.with_suffix(".onnx")
            if config.output_model != DEFAULT_MODEL_PATH
            else keras_path.with_suffix(".onnx")
        )
        export_onnx_model(model, onnx_path)
        return 0
    train_tf_model(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
