from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from src.core.base import BaseOCREngine
from src.core.postprocessor import (
    compute_line_typography,
    disambiguate_character,
    disambiguate_line_context,
)
from src.core.preprocessor import ImagePreprocessor
from src.utils.helpers import get_resource_path

logger = logging.getLogger(__name__)


class TensorFlowOCR(BaseOCREngine):
    """OCR engine based on a custom CNN model (ONNX Runtime inference, optional Keras fallback) and OpenCV."""

    DEFAULT_NORMALIZED_SIZE: tuple[int, int] = (32, 32)
    DEFAULT_MODEL_RELATIVE_PATH: str = "data/models/tf_ocr_model.onnx"
    FALLBACK_KERAS_RELATIVE_PATH: str = "data/models/tf_ocr_model.keras"
    DEFAULT_CLASSES_FILENAME: str = "tf_ocr_classes.json"

    def __init__(
        self,
        model_path: Path | str | None = None,
        classes_path: Path | str | None = None,
    ) -> None:
        """Initializes the CNN OCR Engine.

        Args:
            model_path: Optional path to a saved `.onnx` (preferred) or `.keras` model artifact.
                Defaults to `data/models/tf_ocr_model.onnx` (falling back to `.keras` if present).
            classes_path: Optional path to the JSON file storing ordered class labels.
                Defaults to `tf_ocr_classes.json` alongside `model_path`.
        """
        super().__init__(name="TensorFlow Custom Model")
        self.model_path = Path(model_path) if model_path else None
        self.classes_path = Path(classes_path) if classes_path else None

        self.model: Any = None
        self._session: Any = None
        self._input_name: str | None = None
        self._backend: str | None = None
        self.class_names: list[str] = []
        self.is_trained: bool = False

        self._initialize_model()

    @property
    def is_ready(self) -> bool:
        """Returns True if the model and class mapping are loaded and ready for inference."""
        has_model = self._session is not None or self.model is not None
        return self.is_trained and has_model and len(self.class_names) > 0

    def _initialize_model(self) -> None:
        """Loads the model from `model_path` or the default artifact location if present."""
        if self.model_path is not None:
            if self.model_path.exists():
                try:
                    self.load(self.model_path, self.classes_path)
                    return
                except Exception as exc:
                    logger.warning("Failed to load CNN model from %s: %s.", self.model_path, exc)
            else:
                logger.info("Configured CNN model not found at %s.", self.model_path)
            return

        for rel_path in (self.DEFAULT_MODEL_RELATIVE_PATH, self.FALLBACK_KERAS_RELATIVE_PATH):
            candidate = get_resource_path(rel_path)
            if candidate.exists():
                try:
                    self.load(candidate, self.classes_path)
                    return
                except Exception as exc:
                    logger.warning("Failed to load default CNN model from %s: %s.", candidate, exc)

        logger.info(
            "No pre-trained CNN model found at %s. Run scripts/train_tf_model.py to train.",
            get_resource_path(self.DEFAULT_MODEL_RELATIVE_PATH),
        )

    def load(
        self,
        model_path: Path | str,
        classes_path: Path | str | None = None,
    ) -> None:
        """Loads a saved ONNX (or Keras) model and its ordered class label list from disk.

        Args:
            model_path: Path to the `.onnx` or `.keras` model file.
            classes_path: Optional path to `tf_ocr_classes.json`. If omitted, looks next to `model_path`.
        """
        m_path = Path(model_path)
        if not m_path.exists():
            raise FileNotFoundError(f"CNN model file not found at {m_path}")

        c_path = Path(classes_path) if classes_path else m_path.with_name(self.DEFAULT_CLASSES_FILENAME)
        if not c_path.exists():
            raise FileNotFoundError(f"Class mapping file not found at {c_path}")

        with open(c_path, "r", encoding="utf-8") as f:
            loaded_classes = json.load(f)

        if not isinstance(loaded_classes, list) or not loaded_classes:
            raise ValueError(f"Invalid or empty class mapping in {c_path}")

        if m_path.suffix.lower() == ".onnx":
            import onnxruntime as ort

            self._session = ort.InferenceSession(str(m_path), providers=["CPUExecutionProvider"])
            self._input_name = self._session.get_inputs()[0].name
            self.model = None
            self._backend = "onnx"
        else:
            import tensorflow as tf

            self.model = tf.keras.models.load_model(m_path, compile=False)
            self._session = None
            self._input_name = None
            self._backend = "keras"

        self.class_names = [str(c) for c in loaded_classes]
        self.model_path = m_path
        self.classes_path = c_path
        self.is_trained = True

    def _prepare_glyph_batch(self, normalized_glyphs: list[np.ndarray]) -> np.ndarray:
        """Converts normalized 32x32 uint8 glyphs into a `(N, 32, 32, 1)` float32 tensor in `[0.0, 1.0]`."""
        batch = np.stack(normalized_glyphs).astype(np.float32) / 255.0
        if batch.ndim == 3:
            batch = np.expand_dims(batch, axis=-1)
        return batch

    def _predict_batch(self, batch: np.ndarray, batch_size: int = 256) -> list[str]:
        """Runs batched inference and maps predicted class indices to character labels."""
        if batch.shape[0] == 0:
            return []

        if self._backend == "onnx":
            prob_chunks = [
                self._session.run(None, {self._input_name: batch[i : i + batch_size]})[0]
                for i in range(0, batch.shape[0], batch_size)
            ]
            probs = np.concatenate(prob_chunks, axis=0) if len(prob_chunks) > 1 else prob_chunks[0]
        else:
            prob_chunks = [
                self.model(batch[i : i + batch_size], training=False).numpy()
                for i in range(0, batch.shape[0], batch_size)
            ]
            probs = np.concatenate(prob_chunks, axis=0) if len(prob_chunks) > 1 else prob_chunks[0]

        indices = np.argmax(probs, axis=1)
        return [self.class_names[int(idx)] for idx in indices]

    def predict_glyph(self, glyph_crop: np.ndarray) -> str:
        """Predicts the character for a single glyph crop.

        Args:
            glyph_crop: 2D binary/grayscale numpy array of a character glyph.

        Returns:
            Predicted character string.
        """
        if not self.is_ready:
            raise RuntimeError("TensorFlow CNN model is not trained or loaded.")

        normalized = ImagePreprocessor.normalize_character(
            glyph_crop,
            target_size=self.DEFAULT_NORMALIZED_SIZE,
            is_foreground=False,
        )
        batch = self._prepare_glyph_batch([normalized])
        return self._predict_batch(batch, batch_size=1)[0]

    @staticmethod
    def _has_closed_loop(glyph: np.ndarray) -> bool:
        """Returns True if the binary glyph contour hierarchy contains at least one inner hole."""
        _, hierarchy = cv2.findContours(glyph.copy(), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is None:
            return False
        return any(h[2] != -1 for h in hierarchy[0])

    def recognize(self, image: Any) -> str:
        """Processes the input image and returns the recognized text.

        Args:
            image: Input image as numpy ndarray, PIL.Image, or file path.

        Returns:
            Recognized text string, or diagnostic message if uninitialized/invalid.
        """
        if image is None:
            return "[TensorFlow CNN: Recognition output in development]"

        if isinstance(image, (str, Path)):
            path = Path(image)
            if not path.is_file():
                return "[TensorFlow CNN: Invalid image format]"
            try:
                with Image.open(path) as img:
                    image = np.asarray(img.convert("RGB"))
            except (OSError, ValueError):
                return "[TensorFlow CNN: Invalid image format]"

        if isinstance(image, Image.Image):
            image = np.array(image)

        if not isinstance(image, np.ndarray):
            return "[TensorFlow CNN: Invalid image format]"

        if not self.is_ready:
            return "[TensorFlow CNN: Model not trained or initialized]"

        # Step 1: Preprocessing & Binarization
        gray = ImagePreprocessor.to_grayscale(image)
        binary = ImagePreprocessor.otsu(gray)
        fg_mask = ImagePreprocessor.invert_to_foreground_mask(binary)

        # Step 2: Hierarchical Layout Segmentation
        paragraphs = ImagePreprocessor.segment_paragraphs(fg_mask)
        if not paragraphs:
            return ""

        normalized_glyphs: list[np.ndarray] = []
        char_locations: list[tuple[int, int, bool]] = []
        char_meta: list[tuple[tuple[int, int, int, int], Any, bool]] = []

        for p_idx, para in enumerate(paragraphs):
            para_crop = para["crop"]
            h_profile = np.sum(para_crop > 0, axis=1)
            raw_lines = ImagePreprocessor.find_projection_profile_segments(
                h_profile,
                threshold=0,
                min_size=5,
                min_gap=1,
            )
            if not raw_lines:
                continue

            for l_idx, (y_s, y_e) in enumerate(raw_lines):
                line_slice = para_crop[y_s:y_e, :]
                chars = ImagePreprocessor.segment_characters_and_spaces(line_slice)
                if not chars:
                    continue

                typo = compute_line_typography([c["bbox"] for c in chars], line_slice.shape[0])

                for char_dict in chars:
                    glyph_crop = char_dict["crop"]
                    normalized = ImagePreprocessor.normalize_character(
                        glyph_crop,
                        target_size=self.DEFAULT_NORMALIZED_SIZE,
                        is_foreground=True,
                    )
                    normalized_glyphs.append(normalized)
                    char_locations.append((p_idx, l_idx, char_dict.get("is_space_before", False)))
                    char_meta.append((char_dict["bbox"], typo, self._has_closed_loop(glyph_crop)))

        if not normalized_glyphs:
            return ""

        # Step 3: Batched TensorFlow CNN Inference
        batch = self._prepare_glyph_batch(normalized_glyphs)
        predictions = self._predict_batch(batch)

        # Step 4: Typographic & Contextual Text Reconstruction
        structured_text: dict[int, dict[int, list[str]]] = {}
        for (p_idx, l_idx, is_space_before), pred_str, (bbox, typo, has_loop) in zip(
            char_locations, predictions, char_meta, strict=True
        ):
            if pred_str == "b" and not has_loop:
                pred_str = "h"
            elif pred_str == "h" and has_loop:
                pred_str = "b"

            is_word_initial = (
                is_space_before
                or (p_idx not in structured_text)
                or (l_idx not in structured_text[p_idx])
                or (not structured_text[p_idx][l_idx])
            )
            pred_str = disambiguate_character(pred_str, bbox, typo, is_word_initial=is_word_initial)

            para_dict = structured_text.setdefault(p_idx, {})
            line_chars = para_dict.setdefault(l_idx, [])
            if is_space_before:
                line_chars.append(" ")
            line_chars.append(pred_str)

        recognized_paragraphs: list[str] = []
        for p_idx in sorted(structured_text.keys()):
            para_lines = structured_text[p_idx]
            clean_lines = [
                disambiguate_line_context("".join(para_lines[l_idx]))
                for l_idx in sorted(para_lines.keys())
            ]
            if clean_lines:
                recognized_paragraphs.append("\n".join(clean_lines))

        return "\n\n".join(recognized_paragraphs)
