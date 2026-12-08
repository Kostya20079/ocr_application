from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from skimage.feature import hog
from sklearn.neighbors import KNeighborsClassifier

try:
    import numba

    @numba.njit(fastmath=True)
    def _hog_32x32_single(img: np.ndarray) -> np.ndarray:
        """Computes 324-dim L2-Hys HOG descriptor for a single 32x32 uint8/float image."""
        gx = np.zeros((32, 32), dtype=np.float32)
        gy = np.zeros((32, 32), dtype=np.float32)

        for r in range(32):
            for c in range(1, 31):
                gx[r, c] = float(img[r, c + 1]) - float(img[r, c - 1])
        for r in range(1, 31):
            for c in range(32):
                gy[r, c] = float(img[r + 1, c]) - float(img[r - 1, c])

        cells = np.zeros((4, 4, 9), dtype=np.float32)
        rad_to_bin = 9.0 / np.pi

        for r in range(32):
            cr = r // 8
            for c in range(32):
                dx = gx[r, c]
                dy = gy[r, c]
                mag = np.sqrt(dx * dx + dy * dy)
                if mag <= 1e-6:
                    continue
                ang = np.arctan2(dy, dx)
                if ang < 0.0:
                    ang += np.pi
                elif ang >= np.pi:
                    ang -= np.pi

                bin_f = ang * rad_to_bin
                b0 = int(bin_f) % 9
                b1 = (b0 + 1) % 9
                frac = bin_f - int(bin_f)
                cc = c // 8
                cells[cr, cc, b0] += mag * (1.0 - frac)
                cells[cr, cc, b1] += mag * frac

        out = np.empty(324, dtype=np.float32)
        eps = 1e-5
        idx = 0
        for br in range(3):
            for bc in range(3):
                # 2x2 block of 9-bin cells = 36 dims
                norm_sq = 0.0
                for dr in range(2):
                    for dc in range(2):
                        for b in range(9):
                            v = cells[br + dr, bc + dc, b]
                            norm_sq += v * v
                inv_norm = 1.0 / np.sqrt(norm_sq + eps * eps)

                # L2-Hys: clip at 0.2 then re-normalize
                norm_sq2 = 0.0
                block = np.empty(36, dtype=np.float32)
                k = 0
                for dr in range(2):
                    for dc in range(2):
                        for b in range(9):
                            val = cells[br + dr, bc + dc, b] * inv_norm
                            if val > 0.2:
                                val = 0.2
                            block[k] = val
                            norm_sq2 += val * val
                            k += 1
                inv_norm2 = 1.0 / np.sqrt(norm_sq2 + eps * eps)
                for k in range(36):
                    out[idx + k] = block[k] * inv_norm2
                idx += 36

        return out

    @numba.njit(parallel=True, fastmath=True)
    def _hog_32x32_batch(images: np.ndarray) -> np.ndarray:
        """Computes 324-dim HOG descriptors for a batch of (N, 32, 32) images in parallel."""
        n = images.shape[0]
        feats = np.empty((n, 324), dtype=np.float32)
        for i in numba.prange(n):
            feats[i] = _hog_32x32_single(images[i])
        return feats

    _NUMBA_AVAILABLE = True
except ImportError:
    _NUMBA_AVAILABLE = False

from src.core.base import BaseOCREngine
from src.core.postprocessor import (
    compute_line_typography,
    disambiguate_character,
    disambiguate_line_context,
)
from src.core.preprocessor import ImagePreprocessor
from src.utils.helpers import get_resource_path

logger = logging.getLogger(__name__)


class HogKnnOCR(BaseOCREngine):
    """OCR engine based on Histogram of Oriented Gradients (HOG) features and k-NN classifier."""

    DEFAULT_ORIENTATIONS: int = 9
    DEFAULT_PIXELS_PER_CELL: tuple[int, int] = (8, 8)
    DEFAULT_CELLS_PER_BLOCK: tuple[int, int] = (2, 2)
    DEFAULT_NORMALIZED_SIZE: tuple[int, int] = (32, 32)
    DEFAULT_BLOCK_NORM: str = "L2-Hys"

    def __init__(
        self,
        model_path: Path | str | None = None,
        n_neighbors: int = 1,
    ) -> None:
        """Initializes the HOG + k-NN OCR Engine.

        Args:
            model_path: Optional path to a serialized trained model file (.pkl).
                Defaults to data/models/hog_knn_model.pkl.
            n_neighbors: Number of neighbors for the k-NN classifier.
        """
        super().__init__(name="HOG + k-NN")

        self.model_path = Path(model_path) if model_path else None
        self.n_neighbors = n_neighbors

        self.classifier: KNeighborsClassifier | None = None
        self.is_trained: bool = False

        self._initialize_model()

    @property
    def is_ready(self) -> bool:
        """Returns True if the k-NN classifier is loaded and ready for inference."""
        return self.is_trained and self.classifier is not None

    def _initialize_model(self) -> None:
        """Loads a model from model_path or the default model artifact location."""
        if self.model_path and self.model_path.exists():
            try:
                self.load(self.model_path)
                return
            except Exception as e:
                logger.warning("Failed to load model from %s: %s.", self.model_path, e)

        default_model = get_resource_path("data/models/hog_knn_model.pkl")
        if default_model.exists():
            try:
                self.load(default_model)
                return
            except Exception as e:
                logger.warning("Failed to load default model from %s: %s.", default_model, e)
        else:
            logger.info("No pre-trained model found at %s. Run scripts/train_hog_knn.py to train.", default_model)

    def extract_hog_features(self, image: np.ndarray) -> np.ndarray:
        """Extracts HOG descriptor feature vector from a single normalized glyph image.

        Args:
            image: 2D uint8 numpy array of shape (32, 32).

        Returns:
            1D float32 numpy array representing the HOG feature vector.
        """
        if len(image.shape) != 2:
            image = ImagePreprocessor.to_grayscale(image)

        if image.shape != self.DEFAULT_NORMALIZED_SIZE:
            image = cv2.resize(image, self.DEFAULT_NORMALIZED_SIZE, interpolation=cv2.INTER_AREA)

        if _NUMBA_AVAILABLE:
            return _hog_32x32_single(np.ascontiguousarray(image))

        features = hog(
            image,
            orientations=self.DEFAULT_ORIENTATIONS,
            pixels_per_cell=self.DEFAULT_PIXELS_PER_CELL,
            cells_per_block=self.DEFAULT_CELLS_PER_BLOCK,
            block_norm=self.DEFAULT_BLOCK_NORM,
        )
        return np.asarray(features, dtype=np.float32)

    def extract_hog_features_batch(self, images: np.ndarray) -> np.ndarray:
        """Extracts HOG descriptor matrix from a batch of (N, 32, 32) normalized glyph images."""
        if len(images) == 0:
            return np.empty((0, 324), dtype=np.float32)

        if _NUMBA_AVAILABLE:
            return _hog_32x32_batch(np.ascontiguousarray(images))

        return np.asarray([self.extract_hog_features(im) for im in images], dtype=np.float32)

    def save(self, file_path: Path | str) -> None:
        """Serializes and saves the trained classifier to disk.

        Args:
            file_path: Output path for the pickled model.
        """
        if not self.is_trained or self.classifier is None:
            raise RuntimeError("Cannot save model: classifier is not trained.")

        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.classifier, f)

    def load(self, file_path: Path | str) -> None:
        """Loads a serialized classifier from disk.

        Args:
            file_path: Path to the pickled model.
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found at {path}")

        with open(path, "rb") as f:
            self.classifier = pickle.load(f)

        self.is_trained = True

    def predict_glyph(self, glyph_crop: np.ndarray) -> str:
        """Predicts the character for a single glyph crop.

        Args:
            glyph_crop: 2D binary numpy array of character glyph.

        Returns:
            Predicted character string.
        """
        if not self.is_trained or self.classifier is None:
            raise RuntimeError("HOG + k-NN model is not trained or loaded.")

        normalized = ImagePreprocessor.normalize_character(
            glyph_crop,
            target_size=self.DEFAULT_NORMALIZED_SIZE,
            is_foreground=False,
        )
        feat = self.extract_hog_features(normalized)
        prediction = self.classifier.predict([feat])
        return str(prediction[0])

    def recognize(self, image: Any) -> str:
        """Process the input image and return the recognized text.

        Pipeline:
        1. Preprocess: to_grayscale -> Otsu binarization -> invert_to_foreground_mask.
        2. Layout Analysis: segment into paragraphs, then into ordered text lines.
        3. Character & Space Segmentation: segment characters and detect whitespace gaps.
        4. Glyph Normalization: normalize each character onto standard 32x32 canvas.
        5. Feature Extraction & Classification: extract HOG descriptors and predict with k-NN.
        6. Text Reconstruction: assemble recognized characters, spaces, linebreaks, and paragraphs.

        Args:
            image: Input image as numpy ndarray or PIL.Image.

        Returns:
            Recognized text string.
        """
        if image is None:
            return "[HOG + k-NN: Recognition output in development]"

        # Support file path input (str or Path)
        if isinstance(image, (str, Path)):
            path = Path(image)
            if not path.is_file():
                return "[HOG + k-NN: Invalid image format]"
            try:
                with Image.open(path) as img:
                    image = np.asarray(img.convert("RGB"))
            except (OSError, ValueError):
                return "[HOG + k-NN: Invalid image format]"

        # Support PIL Image conversion
        if isinstance(image, Image.Image):
            image = np.array(image)

        if not isinstance(image, np.ndarray):
            return "[HOG + k-NN: Invalid image format]"

        if not self.is_trained or self.classifier is None:
            return "[HOG + k-NN: Model not trained or initialized]"

        # Step 1: Preprocessing & Binarization
        gray = ImagePreprocessor.to_grayscale(image)
        binary = ImagePreprocessor.otsu(gray)
        fg_mask = ImagePreprocessor.invert_to_foreground_mask(binary)

        # Step 2: Hierarchical Layout Segmentation
        paragraphs = ImagePreprocessor.segment_paragraphs(fg_mask)
        if not paragraphs:
            return ""

        # Collect glyphs along with paragraph and line indices for batch prediction
        normalized_glyphs: list[np.ndarray] = []
        char_locations: list[tuple[int, int, bool]] = []  # (para_idx, line_idx, is_space_before)
        char_meta: list[tuple[tuple[int, int, int, int], Any, bool]] = []  # (bbox, LineTypography, has_loop)
        para_line_counts: dict[int, int] = {}

        def _has_closed_loop(glyph: np.ndarray) -> bool:
            _, hierarchy = cv2.findContours(glyph.copy(), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            if hierarchy is None:
                return False
            for h in hierarchy[0]:
                if h[2] != -1:
                    return True
            return False

        for p_idx, para in enumerate(paragraphs):
            para_crop = para["crop"]
            h_profile = np.sum(para_crop > 0, axis=1)
            raw_lines = ImagePreprocessor.find_projection_profile_segments(
                h_profile,
                threshold=0,
                min_size=5,
                min_gap=1,
            )

            para_line_counts[p_idx] = len(raw_lines)
            if not raw_lines:
                continue

            for l_idx, (y_s, y_e) in enumerate(raw_lines):
                line_slice = para_crop[y_s:y_e, :]
                chars = ImagePreprocessor.segment_characters_and_spaces(line_slice)
                if not chars:
                    continue

                line_h = line_slice.shape[0]
                typo = compute_line_typography([c["bbox"] for c in chars], line_h)

                for char_dict in chars:
                    glyph_crop = char_dict["crop"]
                    normalized = ImagePreprocessor.normalize_character(
                        glyph_crop,
                        target_size=self.DEFAULT_NORMALIZED_SIZE,
                        is_foreground=True,
                    )
                    normalized_glyphs.append(normalized)
                    char_locations.append((p_idx, l_idx, char_dict.get("is_space_before", False)))
                    has_loop = _has_closed_loop(glyph_crop)
                    char_meta.append((char_dict["bbox"], typo, has_loop))

        if not normalized_glyphs:
            return ""

        # Batch HOG feature extraction and k-NN prediction
        features_batch = self.extract_hog_features_batch(np.stack(normalized_glyphs))
        predictions = self.classifier.predict(features_batch)

        # Reconstruct text hierarchy with shared typographic case & homoglyph disambiguation
        structured_text: dict[int, dict[int, list[str]]] = {}
        for (p_idx, l_idx, is_space_before), char_pred, (bbox, typo, has_loop) in zip(
            char_locations, predictions, char_meta, strict=True
        ):
            pred_str = str(char_pred)

            # Topological loop disambiguation for b vs h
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

            if p_idx not in structured_text:
                structured_text[p_idx] = {}
            if l_idx not in structured_text[p_idx]:
                structured_text[p_idx][l_idx] = []

            if is_space_before:
                structured_text[p_idx][l_idx].append(" ")
            structured_text[p_idx][l_idx].append(pred_str)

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
