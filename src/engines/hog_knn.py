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
        """Computes 324-dim L2-Hys HOG descriptor for a single 32x32 uint8 image."""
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
                norm_sq = 0.0
                for dr in range(2):
                    for dc in range(2):
                        for b in range(9):
                            v = cells[br + dr, bc + dc, b]
                            norm_sq += v * v
                inv_norm = 1.0 / np.sqrt(norm_sq + eps * eps)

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
from src.utils.helpers import get_resource_path

logger = logging.getLogger(__name__)


class HogKnnOCR(BaseOCREngine):
    """OCR engine based on OpenCV preprocessing, cv2.HOGDescriptor features, and k-NN classifier."""

    DEFAULT_ORIENTATIONS: int = 9
    DEFAULT_PIXELS_PER_CELL: tuple[int, int] = (8, 8)
    DEFAULT_CELLS_PER_BLOCK: tuple[int, int] = (2, 2)
    DEFAULT_NORMALIZED_SIZE: tuple[int, int] = (32, 32)
    DEFAULT_BLOCK_NORM: str = "L2-Hys"
    DEFAULT_HOG_BLOCK_SIZE: tuple[int, int] = (16, 16)
    DEFAULT_HOG_BLOCK_STRIDE: tuple[int, int] = (8, 8)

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
        hog_cls = getattr(cv2, "HOGDescriptor", None)
        self._hog = (
            hog_cls(
                _winSize=self.DEFAULT_NORMALIZED_SIZE,
                _blockSize=self.DEFAULT_HOG_BLOCK_SIZE,
                _blockStride=self.DEFAULT_HOG_BLOCK_STRIDE,
                _cellSize=self.DEFAULT_PIXELS_PER_CELL,
                _nbins=self.DEFAULT_ORIENTATIONS,
            )
            if hog_cls is not None
            else None
        )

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

    @staticmethod
    def _to_grayscale_cv2(image: np.ndarray) -> np.ndarray:
        """Converts an RGB/RGBA/grayscale array to a contiguous uint8 grayscale image via OpenCV."""
        if image.ndim == 2:
            arr = image
        elif image.ndim == 3 and image.shape[2] == 4:
            arr = cv2.cvtColor(image, cv2.COLOR_RGBA2GRAY)
        elif image.ndim == 3 and image.shape[2] >= 3:
            arr = cv2.cvtColor(image[:, :, :3], cv2.COLOR_RGB2GRAY)
        else:
            arr = image.squeeze()

        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(arr)

    @staticmethod
    def _binarize_foreground_cv2(gray: np.ndarray) -> np.ndarray:
        """Binarizes a grayscale image using cv2 Otsu, ensures white-on-black polarity, and removes border frames."""
        if gray.size == 0:
            return gray

        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        if cv2.countNonZero(binary) > binary.size // 2:
            binary = cv2.bitwise_not(binary)

        img_h, img_w = binary.shape[:2]
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        for label in range(1, num_labels):
            x, y, w, h, _ = stats[label]
            touches_border = x == 0 or y == 0 or (x + w) >= img_w or (y + h) >= img_h
            if touches_border and (w > img_w * 0.5 or h > img_h * 0.5):
                binary[labels == label] = 0

        return binary

    @staticmethod
    def _find_active_spans(profile: np.ndarray, min_size: int = 1, min_gap: int = 1) -> list[tuple[int, int]]:
        """Finds contiguous non-zero [start, end) spans in a 1D projection profile."""
        active = profile > 0
        if not np.any(active):
            return []

        diff = np.diff(active.astype(np.int8))
        starts = np.where(diff == 1)[0] + 1
        ends = np.where(diff == -1)[0] + 1
        if active[0]:
            starts = np.insert(starts, 0, 0)
        if active[-1]:
            ends = np.append(ends, len(profile))

        merged: list[tuple[int, int]] = []
        cur_s, cur_e = int(starts[0]), int(ends[0])
        for ns, ne in zip(starts[1:], ends[1:]):
            ns_i, ne_i = int(ns), int(ne)
            if (ns_i - cur_e) < min_gap:
                cur_e = ne_i
            else:
                if (cur_e - cur_s) >= min_size:
                    merged.append((cur_s, cur_e))
                cur_s, cur_e = ns_i, ne_i
        if (cur_e - cur_s) >= min_size:
            merged.append((cur_s, cur_e))
        return merged

    @classmethod
    def _segment_paragraphs_and_lines_cv2(
        cls,
        fg_mask: np.ndarray,
        min_line_height: int = 5,
    ) -> list[list[np.ndarray]]:
        """Segments foreground mask into paragraphs of text line crops using cv2.reduce projections."""
        row_sums = cv2.reduce(fg_mask, 1, cv2.REDUCE_SUM, dtype=cv2.CV_32S).ravel()
        raw_lines = cls._find_active_spans(row_sums, min_size=min_line_height, min_gap=1)
        if not raw_lines:
            return []

        line_crops = [fg_mask[y_s:y_e, :] for y_s, y_e in raw_lines]
        if len(raw_lines) == 1:
            return [line_crops]

        gaps = [raw_lines[i + 1][0] - raw_lines[i][1] for i in range(len(raw_lines) - 1)]
        pos_gaps = [g for g in gaps if g > 0]
        median_gap = float(np.median(pos_gaps)) if pos_gaps else 1.0
        median_h = float(np.median([y_e - y_s for y_s, y_e in raw_lines]))
        para_gap_thresh = max(median_gap * 2.5, median_gap + 4.0, median_h * 0.5)

        paragraphs: list[list[np.ndarray]] = []
        current_para: list[np.ndarray] = [line_crops[0]]
        for i, gap in enumerate(gaps):
            if gap > para_gap_thresh:
                paragraphs.append(current_para)
                current_para = [line_crops[i + 1]]
            else:
                current_para.append(line_crops[i + 1])
        paragraphs.append(current_para)
        return paragraphs

    @staticmethod
    def _segment_line_chars_cv2(line_mask: np.ndarray) -> list[dict[str, Any]]:
        """Segments a binary text line into ordered character crops and space flags via cv2 connected components."""
        if cv2.countNonZero(line_mask) == 0:
            return []

        line_h, _ = line_mask.shape[:2]
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(line_mask, connectivity=8)
        if num_labels <= 1:
            return []

        comps: list[dict[str, Any]] = []
        for i in range(1, num_labels):
            x, y, w, h, area = (int(v) for v in stats[i])
            if area < 2 or (w < 1 and h < 2):
                continue
            comps.append({"x": x, "y": y, "w": w, "h": h, "mask": (labels[y:y + h, x:x + w] == i).astype(np.uint8) * 255})

        if not comps:
            return []

        comps.sort(key=lambda c: (c["x"], c["y"]))
        med_w = float(np.median([c["w"] for c in comps]))

        # Merge vertically aligned multi-part glyphs (e.g. 'i', 'j', ':', ';', '=', '!', '?')
        merged: list[dict[str, Any]] = []
        used: set[int] = set()
        for i, c1 in enumerate(comps):
            if i in used:
                continue
            partner_idx: int | None = None
            for j in range(i + 1, len(comps)):
                if j in used:
                    continue
                c2 = comps[j]
                if c2["x"] - (c1["x"] + c1["w"]) > max(6, int(med_w * 0.6)):
                    break

                overlap = min(c1["x"] + c1["w"], c2["x"] + c2["w"]) - max(c1["x"], c2["x"])
                mid_dist = abs((c1["x"] + c1["w"] * 0.5) - (c2["x"] + c2["w"] * 0.5))
                if overlap <= 0 and mid_dist > max(4.0, med_w * 0.35):
                    continue

                small_dot = (
                    (c1["h"] <= max(7, int(line_h * 0.28)) and c1["w"] <= max(8, int(med_w * 0.7)))
                    or (c2["h"] <= max(7, int(line_h * 0.28)) and c2["w"] <= max(8, int(med_w * 0.7)))
                )
                both_bars = (
                    c1["h"] <= max(5, int(line_h * 0.25))
                    and c2["h"] <= max(5, int(line_h * 0.25))
                    and abs(c1["w"] - c2["w"]) <= max(5, int(med_w * 0.4))
                )
                if small_dot or both_bars:
                    partner_idx = j
                    break

            used.add(i)
            if partner_idx is not None:
                used.add(partner_idx)
                c2 = comps[partner_idx]
                x1, y1 = min(c1["x"], c2["x"]), min(c1["y"], c2["y"])
                x2, y2 = max(c1["x"] + c1["w"], c2["x"] + c2["w"]), max(c1["y"] + c1["h"], c2["y"] + c2["h"])
                merged.append({
                    "bbox": (x1, y1, x2 - x1, y2 - y1),
                    "crop": line_mask[y1:y2, x1:x2],
                })
            else:
                merged.append({
                    "bbox": (c1["x"], c1["y"], c1["w"], c1["h"]),
                    "crop": c1["mask"],
                })

        merged.sort(key=lambda g: g["bbox"][0])
        med_char_w = float(np.median([g["bbox"][2] for g in merged])) if merged else med_w
        gaps = [
            merged[k + 1]["bbox"][0] - (merged[k]["bbox"][0] + merged[k]["bbox"][2])
            for k in range(len(merged) - 1)
        ]
        pos_gaps = [g for g in gaps if g > 0]
        med_gap = float(np.median(pos_gaps)) if pos_gaps else 1.0
        space_thresh = max(4.0, min(med_char_w * 0.30, max(med_gap * 2.2, 4.0)))

        for idx, g in enumerate(merged):
            if idx == 0:
                g["is_space_before"] = False
            else:
                prev_x, _, prev_w, _ = merged[idx - 1]["bbox"]
                g["is_space_before"] = (g["bbox"][0] - (prev_x + prev_w)) >= space_thresh

        return merged

    @classmethod
    def _normalize_glyph_cv2(
        cls,
        glyph_crop: np.ndarray,
        target_size: tuple[int, int] = (32, 32),
        padding: int = 2,
        is_foreground: bool = True,
    ) -> np.ndarray:
        """Tightly crops foreground pixels via cv2.boundingRect and normalizes onto a 32x32 canvas."""
        crop_mask = cls._to_grayscale_cv2(glyph_crop)
        if not is_foreground:
            crop_mask = cls._binarize_foreground_cv2(crop_mask)

        target_w, target_h = target_size
        pts = cv2.findNonZero(crop_mask)
        if pts is None:
            return np.zeros((target_h, target_w), dtype=np.uint8)

        x, y, w, h = cv2.boundingRect(pts)
        tight = crop_mask[y:y + h, x:x + w]

        max_w = max(1, target_w - 2 * padding)
        max_h = max(1, target_h - 2 * padding)
        scale = min(max_w / max(w, 1), max_h / max(h, 1))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))

        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(tight, (new_w, new_h), interpolation=interp)
        _, resized_bin = cv2.threshold(resized, 100, 255, cv2.THRESH_BINARY)

        canvas = np.zeros((target_h, target_w), dtype=np.uint8)
        start_x = (target_w - new_w) // 2
        start_y = (target_h - new_h) // 2
        canvas[start_y:start_y + new_h, start_x:start_x + new_w] = resized_bin
        return canvas

    def extract_hog_features(self, image: np.ndarray) -> np.ndarray:
        """Extracts HOG descriptor feature vector from a single normalized glyph image.

        Uses cv2.HOGDescriptor when available, falling back to Numba/skimage HOG.

        Args:
            image: 2D uint8 numpy array of shape (32, 32).

        Returns:
            1D float32 numpy array representing the 324-dim HOG feature vector.
        """
        gray = self._to_grayscale_cv2(image)
        if gray.shape != (self.DEFAULT_NORMALIZED_SIZE[1], self.DEFAULT_NORMALIZED_SIZE[0]):
            gray = cv2.resize(gray, self.DEFAULT_NORMALIZED_SIZE, interpolation=cv2.INTER_AREA)

        if self._hog is not None:
            return self._hog.compute(gray).ravel().astype(np.float32, copy=False)

        if _NUMBA_AVAILABLE:
            return _hog_32x32_single(gray)

        features = hog(
            gray,
            orientations=self.DEFAULT_ORIENTATIONS,
            pixels_per_cell=self.DEFAULT_PIXELS_PER_CELL,
            cells_per_block=self.DEFAULT_CELLS_PER_BLOCK,
            block_norm=self.DEFAULT_BLOCK_NORM,
        )
        return np.asarray(features, dtype=np.float32)

    def extract_hog_features_batch(self, images: np.ndarray) -> np.ndarray:
        """Extracts HOG descriptor matrix from a batch of (N, 32, 32) normalized glyph images."""
        n = len(images)
        if n == 0:
            return np.empty((0, 324), dtype=np.float32)

        target_shape = (self.DEFAULT_NORMALIZED_SIZE[1], self.DEFAULT_NORMALIZED_SIZE[0])
        if self._hog is not None and images.ndim == 3 and images.shape[1:] == target_shape and images.dtype == np.uint8:
            feats = np.empty((n, 324), dtype=np.float32)
            hog_desc = self._hog
            for i in range(n):
                feats[i] = hog_desc.compute(images[i]).ravel()
            return feats

        if self._hog is None and _NUMBA_AVAILABLE:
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

        normalized = self._normalize_glyph_cv2(
            glyph_crop,
            target_size=self.DEFAULT_NORMALIZED_SIZE,
            is_foreground=False,
        )
        feat = self.extract_hog_features(normalized)
        prediction = self.classifier.predict([feat])
        return str(prediction[0])

    def recognize(self, image: Any) -> str:
        """Process the input image and return the recognized text using OpenCV preprocessing and HOG.

        Pipeline:
        1. Preprocess: cv2 grayscale -> cv2 Otsu binarization -> foreground mask & border cleanup.
        2. Layout Analysis: cv2.reduce projection profiles -> paragraphs & text lines.
        3. Character & Space Segmentation: cv2.connectedComponentsWithStats & whitespace detection.
        4. Glyph Normalization: cv2.boundingRect tight crop & cv2.resize onto 32x32 canvas.
        5. Feature Extraction & Classification: cv2.HOGDescriptor and k-NN prediction.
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

        # Step 1: OpenCV Preprocessing & Binarization
        gray = self._to_grayscale_cv2(image)
        fg_mask = self._binarize_foreground_cv2(gray)

        # Step 2: OpenCV Layout Segmentation
        paragraphs = self._segment_paragraphs_and_lines_cv2(fg_mask)
        if not paragraphs:
            return ""

        # Collect glyphs along with paragraph and line indices for batch prediction
        normalized_glyphs: list[np.ndarray] = []
        char_locations: list[tuple[int, int, bool]] = []  # (para_idx, line_idx, is_space_before)
        char_meta: list[tuple[tuple[int, int, int, int], Any, bool]] = []  # (bbox, LineTypography, has_loop)

        def _has_closed_loop(glyph: np.ndarray) -> bool:
            _, hierarchy = cv2.findContours(glyph.copy(), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            if hierarchy is None:
                return False
            return any(h[2] != -1 for h in hierarchy[0])

        for p_idx, line_crops in enumerate(paragraphs):
            for l_idx, line_slice in enumerate(line_crops):
                chars = self._segment_line_chars_cv2(line_slice)
                if not chars:
                    continue

                line_h = line_slice.shape[0]
                typo = compute_line_typography([c["bbox"] for c in chars], line_h)

                for char_dict in chars:
                    glyph_crop = char_dict["crop"]
                    normalized = self._normalize_glyph_cv2(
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
