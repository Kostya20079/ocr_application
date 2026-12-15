from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
from PIL import Image
import tensorflow as tf

from scripts.train_tf_model import (
    DEFAULT_KAGGLE_DATASET,
    TrainingConfig,
    _strip_augmentation_for_inference,
    build_combined_tf_datasets,
    build_ocr_cnn_model,
    build_tf_datasets,
    configure_gpu,
    discover_dataset_splits,
    normalize_glyph_tensor,
    parse_args,
    train_tf_model,
)
from src.engines.tf_model import TensorFlowOCR


def _create_synthetic_class_dir(
    root: Path,
    classes: dict[str, str],
    samples_per_class: int = 8,
    black_on_white: bool = False,
) -> None:
    """Creates synthetic 32x32 glyph PNGs in `<root>/<class_name>/*.png`."""
    for class_name, shape_kind in classes.items():
        class_dir = root / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        for i in range(samples_per_class):
            bg = 255 if black_on_white else 0
            fg = 0 if black_on_white else 255
            img = np.full((32, 32), bg, dtype=np.uint8)
            offset = i % 3
            if shape_kind == "vertical":
                img[6:26, 13 + offset : 17 + offset] = fg
            elif shape_kind == "horizontal":
                img[13 + offset : 17 + offset, 6:26] = fg
            else:  # box
                cv2.rectangle(img, (7 + offset, 7), (23 + offset, 25), int(fg), thickness=2)
            cv2.imwrite(str(class_dir / f"sample_{i}.png"), img)


class TestTrainTFModelPipeline(unittest.TestCase):
    """Unit and integration tests for TensorFlow OCR training pipeline."""

    def tearDown(self) -> None:
        tf.keras.mixed_precision.set_global_policy("float32")

    def test_parse_args_defaults(self) -> None:
        """CLI parser uses msharathgowda/ocr-dataset and sensible GPU defaults."""
        cfg = parse_args([])
        self.assertEqual(cfg.dataset_slug, DEFAULT_KAGGLE_DATASET)
        self.assertEqual(cfg.dataset_slug, "msharathgowda/ocr-dataset")
        self.assertEqual(cfg.image_size, (32, 32))
        self.assertFalse(cfg.require_gpu)
        self.assertFalse(cfg.mixed_precision)

        cfg_gpu = parse_args(["--require-gpu", "--mixed-precision", "--epochs", "15", "--batch-size", "64"])
        self.assertTrue(cfg_gpu.require_gpu)
        self.assertTrue(cfg_gpu.mixed_precision)
        self.assertEqual(cfg_gpu.epochs, 15)
        self.assertEqual(cfg_gpu.batch_size, 64)

    def test_configure_gpu_without_physical_gpu(self) -> None:
        """configure_gpu handles 0 GPUs gracefully unless require_gpu=True."""
        with patch("tensorflow.config.list_physical_devices", return_value=[]):
            info = configure_gpu(require_gpu=False, mixed_precision=True)
            self.assertEqual(info["gpu_count"], 0)
            self.assertEqual(info["policy"], "float32")
            self.assertFalse(info["mixed_precision"])

            with self.assertRaises(RuntimeError):
                configure_gpu(require_gpu=True, mixed_precision=False)

    def test_configure_gpu_with_mock_gpu_device(self) -> None:
        """configure_gpu enables memory growth and mixed_float16 when GPU is detected."""
        fake_gpu = MagicMock()
        fake_gpu.name = "/physical_device:GPU:0"
        with (
            patch("tensorflow.config.list_physical_devices", return_value=[fake_gpu]),
            patch("tensorflow.config.experimental.set_memory_growth") as mock_growth,
        ):
            info = configure_gpu(require_gpu=True, mixed_precision=True)
            mock_growth.assert_called_once_with(fake_gpu, True)
            self.assertEqual(info["gpu_count"], 1)
            self.assertEqual(info["gpu_names"], ["/physical_device:GPU:0"])
            self.assertEqual(info["policy"], "mixed_float16")
            self.assertTrue(info["mixed_precision"])

    def test_discover_dataset_splits_single_and_explicit(self) -> None:
        """discover_dataset_splits handles both nested class roots and explicit train/test folders."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            nested = root / "ocr_dataset"
            _create_synthetic_class_dir(nested, {"0": "box", "A": "vertical"}, samples_per_class=2)

            train_dir, val_dir = discover_dataset_splits(root)
            self.assertEqual(train_dir, nested)
            self.assertIsNone(val_dir)

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            _create_synthetic_class_dir(root / "training_data", {"0": "box", "A": "vertical"}, samples_per_class=2)
            _create_synthetic_class_dir(root / "testing_data", {"0": "box", "A": "vertical"}, samples_per_class=2)

            train_dir, val_dir = discover_dataset_splits(root)
            self.assertEqual(train_dir, root / "training_data")
            self.assertEqual(val_dir, root / "testing_data")

    def test_normalize_glyph_tensor_auto_polarity(self) -> None:
        """Auto polarity aligns both black-on-white and white-on-black inputs to foreground-high [0, 1]."""
        black_on_white = tf.ones((2, 32, 32, 1), dtype=tf.float32) * 255.0
        black_on_white_np = black_on_white.numpy()
        black_on_white_np[:, 8:24, 14:18, :] = 0.0  # dark stroke on white bg

        white_on_black_np = np.zeros((2, 32, 32, 1), dtype=np.float32)
        white_on_black_np[:, 8:24, 14:18, :] = 255.0  # white stroke on black bg

        labels = tf.constant([0, 1])

        norm_bow, _ = normalize_glyph_tensor(tf.constant(black_on_white_np), labels, polarity="auto")
        norm_wob, _ = normalize_glyph_tensor(tf.constant(white_on_black_np), labels, polarity="auto")

        # Background corners should be ~0.0 and center stroke should be ~1.0 in both cases
        self.assertAlmostEqual(float(norm_bow[0, 0, 0, 0]), 0.0, places=5)
        self.assertAlmostEqual(float(norm_bow[0, 16, 16, 0]), 1.0, places=5)
        self.assertAlmostEqual(float(norm_wob[0, 0, 0, 0]), 0.0, places=5)
        self.assertAlmostEqual(float(norm_wob[0, 16, 16, 0]), 1.0, places=5)

    def test_build_tf_datasets_loads_synthetic_images(self) -> None:
        """build_tf_datasets produces correctly shaped batches and ordered class names."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            _create_synthetic_class_dir(
                root,
                {"0": "box", "A": "vertical", "B": "horizontal"},
                samples_per_class=6,
                black_on_white=True,
            )

            train_ds, val_ds, class_names = build_tf_datasets(
                dataset_dir=root,
                image_size=(32, 32),
                batch_size=4,
                validation_split=0.25,
                polarity="auto",
                seed=42,
            )

            self.assertEqual(class_names, ["0", "A", "B"])
            batch_imgs, batch_lbls = next(iter(train_ds))
            self.assertEqual(tuple(batch_imgs.shape[1:]), (32, 32, 1))
            self.assertEqual(batch_imgs.dtype, tf.float32)
            self.assertGreaterEqual(float(tf.reduce_min(batch_imgs)), 0.0)
            self.assertLessEqual(float(tf.reduce_max(batch_imgs)), 1.0)
            self.assertEqual(batch_lbls.ndim, 1)

            val_imgs, _ = next(iter(val_ds))
            self.assertEqual(tuple(val_imgs.shape[1:]), (32, 32, 1))

    def test_build_ocr_cnn_model_architecture_and_mixed_precision_output(self) -> None:
        """CNN model outputs float32 softmax probabilities matching (None, num_classes)."""
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
        model = build_ocr_cnn_model(num_classes=36, image_size=(32, 32), use_augmentation=True)

        self.assertEqual(tuple(model.input_shape), (None, 32, 32, 1))
        self.assertEqual(tuple(model.output_shape), (None, 36))
        self.assertEqual(model.layers[-1].dtype_policy.compute_dtype, "float32")

        dummy = np.random.rand(2, 32, 32, 1).astype(np.float32)
        preds = model(dummy, training=False).numpy()
        self.assertEqual(preds.shape, (2, 36))
        np.testing.assert_allclose(preds.sum(axis=1), np.ones(2), atol=1e-4)

        tf.keras.mixed_precision.set_global_policy("float32")
        f32_model = build_ocr_cnn_model(num_classes=10, image_size=(32, 32), use_augmentation=True)
        stripped = _strip_augmentation_for_inference(f32_model)
        self.assertNotIn("glyph_augmentation", [l.name for l in stripped.layers])
        sample = np.random.rand(2, 32, 32, 1).astype(np.float32)
        np.testing.assert_allclose(
            f32_model(sample, training=False).numpy(),
            stripped(sample, training=False).numpy(),
            atol=1e-5,
        )

    def test_parse_args_steps_and_check_gpu(self) -> None:
        """CLI parser supports --steps-per-epoch, --validation-steps, --check-gpu, and --no-templates."""
        cfg = parse_args(["--epochs", "1", "--steps-per-epoch", "500", "--check-gpu", "--no-templates"])
        self.assertEqual(cfg.epochs, 1)
        self.assertEqual(cfg.steps_per_epoch, 500)
        self.assertTrue(cfg.check_gpu)
        self.assertFalse(cfg.include_templates)

    def test_build_combined_tf_datasets_balances_templates_and_npz(self) -> None:
        """build_combined_tf_datasets merges templates and npz with stratified val split."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            tpl_dir = root / "templates"
            tpl_dir.mkdir()
            index_entries = []
            for ch_idx, ch in enumerate(("a", "b")):
                for i in range(4):
                    img = np.zeros((32, 32), dtype=np.uint8)
                    img[8:24, 10 + i : 18 + i] = 255
                    fname = f"tpl_{ch_idx}_{i}.png"
                    cv2.imwrite(str(tpl_dir / fname), img)
                    index_entries.append({"char": ch, "filename": fname})
            with open(tpl_dir / "index.json", "w", encoding="utf-8") as f:
                json.dump(index_entries, f)

            ds_dir = root / "dataset"
            ds_dir.mkdir()
            npz_imgs = np.zeros((10, 32, 32), dtype=np.uint8)
            npz_imgs[:, 6:26, 12:20] = 255
            npz_lbls = np.zeros((10,), dtype=np.int64)  # label 0 -> 'A'
            np.savez(ds_dir / "character_font.npz", images=npz_imgs, labels=npz_lbls)

            res = build_combined_tf_datasets(
                templates_dir=tpl_dir,
                dataset_dir=ds_dir,
                batch_size=4,
                validation_split=0.25,
                max_samples_per_class=6,
                min_samples_per_class=6,
                seed=42,
            )
            self.assertIsNotNone(res)
            train_ds, val_ds, class_names = res
            self.assertEqual(class_names, ["A", "a", "b"])
            x_b, _ = next(iter(train_ds))
            self.assertEqual(tuple(x_b.shape[1:]), (32, 32, 1))
            v_b, _ = next(iter(val_ds))
            self.assertEqual(tuple(v_b.shape[1:]), (32, 32, 1))


class TestTensorFlowOCREngine(unittest.TestCase):
    """Unit and integration tests for TensorFlowOCR engine."""

    def test_uninitialized_engine_graceful_behavior(self) -> None:
        """Uninitialized TensorFlowOCR reports not ready and handles recognize/predict cleanly."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            missing_model = Path(tmp_dir) / "does_not_exist.keras"
            engine = TensorFlowOCR(model_path=missing_model)

            self.assertFalse(engine.is_ready)
            self.assertIn("TensorFlow CNN", engine.recognize(None))
            self.assertIn("not trained", engine.recognize(np.zeros((40, 40), dtype=np.uint8)).lower())
            self.assertIn("Invalid image format", engine.recognize("not-an-image"))

            with self.assertRaises(RuntimeError):
                engine.predict_glyph(np.zeros((32, 32), dtype=np.uint8))

    def test_end_to_end_synthetic_training_and_inference(self) -> None:
        """Trains on a tiny synthetic dataset and verifies TensorFlowOCR loading & recognition."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            dataset_dir = tmp / "dataset"
            model_path = tmp / "models" / "tf_ocr_model.keras"

            _create_synthetic_class_dir(
                dataset_dir,
                {"0": "box", "I": "vertical", "Z": "horizontal"},
                samples_per_class=8,
                black_on_white=False,
            )

            cfg = TrainingConfig(
                dataset_dir=dataset_dir,
                output_model=model_path,
                epochs=2,
                batch_size=8,
                validation_split=0.25,
                use_augmentation=False,
                require_gpu=False,
                mixed_precision=False,
            )
            summary = train_tf_model(cfg)

            self.assertTrue(model_path.exists())
            self.assertTrue(cfg.resolved_classes_path().exists())
            self.assertTrue(cfg.resolved_metadata_path().exists())
            self.assertEqual(summary["num_classes"], 3)
            self.assertIsNotNone(summary.get("statistical_evaluation"))
            stat_eval = summary["statistical_evaluation"]
            self.assertIn("per_class_accuracy_shapiro", stat_eval)
            self.assertIn("binomial_chance_test", stat_eval)
            self.assertIn("chi_square_error_uniformity", stat_eval)
            self.assertIn("overfitting_check", stat_eval)

            with open(cfg.resolved_classes_path(), "r", encoding="utf-8") as f:
                saved_classes = json.load(f)
            self.assertEqual(saved_classes, ["0", "I", "Z"])

            engine = TensorFlowOCR(model_path=model_path)
            self.assertTrue(engine.is_ready)
            self.assertEqual(engine.class_names, ["0", "I", "Z"])

            # Single glyph prediction + noisy perturbation robustness
            glyph = np.zeros((32, 32), dtype=np.uint8)
            glyph[6:26, 14:18] = 255
            pred_char = engine.predict_glyph(glyph)
            self.assertIn(pred_char, {"0", "I", "Z"})

            rng = np.random.default_rng(42)
            noisy_glyph = np.clip(glyph.astype(np.int16) + rng.integers(-15, 16, size=glyph.shape), 0, 255).astype(
                np.uint8
            )
            self.assertIn(engine.predict_glyph(noisy_glyph), {"0", "I", "Z"})

            # Full-image recognition with numpy array, PIL image, and file path
            scene = np.full((80, 180, 3), 255, dtype=np.uint8)
            scene[20:55, 25:31] = 0
            scene[20:55, 65:95] = 0
            scene[25:50, 70:90] = 255

            text_np = engine.recognize(scene)
            self.assertIsInstance(text_np, str)
            self.assertGreater(len(text_np.strip()), 0)

            pil_img = Image.fromarray(scene)
            self.assertEqual(engine.recognize(pil_img), text_np)

            img_path = tmp / "scene.png"
            pil_img.save(img_path)
            self.assertEqual(engine.recognize(img_path), text_np)


if __name__ == "__main__":
    unittest.main()
