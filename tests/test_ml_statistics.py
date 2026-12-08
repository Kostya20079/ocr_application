from __future__ import annotations

import unittest
import numpy as np

from src.core.ml_statistics import (
    check_overfitting,
    compare_per_class_metrics,
    compute_classification_summary,
    compute_expected_calibration_error,
    evaluate_model_statistics,
    run_binomial_chance_test,
    run_chi_square_class_error_test,
    run_dagostino_pearson_test,
    run_ks_normality_test,
    run_mcnemar_test,
    run_shapiro_wilk_test,
)


class TestNormalityTests(unittest.TestCase):
    """Tests for Shapiro-Wilk, D'Agostino-Pearson, and Kolmogorov-Smirnov normality tests."""

    def test_shapiro_wilk_normal_distribution(self) -> None:
        rng = np.random.default_rng(42)
        normal_sample = rng.normal(loc=0.90, scale=0.03, size=60)
        res = run_shapiro_wilk_test(normal_sample, alpha=0.05)

        self.assertEqual(res.test_name, "Shapiro-Wilk")
        self.assertEqual(res.sample_size, 60)
        self.assertGreater(res.statistic, 0.90)
        self.assertGreater(res.p_value, 0.05)
        self.assertTrue(res.is_normal)

    def test_shapiro_wilk_non_normal_distribution(self) -> None:
        rng = np.random.default_rng(42)
        skewed_sample = rng.exponential(scale=1.0, size=80)
        res = run_shapiro_wilk_test(skewed_sample, alpha=0.05)

        self.assertLess(res.p_value, 0.05)
        self.assertFalse(res.is_normal)

    def test_shapiro_wilk_edge_cases(self) -> None:
        too_small = run_shapiro_wilk_test([0.8, 0.9])
        self.assertFalse(too_small.is_normal)
        self.assertTrue(np.isnan(too_small.p_value))

        constant = run_shapiro_wilk_test([1.0, 1.0, 1.0, 1.0])
        self.assertFalse(constant.is_normal)
        self.assertEqual(constant.p_value, 1.0)
        self.assertIn("Zero-variance", constant.note)

        rng = np.random.default_rng(7)
        large_normal = rng.normal(size=6000)
        subsampled = run_shapiro_wilk_test(large_normal)
        self.assertEqual(subsampled.sample_size, 5000)
        self.assertIn("Subsampled", subsampled.note)
        self.assertTrue(subsampled.is_normal)

    def test_dagostino_pearson_and_ks_tests(self) -> None:
        rng = np.random.default_rng(123)
        normal_data = rng.normal(loc=0.0, scale=1.0, size=100)
        skewed_data = rng.exponential(scale=2.0, size=100)

        self.assertTrue(run_dagostino_pearson_test(normal_data).is_normal)
        self.assertFalse(run_dagostino_pearson_test(skewed_data).is_normal)
        self.assertTrue(run_ks_normality_test(normal_data).is_normal)
        self.assertFalse(run_ks_normality_test(skewed_data).is_normal)


class TestHypothesisAndComparisonTests(unittest.TestCase):
    """Tests for McNemar, paired t-test/Wilcoxon, Binomial chance, and Chi-square tests."""

    def test_mcnemar_exact_binomial_branch(self) -> None:
        y_true = np.zeros(40, dtype=np.int64)
        preds_a = np.zeros(40, dtype=np.int64)
        preds_b = np.zeros(40, dtype=np.int64)
        # Model B misses 16 samples that Model A gets right; Model A misses 1
        preds_b[:16] = 1
        preds_a[39] = 1

        res = run_mcnemar_test(y_true, preds_a, preds_b)
        self.assertEqual(res.details["method"], "exact_binomial")
        self.assertEqual(res.details["n10"], 16)
        self.assertEqual(res.details["n01"], 1)
        self.assertLess(res.p_value, 0.01)
        self.assertTrue(res.is_significant)

    def test_mcnemar_chi2_branch_and_identical(self) -> None:
        y_true = np.zeros(100, dtype=np.int64)
        preds_a = np.zeros(100, dtype=np.int64)
        preds_b = np.zeros(100, dtype=np.int64)
        preds_b[:30] = 1
        preds_a[95:] = 1

        res_sig = run_mcnemar_test(y_true, preds_a, preds_b)
        self.assertEqual(res_sig.details["method"], "chi2_edwards")
        self.assertTrue(res_sig.is_significant)

        res_same = run_mcnemar_test(y_true, preds_a, preds_a)
        self.assertEqual(res_same.p_value, 1.0)
        self.assertFalse(res_same.is_significant)

    def test_compare_per_class_metrics_adaptive_selection(self) -> None:
        rng = np.random.default_rng(99)
        baseline = np.full(30, 0.80)

        # Normal differences -> should choose Paired t-test
        normal_improved = baseline + rng.normal(loc=0.06, scale=0.02, size=30)
        res_param = compare_per_class_metrics(normal_improved, baseline)
        self.assertEqual(res_param.details["selected_test"], "ttest_rel")
        self.assertTrue(res_param.is_significant)

        # Heavily skewed non-normal differences -> Shapiro rejects normality -> Wilcoxon
        skewed_diff = np.concatenate([np.full(26, 0.01), np.array([0.45, 0.50, 0.55, 0.60])])
        res_nonparam = compare_per_class_metrics(baseline + skewed_diff, baseline)
        self.assertEqual(res_nonparam.details["selected_test"], "wilcoxon")
        self.assertTrue(res_nonparam.is_significant)

        # Identical scores
        res_eq = compare_per_class_metrics(baseline, baseline)
        self.assertEqual(res_eq.p_value, 1.0)
        self.assertFalse(res_eq.is_significant)

    def test_binomial_chance_test(self) -> None:
        strong = run_binomial_chance_test(n_correct=90, n_total=100, num_classes=10)
        self.assertTrue(strong.is_significant)
        self.assertLess(strong.p_value, 1e-10)

        random_guess = run_binomial_chance_test(n_correct=10, n_total=100, num_classes=10)
        self.assertFalse(random_guess.is_significant)
        self.assertGreater(random_guess.p_value, 0.05)

    def test_chi_square_class_error_uniformity(self) -> None:
        # Uniform 80% accuracy across 4 classes (20/25 each)
        y_true = np.repeat(np.arange(4), 25)
        y_pred_uniform = y_true.copy()
        for c in range(4):
            y_pred_uniform[c * 25 : c * 25 + 5] = (c + 1) % 4

        res_uniform = run_chi_square_class_error_test(y_true, y_pred_uniform)
        self.assertFalse(res_uniform.is_significant)

        # Broken class 3 (0/25 correct) vs other classes (25/25 correct)
        y_pred_broken = y_true.copy()
        y_pred_broken[75:] = 0
        res_broken = run_chi_square_class_error_test(y_true, y_pred_broken)
        self.assertTrue(res_broken.is_significant)
        self.assertLess(res_broken.p_value, 1e-6)

        # Perfect 100% accuracy edge case
        res_perfect = run_chi_square_class_error_test(y_true, y_true)
        self.assertFalse(res_perfect.is_significant)
        self.assertEqual(res_perfect.p_value, 1.0)


class TestClassificationCalibrationAndOverfitting(unittest.TestCase):
    """Tests for classification metrics, ECE calibration, overfitting check, and full report."""

    def test_classification_summary_and_calibration(self) -> None:
        y_true = np.array([0, 0, 1, 1, 2, 2, 3, 3])
        y_pred = np.array([0, 0, 1, 1, 2, 2, 3, 0])  # 7/8 correct
        y_prob_good = np.array([
            [0.875, 0.045, 0.04, 0.04],
            [0.875, 0.045, 0.04, 0.04],
            [0.045, 0.875, 0.04, 0.04],
            [0.045, 0.875, 0.04, 0.04],
            [0.04, 0.045, 0.875, 0.04],
            [0.04, 0.045, 0.875, 0.04],
            [0.04, 0.04, 0.045, 0.875],
            [0.875, 0.045, 0.04, 0.04],
        ])
        y_prob_overconfident = np.array([
            [0.99, 0.003, 0.003, 0.004],
            [0.99, 0.003, 0.003, 0.004],
            [0.003, 0.99, 0.003, 0.004],
            [0.003, 0.99, 0.003, 0.004],
            [0.003, 0.003, 0.99, 0.004],
            [0.003, 0.003, 0.99, 0.004],
            [0.003, 0.003, 0.004, 0.99],
            [0.99, 0.003, 0.003, 0.004],  # confidently wrong
        ])

        ece_good = compute_expected_calibration_error(y_true, y_prob_good)
        ece_over = compute_expected_calibration_error(y_true, y_prob_overconfident)
        self.assertLess(ece_good, ece_over)

        summary = compute_classification_summary(y_true, y_pred, y_prob=y_prob_good)
        self.assertAlmostEqual(summary.accuracy, 0.875)
        self.assertGreater(summary.macro_f1, 0.8)
        self.assertGreater(summary.cohens_kappa, 0.7)
        self.assertGreater(summary.mcc, 0.7)
        self.assertIsNotNone(summary.log_loss)
        self.assertAlmostEqual(summary.top_3_accuracy, 1.0)
        self.assertIsNotNone(summary.expected_calibration_error)

    def test_overfitting_check(self) -> None:
        healthy = check_overfitting(train_accuracy=0.96, val_accuracy=0.93, max_allowed_gap=0.10)
        self.assertFalse(healthy.is_overfitting)
        self.assertAlmostEqual(healthy.accuracy_gap, 0.03)

        overfit = check_overfitting(train_accuracy=0.99, val_accuracy=0.78, max_allowed_gap=0.10)
        self.assertTrue(overfit.is_overfitting)
        self.assertAlmostEqual(overfit.accuracy_gap, 0.21)

    def test_evaluate_model_statistics_full_report(self) -> None:
        rng = np.random.default_rng(7)
        n_classes = 5
        y_true = np.repeat(np.arange(n_classes), 20)
        y_prob = rng.uniform(0.01, 0.05, size=(100, n_classes))
        for i, cls in enumerate(y_true):
            y_prob[i, cls] = float(rng.uniform(0.70, 0.95))
        # Flip 6 predictions
        y_prob[0, 1] = 0.99
        y_prob[25, 2] = 0.99
        y_prob /= y_prob.sum(axis=1, keepdims=True)
        y_pred = np.argmax(y_prob, axis=1)

        report = evaluate_model_statistics(
            model_name="TestCNN",
            y_true=y_true,
            y_pred=y_pred,
            y_prob=y_prob,
            num_classes=n_classes,
            train_accuracy=0.99,
            val_accuracy=0.98,
            train_loss=0.05,
            val_loss=0.08,
        )

        report_dict = report.to_dict()
        self.assertIn("per_class_accuracy_shapiro", report_dict)
        self.assertIn("confidence_margin_shapiro", report_dict)
        self.assertIn("binomial_chance_test", report_dict)
        self.assertIn("chi_square_error_uniformity", report_dict)
        self.assertIn("overfitting_check", report_dict)
        self.assertTrue(report.binomial_chance_test.is_significant)
        self.assertFalse(report.overfitting_check.is_overfitting)

        console = report.format_console_summary()
        self.assertIn("Shapiro-Wilk", console)
        self.assertIn("Binomial vs Chance", console)
        self.assertIn("Chi-square Class Error Uniformity", console)


if __name__ == "__main__":
    unittest.main()
