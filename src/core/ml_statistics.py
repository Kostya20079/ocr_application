"""Statistical and machine learning evaluation tests for OCR models.

Provides hypothesis tests and diagnostic metrics beyond raw accuracy:
- Normality tests: Shapiro-Wilk (`shapiro`), D'Agostino-Pearson (`normaltest`),
  and Kolmogorov-Smirnov (`kstest`).
- Model significance & comparison tests: McNemar's test, adaptive Paired t-test /
  Wilcoxon signed-rank test (selected via Shapiro-Wilk on paired differences),
  Binomial chance-level test, and Chi-square class error uniformity test.
- Classification & calibration metrics: Macro/Weighted Precision, Recall, F1,
  Cohen's Kappa, Matthews Correlation Coefficient (MCC), Log Loss, Top-3 Accuracy,
  and Expected Calibration Error (ECE).
- MLOps generalization diagnostics: Train/Validation overfitting gap check.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

import numpy as np
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    log_loss,
    matthews_corrcoef,
    precision_recall_fscore_support,
    top_k_accuracy_score,
)


@dataclass(frozen=True)
class NormalityTestResult:
    """Result of a statistical normality test (e.g., Shapiro-Wilk)."""

    test_name: str
    statistic: float
    p_value: float
    is_normal: bool
    alpha: float
    sample_size: int
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PairedComparisonResult:
    """Result of a statistical hypothesis test (McNemar, Wilcoxon, t-test, Binomial, Chi-square)."""

    test_name: str
    statistic: float
    p_value: float
    is_significant: bool
    alpha: float
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ClassificationReportSummary:
    """Comprehensive classification and probability calibration metrics."""

    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_f1: float
    cohens_kappa: float
    mcc: float
    log_loss: float | None = None
    top_3_accuracy: float | None = None
    expected_calibration_error: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class OverfittingCheckResult:
    """Diagnostic comparing training vs validation performance for generalization gap."""

    train_accuracy: float
    val_accuracy: float
    accuracy_gap: float
    train_loss: float | None
    val_loss: float | None
    is_overfitting: bool
    max_allowed_gap: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MLStatisticalReport:
    """Aggregated ML statistical validation report for a trained classifier."""

    model_name: str
    num_samples: int
    num_classes: int
    classification: ClassificationReportSummary
    per_class_accuracy_shapiro: NormalityTestResult | None
    confidence_margin_shapiro: NormalityTestResult | None
    binomial_chance_test: PairedComparisonResult
    chi_square_error_uniformity: PairedComparisonResult
    overfitting_check: OverfittingCheckResult | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "num_samples": self.num_samples,
            "num_classes": self.num_classes,
            "classification": self.classification.to_dict(),
            "per_class_accuracy_shapiro": (
                self.per_class_accuracy_shapiro.to_dict() if self.per_class_accuracy_shapiro else None
            ),
            "confidence_margin_shapiro": (
                self.confidence_margin_shapiro.to_dict() if self.confidence_margin_shapiro else None
            ),
            "binomial_chance_test": self.binomial_chance_test.to_dict(),
            "chi_square_error_uniformity": self.chi_square_error_uniformity.to_dict(),
            "overfitting_check": self.overfitting_check.to_dict() if self.overfitting_check else None,
        }

    def format_console_summary(self) -> str:
        """Formats the ML statistical report as a readable multi-line console table."""
        bar = "=" * 80
        sub = "-" * 80
        c = self.classification
        lines = [
            bar,
            f" ML STATISTICAL EVALUATION: {self.model_name.upper()}",
            bar,
            f"Samples: {self.num_samples} | Classes evaluated: {self.num_classes}",
            f"Accuracy       : {c.accuracy * 100:.2f}% | Macro F1 : {c.macro_f1:.4f} | Weighted F1 : {c.weighted_f1:.4f}",
            f"Macro Precision: {c.macro_precision:.4f} | Macro Recall: {c.macro_recall:.4f}",
            f"Cohen's Kappa  : {c.cohens_kappa:.4f} | MCC      : {c.mcc:.4f}",
        ]
        if c.log_loss is not None:
            ece_str = f"{c.expected_calibration_error:.4f}" if c.expected_calibration_error is not None else "N/A"
            top3_str = f"{c.top_3_accuracy * 100:.2f}%" if c.top_3_accuracy is not None else "N/A"
            lines.append(f"Log Loss       : {c.log_loss:.4f} | Top-3 Acc: {top3_str} | ECE: {ece_str}")

        lines.append(sub)
        lines.append("STATISTICAL HYPOTHESIS TESTS:")
        if self.per_class_accuracy_shapiro is not None:
            sw = self.per_class_accuracy_shapiro
            lines.append(
                f"  • Shapiro-Wilk (per-class acc, n={sw.sample_size}): "
                f"W={sw.statistic:.4f}, p={sw.p_value:.4g}, normal={sw.is_normal}"
                + (f" [{sw.note}]" if sw.note else "")
            )
        if self.confidence_margin_shapiro is not None:
            sw_m = self.confidence_margin_shapiro
            lines.append(
                f"  • Shapiro-Wilk (confidence margins, n={sw_m.sample_size}): "
                f"W={sw_m.statistic:.4f}, p={sw_m.p_value:.4g}, normal={sw_m.is_normal}"
                + (f" [{sw_m.note}]" if sw_m.note else "")
            )
        bt = self.binomial_chance_test
        lines.append(
            f"  • Binomial vs Chance ({100.0 / max(1, self.num_classes):.2f}%): "
            f"p={bt.p_value:.4g}, beats_chance={bt.is_significant}"
        )
        cs = self.chi_square_error_uniformity
        lines.append(
            f"  • Chi-square Class Error Uniformity: "
            f"chi2={cs.statistic:.4f}, p={cs.p_value:.4g}, non_uniform_errors={cs.is_significant}"
        )
        if self.overfitting_check is not None:
            ov = self.overfitting_check
            lines.append(
                f"  • Overfitting Gap: train={ov.train_accuracy * 100:.2f}%, "
                f"val={ov.val_accuracy * 100:.2f}%, gap={ov.accuracy_gap * 100:.2f}% "
                f"(overfitting={ov.is_overfitting})"
            )
        lines.append(bar)
        return "\n".join(lines)


def _clean_finite_array(values: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).ravel()
    return arr[np.isfinite(arr)]


def run_shapiro_wilk_test(
    values: Sequence[float] | np.ndarray,
    alpha: float = 0.05,
    max_samples: int = 5000,
    seed: int = 42,
) -> NormalityTestResult:
    """Runs the Shapiro-Wilk test for normality ($H_0$: data is normally distributed).

    Handles constant arrays cleanly and deterministically subsamples when `n > 5000`
    (scipy's Shapiro-Wilk p-value limit).
    """
    arr = _clean_finite_array(values)
    n = int(arr.size)
    if n < 3:
        return NormalityTestResult(
            test_name="Shapiro-Wilk",
            statistic=float("nan"),
            p_value=float("nan"),
            is_normal=False,
            alpha=alpha,
            sample_size=n,
            note="Requires at least 3 samples",
        )

    note = ""
    if n > max_samples:
        rng = np.random.default_rng(seed)
        arr = rng.choice(arr, size=max_samples, replace=False)
        note = f"Subsampled {max_samples} of {n}"
        n = max_samples

    if np.ptp(arr) <= 1e-12:
        return NormalityTestResult(
            test_name="Shapiro-Wilk",
            statistic=1.0,
            p_value=1.0,
            is_normal=False,
            alpha=alpha,
            sample_size=n,
            note="Zero-variance constant input",
        )

    res = stats.shapiro(arr)
    stat = float(res.statistic)
    pval = float(res.pvalue)
    return NormalityTestResult(
        test_name="Shapiro-Wilk",
        statistic=stat,
        p_value=pval,
        is_normal=bool(pval > alpha),
        alpha=alpha,
        sample_size=n,
        note=note,
    )


def run_dagostino_pearson_test(
    values: Sequence[float] | np.ndarray,
    alpha: float = 0.05,
) -> NormalityTestResult:
    """Runs D'Agostino and Pearson's omnibus normality test (requires n >= 8)."""
    arr = _clean_finite_array(values)
    n = int(arr.size)
    if n < 8:
        return NormalityTestResult(
            test_name="D'Agostino-Pearson",
            statistic=float("nan"),
            p_value=float("nan"),
            is_normal=False,
            alpha=alpha,
            sample_size=n,
            note="Requires at least 8 samples",
        )
    if np.ptp(arr) <= 1e-12:
        return NormalityTestResult(
            test_name="D'Agostino-Pearson",
            statistic=0.0,
            p_value=1.0,
            is_normal=False,
            alpha=alpha,
            sample_size=n,
            note="Zero-variance constant input",
        )

    res = stats.normaltest(arr)
    stat = float(res.statistic)
    pval = float(res.pvalue)
    return NormalityTestResult(
        test_name="D'Agostino-Pearson",
        statistic=stat,
        p_value=pval,
        is_normal=bool(pval > alpha),
        alpha=alpha,
        sample_size=n,
    )


def run_ks_normality_test(
    values: Sequence[float] | np.ndarray,
    alpha: float = 0.05,
) -> NormalityTestResult:
    """Runs a one-sample Kolmogorov-Smirnov test against a standardized Normal(0, 1)."""
    arr = _clean_finite_array(values)
    n = int(arr.size)
    if n < 3:
        return NormalityTestResult(
            test_name="Kolmogorov-Smirnov",
            statistic=float("nan"),
            p_value=float("nan"),
            is_normal=False,
            alpha=alpha,
            sample_size=n,
            note="Requires at least 3 samples",
        )
    std = float(np.std(arr, ddof=1))
    if std <= 1e-12:
        return NormalityTestResult(
            test_name="Kolmogorov-Smirnov",
            statistic=0.0,
            p_value=1.0,
            is_normal=False,
            alpha=alpha,
            sample_size=n,
            note="Zero-variance constant input",
        )

    z = (arr - float(np.mean(arr))) / std
    res = stats.kstest(z, "norm")
    stat = float(res.statistic)
    pval = float(res.pvalue)
    return NormalityTestResult(
        test_name="Kolmogorov-Smirnov",
        statistic=stat,
        p_value=pval,
        is_normal=bool(pval > alpha),
        alpha=alpha,
        sample_size=n,
    )


def run_mcnemar_test(
    y_true: Sequence[Any] | np.ndarray,
    preds_a: Sequence[Any] | np.ndarray,
    preds_b: Sequence[Any] | np.ndarray,
    alpha: float = 0.05,
) -> PairedComparisonResult:
    """Runs McNemar's test comparing two classifiers on the exact same test samples.

    Uses the exact binomial test when discordant pairs (`n10 + n01`) < 25 and
    Edwards' continuity-corrected chi-square approximation otherwise.
    """
    yt = np.asarray(y_true)
    pa = np.asarray(preds_a)
    pb = np.asarray(preds_b)
    if not (yt.shape == pa.shape == pb.shape):
        raise ValueError(f"Shape mismatch: y_true={yt.shape}, preds_a={pa.shape}, preds_b={pb.shape}")

    correct_a = pa == yt
    correct_b = pb == yt

    n11 = int(np.sum(correct_a & correct_b))
    n10 = int(np.sum(correct_a & ~correct_b))
    n01 = int(np.sum(~correct_a & correct_b))
    n00 = int(np.sum(~correct_a & ~correct_b))

    discordant = n10 + n01
    details = {"n11": n11, "n10": n10, "n01": n01, "n00": n00, "discordant": discordant}

    if discordant == 0:
        return PairedComparisonResult(
            test_name="McNemar",
            statistic=0.0,
            p_value=1.0,
            is_significant=False,
            alpha=alpha,
            details={**details, "method": "no_discordant_pairs"},
        )

    if discordant < 25:
        pval = float(stats.binomtest(min(n10, n01), discordant, p=0.5, alternative="two-sided").pvalue)
        return PairedComparisonResult(
            test_name="McNemar (Exact Binomial)",
            statistic=float(min(n10, n01)),
            p_value=pval,
            is_significant=bool(pval < alpha),
            alpha=alpha,
            details={**details, "method": "exact_binomial"},
        )

    chi2_stat = float(((abs(n10 - n01) - 1.0) ** 2) / discordant)
    pval = float(stats.chi2.sf(chi2_stat, df=1))
    return PairedComparisonResult(
        test_name="McNemar (Continuity-Corrected Chi2)",
        statistic=chi2_stat,
        p_value=pval,
        is_significant=bool(pval < alpha),
        alpha=alpha,
        details={**details, "method": "chi2_edwards"},
    )


def compare_per_class_metrics(
    scores_a: Sequence[float] | np.ndarray,
    scores_b: Sequence[float] | np.ndarray,
    alpha: float = 0.05,
) -> PairedComparisonResult:
    """Compares two models' paired per-class (or per-fold) scores.

    First runs Shapiro-Wilk on paired differences `scores_a - scores_b`:
    - If normal (`p > alpha`), uses Parametric Paired Student's t-test.
    - Otherwise, uses Non-Parametric Wilcoxon Signed-Rank test.
    """
    a = np.asarray(scores_a, dtype=np.float64).ravel()
    b = np.asarray(scores_b, dtype=np.float64).ravel()
    if a.shape != b.shape or a.size < 3:
        raise ValueError(f"scores_a and scores_b must have equal length >= 3, got {a.size} and {b.size}")

    diff = a - b
    if np.allclose(diff, 0.0):
        return PairedComparisonResult(
            test_name="Paired Comparison (Identical Scores)",
            statistic=0.0,
            p_value=1.0,
            is_significant=False,
            alpha=alpha,
            details={"mean_diff": 0.0, "shapiro_p_value": 1.0, "selected_test": "none"},
        )

    normality = run_shapiro_wilk_test(diff, alpha=alpha)
    mean_diff = float(np.mean(diff))

    if normality.is_normal:
        res = stats.ttest_rel(a, b)
        return PairedComparisonResult(
            test_name="Paired t-test",
            statistic=float(res.statistic),
            p_value=float(res.pvalue),
            is_significant=bool(res.pvalue < alpha),
            alpha=alpha,
            details={
                "mean_diff": mean_diff,
                "shapiro_p_value": normality.p_value,
                "selected_test": "ttest_rel",
            },
        )

    res = stats.wilcoxon(diff, alternative="two-sided")
    return PairedComparisonResult(
        test_name="Wilcoxon Signed-Rank",
        statistic=float(res.statistic),
        p_value=float(res.pvalue),
        is_significant=bool(res.pvalue < alpha),
        alpha=alpha,
        details={
            "mean_diff": mean_diff,
            "shapiro_p_value": normality.p_value,
            "selected_test": "wilcoxon",
        },
    )


def run_binomial_chance_test(
    n_correct: int,
    n_total: int,
    num_classes: int,
    alpha: float = 0.05,
) -> PairedComparisonResult:
    """Tests whether observed accuracy significantly exceeds uniform random chance (1 / num_classes)."""
    if n_total <= 0 or num_classes < 2:
        raise ValueError(f"Invalid inputs: n_total={n_total}, num_classes={num_classes}")

    chance_p = 1.0 / num_classes
    res = stats.binomtest(k=n_correct, n=n_total, p=chance_p, alternative="greater")
    return PairedComparisonResult(
        test_name="Binomial Test vs Chance",
        statistic=float(n_correct / n_total),
        p_value=float(res.pvalue),
        is_significant=bool(res.pvalue < alpha),
        alpha=alpha,
        details={"n_correct": n_correct, "n_total": n_total, "chance_baseline": chance_p},
    )


def run_chi_square_class_error_test(
    y_true: Sequence[Any] | np.ndarray,
    y_pred: Sequence[Any] | np.ndarray,
    alpha: float = 0.05,
) -> PairedComparisonResult:
    """Chi-square test checking if error rates are uniform across character classes."""
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError("y_true and y_pred must be non-empty arrays of identical shape.")

    classes = np.unique(yt)
    if classes.size < 2:
        return PairedComparisonResult(
            test_name="Chi-square Class Error Uniformity",
            statistic=0.0,
            p_value=1.0,
            is_significant=False,
            alpha=alpha,
            details={"num_classes": int(classes.size), "note": "Requires >= 2 classes"},
        )

    table = []
    for cls in classes:
        mask = yt == cls
        correct = int(np.sum(yp[mask] == cls))
        incorrect = int(np.sum(yp[mask] != cls))
        table.append([correct, incorrect])

    contingency = np.asarray(table, dtype=np.int64)
    col_sums = contingency.sum(axis=0)
    if np.any(col_sums == 0):
        return PairedComparisonResult(
            test_name="Chi-square Class Error Uniformity",
            statistic=0.0,
            p_value=1.0,
            is_significant=False,
            alpha=alpha,
            details={"num_classes": int(classes.size), "note": "Uniform zero-error or zero-correct column"},
        )

    chi2_stat, pval, dof, _ = stats.chi2_contingency(contingency)
    return PairedComparisonResult(
        test_name="Chi-square Class Error Uniformity",
        statistic=float(chi2_stat),
        p_value=float(pval),
        is_significant=bool(pval < alpha),
        alpha=alpha,
        details={"dof": int(dof), "num_classes": int(classes.size)},
    )


def compute_expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Computes Expected Calibration Error (ECE) over predicted softmax confidences."""
    if y_true.size == 0:
        return 0.0
    confidences = np.max(y_prob, axis=1)
    predictions = np.argmax(y_prob, axis=1)
    accuracies = (predictions == y_true).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(y_true.size)
    for i in range(n_bins):
        low, high = bin_boundaries[i], bin_boundaries[i + 1]
        if i == 0:
            in_bin = (confidences >= low) & (confidences <= high)
        else:
            in_bin = (confidences > low) & (confidences <= high)
        count = int(np.sum(in_bin))
        if count > 0:
            bin_acc = float(np.mean(accuracies[in_bin]))
            bin_conf = float(np.mean(confidences[in_bin]))
            ece += (count / n) * abs(bin_acc - bin_conf)
    return float(ece)


def compute_classification_summary(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    y_prob: np.ndarray | None = None,
    labels: Sequence[int] | None = None,
) -> ClassificationReportSummary:
    """Computes classification metrics (F1, precision, recall, Kappa, MCC, ECE, log loss)."""
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)

    acc = float(accuracy_score(yt, yp))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        yt, yp, average="macro", zero_division=0
    )
    _, _, weighted_f1, _ = precision_recall_fscore_support(
        yt, yp, average="weighted", zero_division=0
    )
    kappa = float(cohen_kappa_score(yt, yp)) if np.unique(yt).size > 1 else 0.0
    mcc = float(matthews_corrcoef(yt, yp)) if np.unique(yt).size > 1 else 0.0

    loss_val: float | None = None
    top3_val: float | None = None
    ece_val: float | None = None

    if y_prob is not None and y_prob.ndim == 2 and y_prob.shape[0] == yt.size:
        n_classes = y_prob.shape[1]
        class_labels = list(labels) if labels is not None else list(range(n_classes))
        loss_val = float(log_loss(yt, y_prob, labels=class_labels))
        if n_classes > 3:
            top3_val = float(top_k_accuracy_score(yt, y_prob, k=3, labels=class_labels))
        ece_val = compute_expected_calibration_error(yt, y_prob)

    return ClassificationReportSummary(
        accuracy=acc,
        macro_precision=float(macro_p),
        macro_recall=float(macro_r),
        macro_f1=float(macro_f1),
        weighted_f1=float(weighted_f1),
        cohens_kappa=kappa,
        mcc=mcc,
        log_loss=loss_val,
        top_3_accuracy=top3_val,
        expected_calibration_error=ece_val,
    )


def check_overfitting(
    train_accuracy: float,
    val_accuracy: float,
    train_loss: float | None = None,
    val_loss: float | None = None,
    max_allowed_gap: float = 0.10,
) -> OverfittingCheckResult:
    """Evaluates whether the train-vs-validation accuracy gap exceeds `max_allowed_gap`."""
    gap = float(train_accuracy - val_accuracy)
    return OverfittingCheckResult(
        train_accuracy=float(train_accuracy),
        val_accuracy=float(val_accuracy),
        accuracy_gap=gap,
        train_loss=float(train_loss) if train_loss is not None else None,
        val_loss=float(val_loss) if val_loss is not None else None,
        is_overfitting=bool(gap > max_allowed_gap),
        max_allowed_gap=float(max_allowed_gap),
    )


def evaluate_model_statistics(
    model_name: str,
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    y_prob: np.ndarray | None = None,
    num_classes: int | None = None,
    train_accuracy: float | None = None,
    val_accuracy: float | None = None,
    train_loss: float | None = None,
    val_loss: float | None = None,
    alpha: float = 0.05,
) -> MLStatisticalReport:
    """Runs the complete suite of ML and statistical evaluation checks on predictions."""
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    unique_classes = np.unique(yt)
    n_classes = num_classes if num_classes is not None else max(2, int(unique_classes.size))

    summary = compute_classification_summary(
        yt,
        yp,
        y_prob=y_prob,
        labels=list(range(n_classes)) if y_prob is not None else None,
    )

    per_class_accs = [float(np.mean(yp[yt == c] == c)) for c in unique_classes]
    per_class_shapiro = (
        run_shapiro_wilk_test(per_class_accs, alpha=alpha)
        if len(per_class_accs) >= 3
        else None
    )

    margin_shapiro: NormalityTestResult | None = None
    if y_prob is not None and y_prob.ndim == 2 and y_prob.shape[1] >= 2 and y_prob.shape[0] >= 3:
        sorted_probs = np.sort(y_prob, axis=1)
        margins = sorted_probs[:, -1] - sorted_probs[:, -2]
        margin_shapiro = run_shapiro_wilk_test(margins, alpha=alpha)

    n_correct = int(np.sum(yp == yt))
    binomial_res = run_binomial_chance_test(
        n_correct=n_correct,
        n_total=int(yt.size),
        num_classes=n_classes,
        alpha=alpha,
    )
    chi2_res = run_chi_square_class_error_test(yt, yp, alpha=alpha)

    ov_check: OverfittingCheckResult | None = None
    if train_accuracy is not None and val_accuracy is not None:
        ov_check = check_overfitting(
            train_accuracy=train_accuracy,
            val_accuracy=val_accuracy,
            train_loss=train_loss,
            val_loss=val_loss,
        )

    return MLStatisticalReport(
        model_name=model_name,
        num_samples=int(yt.size),
        num_classes=int(unique_classes.size),
        classification=summary,
        per_class_accuracy_shapiro=per_class_shapiro,
        confidence_margin_shapiro=margin_shapiro,
        binomial_chance_test=binomial_res,
        chi_square_error_uniformity=chi2_res,
        overfitting_check=ov_check,
    )
