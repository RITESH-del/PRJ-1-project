"""Clinical biostatistics: DeLong, Wilson, patient bootstrap, and ECE."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
from scipy import optimize, stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

from tb_detection.core.eval.thresholds import (
    FORBIDDEN_TUNING_SPLITS,
    DataLeakageError,
    assert_no_test_leakage,
    evaluate_threshold_grid,
)

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ConfidenceInterval:
    """Statistical confidence interval for an estimated scalar metric."""

    estimate: float
    ci_lower: float
    ci_upper: float
    confidence_level: float = 0.95
    standard_error: float = 0.0
    method: str = "wilson"

    def to_dict(self) -> dict[str, Any]:
        """Convert confidence interval to dictionary representation."""
        return {
            "estimate": round(float(self.estimate), 6),
            "ci_lower": round(float(self.ci_lower), 6),
            "ci_upper": round(float(self.ci_upper), 6),
            "confidence_level": float(self.confidence_level),
            "standard_error": round(float(self.standard_error), 6),
            "method": str(self.method),
        }

    def format_str(self, percentage: bool = False, digits: int = 2) -> str:
        """Format estimate and 95% CI as readable clinical string."""
        scale = 100.0 if percentage else 1.0
        pct = "%" if percentage else ""
        cl = int(round(self.confidence_level * 100))
        est = self.estimate * scale
        lo = self.ci_lower * scale
        hi = self.ci_upper * scale
        return (
            f"{est:.{digits}f}{pct} "
            f"({cl}% CI: {lo:.{digits}f}{pct} - {hi:.{digits}f}{pct})"
        )


@dataclass(frozen=True)
class CalibrationBin:
    """Calibration statistics for an individual probability bin."""

    bin_id: int
    bin_lower: float
    bin_upper: float
    sample_count: int
    mean_predicted_prob: float
    observed_positive_rate: float
    observed_ci_lower: float
    observed_ci_upper: float

    def to_dict(self) -> dict[str, Any]:
        """Convert calibration bin to dictionary."""
        return {
            "bin_id": self.bin_id,
            "bin_lower": round(self.bin_lower, 4),
            "bin_upper": round(self.bin_upper, 4),
            "sample_count": self.sample_count,
            "mean_predicted_prob": round(self.mean_predicted_prob, 4),
            "observed_positive_rate": round(self.observed_positive_rate, 4),
            "observed_ci_lower": round(self.observed_ci_lower, 4),
            "observed_ci_upper": round(self.observed_ci_upper, 4),
        }


@dataclass(frozen=True)
class CalibrationCurveResult:
    """Bootstrap calibration curve result."""

    brier_score: float
    brier_ci_lower: float
    brier_ci_upper: float
    expected_calibration_error: float
    ece_ci_lower: float
    ece_ci_upper: float
    maximum_calibration_error: float
    calibration_slope: float
    calibration_intercept: float
    bins: list[CalibrationBin]
    n_bootstrap: int
    confidence_level: float = 0.95

    def to_dict(self) -> dict[str, Any]:
        """Convert calibration result to dictionary."""
        return {
            "brier_score": round(self.brier_score, 6),
            "brier_ci": [
                round(self.brier_ci_lower, 6),
                round(self.brier_ci_upper, 6),
            ],
            "expected_calibration_error": round(
                self.expected_calibration_error, 6
            ),
            "ece_ci": [
                round(self.ece_ci_lower, 6),
                round(self.ece_ci_upper, 6),
            ],
            "maximum_calibration_error": round(
                self.maximum_calibration_error, 6
            ),
            "calibration_slope": round(self.calibration_slope, 4),
            "calibration_intercept": round(self.calibration_intercept, 4),
            "n_bootstrap": self.n_bootstrap,
            "confidence_level": self.confidence_level,
            "bins": [b.to_dict() for b in self.bins],
        }


@dataclass(frozen=True)
class ClinicalEvaluationReport:
    """Audited clinical evaluation report with confidence intervals."""

    split_name: str
    sample_count: int
    normal_count: int
    tb_count: int
    threshold: float
    is_locked_threshold: bool
    tuning_criterion: str
    tuning_split: str | None
    confusion_matrix: list[list[int]]
    roc_auc: ConfidenceInterval
    sensitivity: ConfidenceInterval
    specificity: ConfidenceInterval
    accuracy: ConfidenceInterval
    positive_predictive_value: ConfidenceInterval
    negative_predictive_value: ConfidenceInterval
    f1_score: float
    brier_score: float
    who_tpp_compliant: bool
    calibration: CalibrationCurveResult | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert evaluation report to dictionary."""
        out: dict[str, Any] = {
            "split_name": self.split_name,
            "sample_count": self.sample_count,
            "normal_count": self.normal_count,
            "tb_count": self.tb_count,
            "threshold": round(self.threshold, 4),
            "is_locked_threshold": self.is_locked_threshold,
            "tuning_criterion": self.tuning_criterion,
            "tuning_split": self.tuning_split,
            "confusion_matrix": self.confusion_matrix,
            "roc_auc": self.roc_auc.to_dict(),
            "sensitivity": self.sensitivity.to_dict(),
            "specificity": self.specificity.to_dict(),
            "accuracy": self.accuracy.to_dict(),
            "positive_predictive_value": (
                self.positive_predictive_value.to_dict()
            ),
            "negative_predictive_value": (
                self.negative_predictive_value.to_dict()
            ),
            "f1_score": round(self.f1_score, 4),
            "brier_score": round(self.brier_score, 6),
            "who_tpp_compliant": self.who_tpp_compliant,
        }
        if self.calibration is not None:
            out["calibration"] = self.calibration.to_dict()
        return out


class TemperatureScaler:
    """Scalar temperature calibration fitted strictly on validation data."""

    def __init__(self, temperature: float = 1.0) -> None:
        self.temperature = float(temperature)

    @staticmethod
    def probs_to_logits(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        """Convert binary probabilities to logits ``log(p / (1 - p))``."""
        clipped = np.clip(np.asarray(probs, dtype=float), eps, 1.0 - eps)
        return np.log(clipped / (1.0 - clipped))

    def transform(self, probs: np.ndarray) -> np.ndarray:
        """Apply fitted temperature scaling to predicted probabilities."""
        logits = self.probs_to_logits(probs)
        scaled = logits / max(1e-4, self.temperature)
        return 1.0 / (1.0 + np.exp(-scaled))

    def fit(
        self,
        y_val_true: np.ndarray,
        y_val_prob: np.ndarray,
        *,
        split_name: str = "val",
    ) -> float:
        """Fit temperature ``T`` by minimizing validation NLL."""
        assert_no_test_leakage(split_name, action="temperature scaling")
        y_t = np.asarray(y_val_true, dtype=float)
        logits = self.probs_to_logits(y_val_prob)

        def nll(log_t: float) -> float:
            temp = float(np.exp(log_t))
            scaled = logits / temp
            p = np.clip(1.0 / (1.0 + np.exp(-scaled)), 1e-7, 1.0 - 1e-7)
            loss = y_t * np.log(p) + (1.0 - y_t) * np.log(1.0 - p)
            return float(-np.mean(loss))

        res = optimize.minimize_scalar(
            nll, bounds=(-2.3, 2.3), method="bounded"
        )
        self.temperature = float(np.exp(res.x))
        return self.temperature


def compute_patient_bootstrap_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    patient_ids: Sequence[str],
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    *,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> ConfidenceInterval:
    """Compute patient-clustered bootstrap confidence interval."""
    y_t = np.asarray(y_true)
    y_s = np.asarray(y_score)
    if len(y_t) != len(y_s) or len(y_t) != len(patient_ids):
        raise ValueError(
            "y_true, y_score, and patient_ids must have equal length"
        )

    point = float(metric_fn(y_t, y_s))
    patient_to_idx: dict[str, list[int]] = {}
    for idx, pid in enumerate(patient_ids):
        patient_to_idx.setdefault(str(pid), []).append(idx)

    clusters = [np.array(idxs, dtype=int) for idxs in patient_to_idx.values()]
    n_clusters = len(clusters)
    if n_clusters < 2:
        return ConfidenceInterval(
            estimate=point,
            ci_lower=point,
            ci_upper=point,
            confidence_level=confidence_level,
            standard_error=0.0,
            method="patient_bootstrap",
        )

    rng = np.random.default_rng(seed)
    boot_vals: list[float] = []
    for _ in range(n_bootstrap):
        chosen = rng.integers(0, n_clusters, size=n_clusters)
        sample_idx = np.concatenate([clusters[i] for i in chosen])
        try:
            val = float(metric_fn(y_t[sample_idx], y_s[sample_idx]))
            if not np.isnan(val):
                boot_vals.append(val)
        except ValueError:
            continue

    if not boot_vals:
        return ConfidenceInterval(
            estimate=point,
            ci_lower=point,
            ci_upper=point,
            confidence_level=confidence_level,
            standard_error=0.0,
            method="patient_bootstrap",
        )

    alpha = 1.0 - confidence_level
    q_lo = 100.0 * alpha / 2.0
    q_hi = 100.0 * (1.0 - alpha / 2.0)
    lo, hi = np.percentile(boot_vals, [q_lo, q_hi])
    se = float(np.std(boot_vals, ddof=1)) if len(boot_vals) > 1 else 0.0
    return ConfidenceInterval(
        estimate=point,
        ci_lower=float(lo),
        ci_upper=float(hi),
        confidence_level=confidence_level,
        standard_error=se,
        method="patient_bootstrap",
    )


def compute_delong_structural_components(
    x_pos: np.ndarray,
    y_neg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute DeLong structural components V10 and V01 handling ties."""
    m = len(x_pos)
    n = len(y_neg)
    if m < 1 or n < 1:
        raise ValueError(
            "Must have at least 1 positive and 1 negative sample."
        )

    sorted_y = np.sort(y_neg)
    left_y = np.searchsorted(sorted_y, x_pos, side="left")
    right_y = np.searchsorted(sorted_y, x_pos, side="right")
    v10 = (left_y + right_y) / (2.0 * float(n))

    sorted_x = np.sort(x_pos)
    left_x = np.searchsorted(sorted_x, y_neg, side="left")
    right_x = np.searchsorted(sorted_x, y_neg, side="right")
    v01 = 1.0 - (left_x + right_x) / (2.0 * float(m))
    return v10, v01


def delong_roc_variance(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> tuple[float, float]:
    """Compute non-parametric ROC-AUC and its DeLong variance."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)

    pos = y_prob_arr[y_true_arr == 1]
    neg = y_prob_arr[y_true_arr == 0]
    m = len(pos)
    n = len(neg)

    if m < 2 or n < 2:
        raise ValueError(
            f"DeLong variance requires at least 2 samples per class. "
            f"Found {m} positives and {n} negatives."
        )

    v10, v01 = compute_delong_structural_components(pos, neg)
    auc = float(np.mean(v10))
    s10 = float(np.var(v10, ddof=1))
    s01 = float(np.var(v01, ddof=1))
    var_auc = (s10 / float(m)) + (s01 / float(n))
    return auc, max(0.0, var_auc)


def compute_delong_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    confidence_level: float = 0.95,
) -> ConfidenceInterval:
    """Compute DeLong 95% confidence interval for ROC-AUC."""
    if not (0.0 < confidence_level < 1.0):
        raise ValueError("confidence_level must be between 0 and 1.")

    auc, var_auc = delong_roc_variance(y_true, y_prob)
    se = float(np.sqrt(var_auc))
    alpha = 1.0 - confidence_level
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))

    ci_lower = max(0.0, auc - z * se)
    ci_upper = min(1.0, auc + z * se)
    return ConfidenceInterval(
        estimate=auc,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        confidence_level=confidence_level,
        standard_error=se,
        method="delong",
    )


def delong_roc_test(
    y_true: np.ndarray,
    y_prob_a: np.ndarray,
    y_prob_b: np.ndarray,
) -> tuple[float, float, float]:
    """Perform paired DeLong test to compare correlated ROC curves."""
    y_true_arr = np.asarray(y_true, dtype=int)
    pos_idx = y_true_arr == 1
    neg_idx = y_true_arr == 0
    m = int(np.sum(pos_idx))
    n = int(np.sum(neg_idx))

    if m < 2 or n < 2:
        raise ValueError("Requires >= 2 samples per class.")

    pa = np.asarray(y_prob_a, dtype=float)
    pb = np.asarray(y_prob_b, dtype=float)

    v10_a, v01_a = compute_delong_structural_components(
        pa[pos_idx], pa[neg_idx]
    )
    v10_b, v01_b = compute_delong_structural_components(
        pb[pos_idx], pb[neg_idx]
    )

    diff = float(np.mean(v10_a)) - float(np.mean(v10_b))
    cov10 = float(np.cov(v10_a, v10_b, ddof=1)[0, 1])
    cov01 = float(np.cov(v01_a, v01_b, ddof=1)[0, 1])
    cov_auc = (cov10 / float(m)) + (cov01 / float(n))

    var_a = (float(np.var(v10_a, ddof=1)) / m) + (
        float(np.var(v01_a, ddof=1)) / n
    )
    var_b = (float(np.var(v10_b, ddof=1)) / m) + (
        float(np.var(v01_b, ddof=1)) / n
    )

    var_diff = max(1e-12, float(var_a + var_b - 2.0 * cov_auc))
    se_diff = float(np.sqrt(var_diff))
    z = diff / se_diff
    p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
    return diff, z, p_val


def compute_wilson_score_interval(
    successes: int,
    total: int,
    confidence_level: float = 0.95,
) -> ConfidenceInterval:
    """Compute Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        raise ValueError(f"Total trials must be > 0. Received total={total}.")
    if successes < 0 or successes > total:
        raise ValueError(
            f"Successes ({successes}) must be between 0 and total ({total})."
        )
    if not (0.0 < confidence_level < 1.0):
        raise ValueError("confidence_level must be between 0 and 1.")

    p = float(successes) / float(total)
    alpha = 1.0 - confidence_level
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    z2 = z * z
    n = float(total)

    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    margin = (z / denom) * float(
        np.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n)))
    )

    ci_lower = 0.0 if successes == 0 else max(0.0, float(center - margin))
    ci_upper = 1.0 if successes == total else min(1.0, float(center + margin))
    se = float(np.sqrt(p * (1.0 - p) / n))

    return ConfidenceInterval(
        estimate=p,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        confidence_level=confidence_level,
        standard_error=se,
        method="wilson",
    )


def compute_diagnostic_wilson_intervals(
    cm: list[list[int]] | np.ndarray,
    confidence_level: float = 0.95,
) -> dict[str, ConfidenceInterval]:
    """Compute Wilson score intervals for diagnostic performance metrics."""
    arr = np.asarray(cm, dtype=int)
    tn, fp = int(arr[0, 0]), int(arr[0, 1])
    fn, tp = int(arr[1, 0]), int(arr[1, 1])

    positives = tp + fn
    negatives = tn + fp
    total = positives + negatives
    pred_pos = tp + fp
    pred_neg = tn + fn

    empty = ConfidenceInterval(
        0.0, 0.0, 0.0, confidence_level, method="wilson"
    )
    return {
        "sensitivity": (
            compute_wilson_score_interval(tp, positives, confidence_level)
            if positives > 0
            else empty
        ),
        "specificity": (
            compute_wilson_score_interval(tn, negatives, confidence_level)
            if negatives > 0
            else empty
        ),
        "accuracy": (
            compute_wilson_score_interval(tp + tn, total, confidence_level)
            if total > 0
            else empty
        ),
        "positive_predictive_value": (
            compute_wilson_score_interval(tp, pred_pos, confidence_level)
            if pred_pos > 0
            else empty
        ),
        "negative_predictive_value": (
            compute_wilson_score_interval(tn, pred_neg, confidence_level)
            if pred_neg > 0
            else empty
        ),
    }


def _fit_calibration_logistic(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> tuple[float, float]:
    eps = 1e-6
    p_clipped = np.clip(y_prob, eps, 1.0 - eps)
    logit_p = np.log(p_clipped / (1.0 - p_clipped)).reshape(-1, 1)

    if len(np.unique(y_true)) < 2:
        return 1.0, 0.0

    lr = LogisticRegression(C=1e5, solver="lbfgs")
    lr.fit(logit_p, y_true)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def _compute_bin_stats(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    bin_lower: float,
    bin_upper: float,
    bin_id: int,
) -> CalibrationBin:
    if bin_id == 0:
        mask = (y_prob >= bin_lower) & (y_prob <= bin_upper)
    else:
        mask = (y_prob > bin_lower) & (y_prob <= bin_upper)

    count = int(np.sum(mask))
    if count == 0:
        midpoint = (bin_lower + bin_upper) / 2.0
        return CalibrationBin(
            bin_id=bin_id,
            bin_lower=bin_lower,
            bin_upper=bin_upper,
            sample_count=0,
            mean_predicted_prob=midpoint,
            observed_positive_rate=0.0,
            observed_ci_lower=0.0,
            observed_ci_upper=0.0,
        )

    mean_p = float(np.mean(y_prob[mask]))
    obs_k = int(np.sum(y_true[mask]))
    obs_rate = float(obs_k) / float(count)
    wil = compute_wilson_score_interval(obs_k, count)

    return CalibrationBin(
        bin_id=bin_id,
        bin_lower=bin_lower,
        bin_upper=bin_upper,
        sample_count=count,
        mean_predicted_prob=mean_p,
        observed_positive_rate=obs_rate,
        observed_ci_lower=wil.ci_lower,
        observed_ci_upper=wil.ci_upper,
    )


def compute_bootstrap_calibration(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
    n_bootstrap: int = 500,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> CalibrationCurveResult:
    """Compute bootstrap calibration curves, ECE, and Brier score."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_prob, dtype=float)
    n = len(y_t)
    if n < 10:
        raise ValueError("Requires at least 10 samples for calibration.")

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[CalibrationBin] = []
    ece_num = 0.0
    mce = 0.0

    for i in range(n_bins):
        b = _compute_bin_stats(
            y_t, y_p, float(bin_edges[i]), float(bin_edges[i + 1]), i
        )
        bins.append(b)
        if b.sample_count > 0:
            diff = abs(b.observed_positive_rate - b.mean_predicted_prob)
            ece_num += diff * float(b.sample_count)
            mce = max(mce, diff)

    point_ece = float(ece_num / float(n))
    point_brier = float(np.mean((y_p - y_t) ** 2))
    slope, intercept = _fit_calibration_logistic(y_t, y_p)

    rng = np.random.default_rng(seed)
    boot_briers: list[float] = []
    boot_eces: list[float] = []

    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        b_yt = y_t[idx]
        b_yp = y_p[idx]
        boot_briers.append(float(np.mean((b_yp - b_yt) ** 2)))

        b_ece_num = 0.0
        for i in range(n_bins):
            lo, hi = bin_edges[i], bin_edges[i + 1]
            m = (
                (b_yp >= lo) & (b_yp <= hi)
                if i == 0
                else (b_yp > lo) & (b_yp <= hi)
            )
            cnt = int(np.sum(m))
            if cnt > 0:
                obs_r = float(np.sum(b_yt[m])) / float(cnt)
                pred_r = float(np.mean(b_yp[m]))
                b_ece_num += abs(obs_r - pred_r) * float(cnt)
        boot_eces.append(float(b_ece_num / float(n)))

    alpha = 1.0 - confidence_level
    q_lo = 100.0 * alpha / 2.0
    q_hi = 100.0 * (1.0 - alpha / 2.0)
    brier_ci = np.percentile(boot_briers, [q_lo, q_hi])
    ece_ci = np.percentile(boot_eces, [q_lo, q_hi])

    return CalibrationCurveResult(
        brier_score=point_brier,
        brier_ci_lower=float(brier_ci[0]),
        brier_ci_upper=float(brier_ci[1]),
        expected_calibration_error=point_ece,
        ece_ci_lower=float(ece_ci[0]),
        ece_ci_upper=float(ece_ci[1]),
        maximum_calibration_error=float(mce),
        calibration_slope=slope,
        calibration_intercept=intercept,
        bins=bins,
        n_bootstrap=n_bootstrap,
        confidence_level=confidence_level,
    )


class ClinicalThresholdLock:
    """Threshold manager enforcing validation-only tuning and test lock."""

    def __init__(
        self,
        threshold: float = 0.50,
        is_locked: bool = False,
        criterion: str = "fixed",
        tuning_split: str | None = None,
        val_metrics: dict[str, Any] | None = None,
    ) -> None:
        self._threshold = float(threshold)
        self._is_locked = bool(is_locked)
        self._criterion = str(criterion)
        self._tuning_split = tuning_split
        self._val_metrics = val_metrics or {}

    @property
    def threshold(self) -> float:
        """The active classification decision threshold."""
        return self._threshold

    @property
    def is_locked(self) -> bool:
        """Whether the threshold is permanently locked."""
        return self._is_locked

    @property
    def criterion(self) -> str:
        """The optimization objective used during threshold tuning."""
        return self._criterion

    @property
    def tuning_split(self) -> str | None:
        """Name of the split where the threshold was tuned."""
        return self._tuning_split

    @property
    def val_metrics(self) -> dict[str, Any]:
        """Performance metrics achieved on the tuning split."""
        return self._val_metrics

    def lock(self) -> None:
        """Permanently freeze the threshold."""
        self._is_locked = True

    @classmethod
    def tune_on_validation(
        cls,
        y_val_true: np.ndarray,
        y_val_prob: np.ndarray,
        split_name: str = "val",
        criterion: str = "youden",
        target_sensitivity: float = 0.90,
        steps: int = 161,
    ) -> ClinicalThresholdLock:
        """Search and lock the optimal threshold on validation data."""
        best_tau, best_metrics = evaluate_threshold_grid(
            y_val_true,
            y_val_prob,
            split_name=split_name,
            criterion=criterion,
            target_sensitivity=target_sensitivity,
            steps=steps,
        )
        return cls(
            threshold=best_tau,
            is_locked=True,
            criterion=criterion,
            tuning_split=split_name,
            val_metrics=best_metrics,
        )

    def evaluate(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        split_name: str = "test",
        compute_calibration: bool = False,
        n_bootstrap: int = 500,
        seed: int = 42,
    ) -> ClinicalEvaluationReport:
        """Evaluate predictions strictly at the locked threshold."""
        if not self._is_locked:
            raise RuntimeError(
                "Threshold must be locked before evaluation on test splits."
            )

        y_t = np.asarray(y_true, dtype=int)
        y_p = np.asarray(y_prob, dtype=float)
        preds = (y_p >= self._threshold).astype(int)

        cm = confusion_matrix(y_t, preds, labels=[0, 1])
        cm_list = cm.tolist()
        tn, fp = int(cm[0, 0]), int(cm[0, 1])
        fn, tp = int(cm[1, 0]), int(cm[1, 1])

        normal_count = tn + fp
        tb_count = tp + fn
        sample_count = normal_count + tb_count

        wilson_metrics = compute_diagnostic_wilson_intervals(cm)
        delong_auc = compute_delong_ci(y_t, y_p)

        prec = wilson_metrics["positive_predictive_value"].estimate
        sens = wilson_metrics["sensitivity"].estimate
        f1 = (
            float(2.0 * prec * sens / (prec + sens))
            if (prec + sens) > 0
            else 0.0
        )
        brier = float(np.mean((y_p - y_t) ** 2))
        who_tpp = (sens >= 0.90) and (
            wilson_metrics["specificity"].estimate >= 0.70
        )

        cal_res = None
        if compute_calibration:
            cal_res = compute_bootstrap_calibration(
                y_t, y_p, n_bootstrap=n_bootstrap, seed=seed
            )

        return ClinicalEvaluationReport(
            split_name=split_name,
            sample_count=sample_count,
            normal_count=normal_count,
            tb_count=tb_count,
            threshold=self._threshold,
            is_locked_threshold=True,
            tuning_criterion=self._criterion,
            tuning_split=self._tuning_split,
            confusion_matrix=cm_list,
            roc_auc=delong_auc,
            sensitivity=wilson_metrics["sensitivity"],
            specificity=wilson_metrics["specificity"],
            accuracy=wilson_metrics["accuracy"],
            positive_predictive_value=wilson_metrics[
                "positive_predictive_value"
            ],
            negative_predictive_value=wilson_metrics[
                "negative_predictive_value"
            ],
            f1_score=f1,
            brier_score=brier,
            who_tpp_compliant=who_tpp,
            calibration=cal_res,
        )


def evaluate_with_clinical_biostatistics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
    split_name: str = "test",
    compute_calibration: bool = True,
    n_bootstrap: int = 500,
    seed: int = 42,
) -> ClinicalEvaluationReport:
    """Evaluate diagnostic model at a fixed threshold with biostatistics."""
    lock = ClinicalThresholdLock(
        threshold=threshold,
        is_locked=True,
        criterion="pre-specified",
        tuning_split=None,
    )
    return lock.evaluate(
        y_true=y_true,
        y_prob=y_prob,
        split_name=split_name,
        compute_calibration=compute_calibration,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )


__all__ = [
    "CalibrationBin",
    "CalibrationCurveResult",
    "ClinicalEvaluationReport",
    "ClinicalThresholdLock",
    "ConfidenceInterval",
    "DataLeakageError",
    "FORBIDDEN_TUNING_SPLITS",
    "TemperatureScaler",
    "assert_no_test_leakage",
    "compute_bootstrap_calibration",
    "compute_delong_ci",
    "compute_delong_structural_components",
    "compute_diagnostic_wilson_intervals",
    "compute_patient_bootstrap_ci",
    "compute_wilson_score_interval",
    "delong_roc_test",
    "delong_roc_variance",
    "evaluate_with_clinical_biostatistics",
]
