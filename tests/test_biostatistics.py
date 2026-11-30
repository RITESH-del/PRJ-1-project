"""Unit tests for clinical biostatistics, DeLong CI, Wilson CI, calibration."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from tb_detection_model.models.biostatistics import (
    CalibrationCurveResult,
    ClinicalEvaluationReport,
    ClinicalThresholdLock,
    ConfidenceInterval,
    DataLeakageError,
    assert_no_test_leakage,
    compute_bootstrap_calibration,
    compute_delong_ci,
    compute_delong_structural_components,
    compute_diagnostic_wilson_intervals,
    compute_wilson_score_interval,
    delong_roc_test,
    delong_roc_variance,
    evaluate_with_clinical_biostatistics,
)


class TestDeLongROC:
    """Test suite for DeLong ROC-AUC variance, CIs, and paired tests."""

    def test_delong_structural_components_mean_equals_auc(self):
        """Structural components V10 and V01 must have sample mean = AUC."""
        pos = np.array([0.6, 0.7, 0.8, 0.9])
        neg = np.array([0.1, 0.2, 0.3, 0.5])
        v10, v01 = compute_delong_structural_components(pos, neg)

        assert len(v10) == len(pos)
        assert len(v01) == len(neg)
        assert np.isclose(np.mean(v10), 1.0)
        assert np.isclose(np.mean(v01), 1.0)

    def test_delong_structural_components_with_ties(self):
        """Ties must be assigned half weight (0.5)."""
        pos = np.array([0.5, 0.8])
        neg = np.array([0.2, 0.5])
        v10, v01 = compute_delong_structural_components(pos, neg)

        # For pos[0]=0.5: vs 0.2 (1.0), vs 0.5 (0.5) -> sum 1.5 -> /2 = 0.75
        # For pos[1]=0.8: vs 0.2 (1.0), vs 0.5 (1.0) -> sum 2.0 -> /2 = 1.0
        assert np.isclose(v10[0], 0.75)
        assert np.isclose(v10[1], 1.0)
        assert np.isclose(np.mean(v10), 0.875)
        assert np.isclose(np.mean(v01), 0.875)

    def test_delong_roc_variance_matches_sklearn_auc(self):
        """DeLong AUC point estimate must match scikit-learn roc_auc_score."""
        y_true = np.array([0, 0, 0, 1, 1, 1])
        y_prob = np.array([0.1, 0.2, 0.5, 0.4, 0.7, 0.8])

        auc_delong, var_delong = delong_roc_variance(y_true, y_prob)
        auc_sklearn = roc_auc_score(y_true, y_prob)

        assert np.isclose(auc_delong, auc_sklearn)
        assert var_delong > 0.0

    def test_delong_roc_variance_perfect_and_degenerate(self):
        """Perfect separation has AUC=1.0 and zero variance."""
        y_true = np.array([0, 0, 1, 1])
        y_prob = np.array([0.1, 0.2, 0.8, 0.9])

        auc, var_auc = delong_roc_variance(y_true, y_prob)
        assert np.isclose(auc, 1.0)
        assert np.isclose(var_auc, 0.0)

    def test_delong_requires_at_least_two_samples_per_class(self):
        """DeLong variance raises ValueError if fewer than 2 samples/class."""
        with pytest.raises(ValueError, match="at least 2 samples per class"):
            delong_roc_variance(
                np.array([0, 1, 1]), np.array([0.1, 0.8, 0.9])
            )

        with pytest.raises(ValueError, match="at least 2 samples per class"):
            delong_roc_variance(
                np.array([0, 0, 1]), np.array([0.1, 0.2, 0.9])
            )

    def test_compute_delong_ci_bounds_and_format(self):
        """Verify CI bounds, coverage, and string formatting."""
        y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        y_prob = np.array([0.1, 0.2, 0.3, 0.6, 0.4, 0.7, 0.8, 0.9])

        ci = compute_delong_ci(y_true, y_prob, confidence_level=0.95)
        assert isinstance(ci, ConfidenceInterval)
        assert 0.0 <= ci.ci_lower <= ci.estimate <= ci.ci_upper <= 1.0
        assert ci.method == "delong"
        assert ci.confidence_level == 0.95
        assert ci.standard_error > 0.0

        d = ci.to_dict()
        assert "estimate" in d
        assert "ci_lower" in d
        assert "ci_upper" in d

        fmt = ci.format_str(percentage=True)
        assert "%" in fmt
        assert "95% CI:" in fmt

    def test_compute_delong_ci_level_sensitivity(self):
        """Higher confidence level should yield a wider confidence interval."""
        y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        y_prob = np.array([0.1, 0.2, 0.4, 0.5, 0.3, 0.6, 0.8, 0.9])

        ci_90 = compute_delong_ci(y_true, y_prob, confidence_level=0.90)
        ci_99 = compute_delong_ci(y_true, y_prob, confidence_level=0.99)

        width_90 = ci_90.ci_upper - ci_90.ci_lower
        width_99 = ci_99.ci_upper - ci_99.ci_lower
        assert width_99 > width_90

    def test_delong_roc_test_identical_models(self):
        """Comparing identical models must produce diff=0, z=0, p=1.0."""
        y_true = np.array([0, 0, 0, 1, 1, 1])
        y_prob = np.array([0.1, 0.2, 0.4, 0.6, 0.7, 0.9])

        diff, z, p_val = delong_roc_test(y_true, y_prob, y_prob)
        assert np.isclose(diff, 0.0)
        assert np.isclose(z, 0.0)
        assert np.isclose(p_val, 1.0)

    def test_delong_roc_test_significant_difference(self):
        """Model with high AUC vs random guessing shows significant p."""
        rng = np.random.default_rng(42)
        y_true = np.array([0] * 50 + [1] * 50)
        # Strong model
        p_good = np.concatenate([
            rng.uniform(0.0, 0.3, size=50),
            rng.uniform(0.7, 1.0, size=50),
        ])
        # Poor model
        p_poor = rng.uniform(0.3, 0.7, size=100)

        diff, z, p_val = delong_roc_test(y_true, p_good, p_poor)
        assert diff > 0.3
        assert z > 3.0
        assert p_val < 0.01


class TestWilsonScoreInterval:
    """Test suite for Wilson score confidence intervals for proportions."""

    def test_wilson_exact_known_values(self):
        """Check known Wilson score values (90 successes out of 100)."""
        ci = compute_wilson_score_interval(90, 100, confidence_level=0.95)
        assert np.isclose(ci.estimate, 0.90)
        # Known Wilson 95% CI for 90/100 is [0.8256, 0.9448]
        assert np.isclose(ci.ci_lower, 0.825634, atol=1e-4)
        assert np.isclose(ci.ci_upper, 0.944771, atol=1e-4)

    def test_wilson_zero_and_perfect_successes(self):
        """Check boundary cases: 0/N and N/N."""
        ci_zero = compute_wilson_score_interval(0, 10, confidence_level=0.95)
        assert ci_zero.estimate == 0.0
        assert ci_zero.ci_lower == 0.0
        assert ci_zero.ci_upper > 0.0  # Wilson interval does not collapse to 0
        assert ci_zero.ci_upper < 0.35

        ci_perf = compute_wilson_score_interval(10, 10, confidence_level=0.95)
        assert ci_perf.estimate == 1.0
        assert ci_perf.ci_upper == 1.0
        assert ci_perf.ci_lower > 0.65

    def test_wilson_input_validation(self):
        """Verify proper exceptions on invalid inputs."""
        with pytest.raises(ValueError, match="Total trials must be > 0"):
            compute_wilson_score_interval(0, 0)

        with pytest.raises(ValueError, match="Successes"):
            compute_wilson_score_interval(-1, 10)

        with pytest.raises(ValueError, match="Successes"):
            compute_wilson_score_interval(11, 10)

        with pytest.raises(ValueError, match="confidence_level"):
            compute_wilson_score_interval(5, 10, confidence_level=1.5)

    def test_compute_diagnostic_wilson_intervals(self):
        """Verify diagnostic metric intervals from confusion matrix."""
        # 2x2 confusion matrix: [[TN=80, FP=20], [FN=10, TP=90]]
        cm = [[80, 20], [10, 90]]
        metrics = compute_diagnostic_wilson_intervals(
            cm, confidence_level=0.95
        )

        assert "sensitivity" in metrics
        assert "specificity" in metrics
        assert "accuracy" in metrics
        assert "positive_predictive_value" in metrics
        assert "negative_predictive_value" in metrics

        # Sensitivity = 90 / (90 + 10) = 0.90
        assert np.isclose(metrics["sensitivity"].estimate, 0.90)
        # Specificity = 80 / (80 + 20) = 0.80
        assert np.isclose(metrics["specificity"].estimate, 0.80)
        # Accuracy = (90 + 80) / 200 = 0.85
        assert np.isclose(metrics["accuracy"].estimate, 0.85)


class TestBootstrapCalibration:
    """Test suite for calibration curves, ECE, and Brier score."""

    def test_compute_bootstrap_calibration_structure(self):
        """Verify output properties and CI consistency."""
        rng = np.random.default_rng(123)
        y_prob = rng.uniform(0.05, 0.95, size=100)
        y_true = (rng.uniform(0.0, 1.0, size=100) < y_prob).astype(int)

        cal = compute_bootstrap_calibration(
            y_true, y_prob, n_bins=5, n_bootstrap=100, seed=42
        )
        assert isinstance(cal, CalibrationCurveResult)
        assert len(cal.bins) == 5
        assert cal.brier_score >= 0.0
        assert cal.brier_ci_lower <= cal.brier_score <= cal.brier_ci_upper
        assert cal.expected_calibration_error >= 0.0
        assert cal.ece_ci_lower <= cal.expected_calibration_error
        assert cal.expected_calibration_error <= cal.ece_ci_upper
        assert cal.maximum_calibration_error >= cal.expected_calibration_error

        d = cal.to_dict()
        assert "brier_score" in d
        assert "expected_calibration_error" in d
        assert "bins" in d

    def test_bootstrap_calibration_handles_empty_bins(self):
        """Empty bins must have sample_count=0 without raising exceptions."""
        y_true = np.array([0, 0, 0, 1, 1, 1, 0, 0, 1, 1])
        # Probabilities clustered near 0.1 and 0.9, leaving middle empty
        y_prob = np.array(
            [0.05, 0.06, 0.07, 0.91, 0.92, 0.93, 0.08, 0.09, 0.94, 0.95]
        )

        cal = compute_bootstrap_calibration(
            y_true, y_prob, n_bins=10, n_bootstrap=50, seed=42
        )
        empty_bins = [b for b in cal.bins if b.sample_count == 0]
        assert len(empty_bins) > 0
        for eb in empty_bins:
            assert eb.observed_positive_rate == 0.0
            assert eb.observed_ci_lower == 0.0


class TestStrictTestIsolation:
    """Test suite for test-set quarantine and threshold locking."""

    def test_assert_no_test_leakage_blocks_test_splits(self):
        """Test split names must trigger DataLeakageError immediately."""
        forbidden = [
            "test",
            "test_set",
            "testing",
            "holdout",
            "held_out",
            "external_test",
            "shenzen_test",
            "ood_test",
        ]
        for split in forbidden:
            with pytest.raises(
                DataLeakageError, match="CRITICAL DATA LEAKAGE"
            ):
                assert_no_test_leakage(split, action="threshold tuning")

    def test_assert_no_test_leakage_allows_val_and_train(self):
        """Valid tuning partitions must pass without error."""
        allowed = ["train", "val", "validation", "tuning", "tune_cohort"]
        for split in allowed:
            assert_no_test_leakage(split, action="threshold tuning")

    def test_clinical_threshold_lock_tune_on_val(self):
        """Threshold tuning on validation locks decision threshold."""
        y_val_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        y_val_prob = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])

        lock = ClinicalThresholdLock.tune_on_validation(
            y_val_true, y_val_prob, split_name="val", criterion="youden"
        )
        assert lock.is_locked
        assert lock.criterion == "youden"
        assert lock.tuning_split == "val"
        assert 0.40 <= lock.threshold <= 0.60
        assert lock.val_metrics["sensitivity"] == 1.0
        assert lock.val_metrics["specificity"] == 1.0

    def test_clinical_threshold_lock_rejects_tuning_on_test(self):
        """VETO TEST: Tuning thresholds on test split raises error."""
        y_true = np.array([0, 0, 1, 1])
        y_prob = np.array([0.2, 0.3, 0.7, 0.8])

        with pytest.raises(DataLeakageError, match="CRITICAL DATA LEAKAGE"):
            ClinicalThresholdLock.tune_on_validation(
                y_true, y_prob, split_name="test", criterion="youden"
            )

    def test_clinical_threshold_lock_who_tpp_criterion(self):
        """WHO TPP criterion selects threshold guaranteeing Sens >= 0.90."""
        y_val_true = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
        y_val_prob = np.array(
            [0.1, 0.2, 0.3, 0.4, 0.5, 0.35, 0.6, 0.7, 0.8, 0.9]
        )

        lock = ClinicalThresholdLock.tune_on_validation(
            y_val_true,
            y_val_prob,
            split_name="val",
            criterion="who_tpp",
            target_sensitivity=0.90,
        )
        assert lock.is_locked
        assert lock.val_metrics["sensitivity"] >= 0.90

    def test_evaluation_on_locked_threshold(self):
        """Evaluating on test split applies locked threshold."""
        lock = ClinicalThresholdLock(
            threshold=0.50,
            is_locked=True,
            criterion="fixed_baseline",
            tuning_split="val",
        )

        y_test_true = np.array([0, 0, 1, 1])
        y_test_prob = np.array([0.1, 0.8, 0.2, 0.9])  # 1 FP, 1 FN

        rep = lock.evaluate(y_test_true, y_test_prob, split_name="test")
        assert isinstance(rep, ClinicalEvaluationReport)
        assert rep.split_name == "test"
        assert rep.threshold == 0.50
        assert rep.is_locked_threshold is True
        assert rep.sample_count == 4
        assert rep.confusion_matrix == [[1, 1], [1, 1]]
        assert np.isclose(rep.sensitivity.estimate, 0.50)
        assert np.isclose(rep.specificity.estimate, 0.50)

        # Check dictionary conversion
        d = rep.to_dict()
        assert d["is_locked_threshold"] is True
        assert d["split_name"] == "test"

    def test_unlocked_threshold_evaluation_fails(self):
        """Evaluating with an unlocked threshold raises RuntimeError."""
        lock = ClinicalThresholdLock(threshold=0.50, is_locked=False)
        with pytest.raises(
            RuntimeError, match="must be locked before evaluation"
        ):
            lock.evaluate(np.array([0, 1]), np.array([0.2, 0.8]))

    def test_evaluate_with_clinical_biostatistics_convenience(self):
        """Top-level convenience evaluation function returns audited report."""
        y_true = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1] * 2)
        y_prob = np.array(
            [0.1, 0.2, 0.3, 0.2, 0.1, 0.7, 0.8, 0.9, 0.6, 0.8] * 2
        )

        rep = evaluate_with_clinical_biostatistics(
            y_true=y_true,
            y_prob=y_prob,
            threshold=0.50,
            split_name="test",
            compute_calibration=True,
            n_bootstrap=50,
        )
        assert rep.split_name == "test"
        assert rep.is_locked_threshold is True
        assert rep.calibration is not None
        assert rep.who_tpp_compliant is True
