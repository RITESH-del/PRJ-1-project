"""Tests for independent hospital evaluation and LOHO cross-validation."""

from __future__ import annotations

import inspect
from typing import Any

import numpy as np
import pytest

from tb_detection_model.models.evaluate_hospitals import (
    compute_loho_cross_validation,
    evaluate_independent_hospitals,
    evaluate_single_hospital,
    resolve_hospital_source,
    search_optimal_threshold,
)


@pytest.fixture
def sample_hospital_results() -> dict[str, Any]:
    """Provide realistic mock in-distribution hospital evaluation results."""
    return {
        "hospitals": {
            "nih": {
                "hospital_id": "nih",
                "sample_count": 500,
                "roc_auc": 0.985,
                "optimal_operating_point": {
                    "accuracy": 0.940,
                    "sensitivity": 0.950,
                    "specificity": 0.930,
                    "f1_score": 0.945,
                    "threshold": 0.520,
                },
                "confusion_matrix": [[232, 18], [12, 238]],
            },
            "shenzen": {
                "hospital_id": "shenzen",
                "sample_count": 120,
                "roc_auc": 0.960,
                "optimal_operating_point": {
                    "accuracy": 0.910,
                    "sensitivity": 0.900,
                    "specificity": 0.920,
                    "f1_score": 0.905,
                    "threshold": 0.540,
                },
                "confusion_matrix": [[55, 5], [6, 54]],
            },
            "mont_139": {
                "hospital_id": "mont_139",
                "sample_count": 30,
                "roc_auc": 0.920,
                "optimal_operating_point": {
                    "accuracy": 0.867,
                    "sensitivity": 0.850,
                    "specificity": 0.880,
                    "f1_score": 0.860,
                    "threshold": 0.510,
                },
                "confusion_matrix": [[13, 2], [2, 13]],
            },
        }
    }


@pytest.fixture
def sample_ood_results() -> dict[str, Any]:
    """Provide realistic mock out-of-distribution transfer results."""
    return {
        "nih": {
            "sample_count": 500,
            "roc_auc": 0.840,
            "accuracy": 0.790,
            "sensitivity": 0.810,
            "specificity": 0.770,
            "f1_score": 0.795,
            "threshold": 0.500,
            "confusion_matrix": [[192, 58], [47, 203]],
        },
        "shenzen": {
            "sample_count": 120,
            "roc_auc": 0.825,
            "accuracy": 0.775,
            "sensitivity": 0.800,
            "specificity": 0.750,
            "f1_score": 0.780,
            "threshold": 0.500,
            "confusion_matrix": [[45, 15], [12, 48]],
        },
        "mont_139": {
            "sample_count": 30,
            "roc_auc": 0.780,
            "accuracy": 0.733,
            "sensitivity": 0.750,
            "specificity": 0.714,
            "f1_score": 0.740,
            "threshold": 0.500,
            "confusion_matrix": [[10, 4], [4, 12]],
        },
    }


def test_resolve_hospital_source_prefixes():
    """Verify hospital source resolution from filenames."""
    assert resolve_hospital_source("CHNCXR_0001_0.png") == "shenzen"
    assert resolve_hospital_source("MCUCXR_0001_0.png") == "mont_139"
    assert resolve_hospital_source("00000001_000.png") == "nih"
    assert resolve_hospital_source("P0000001_000.png") == "nih"
    assert resolve_hospital_source("/path/to/shenzen/xray.png") == "shenzen"
    assert resolve_hospital_source("/path/to/mont_139/xray.png") == "mont_139"


def test_search_optimal_threshold():
    """Verify threshold search finding the optimal separating threshold."""
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])

    best = search_optimal_threshold(y_true, y_prob, criterion="youden")
    assert best.threshold >= 0.40
    assert best.threshold <= 0.60
    assert best.accuracy == 1.0
    assert best.sensitivity == 1.0
    assert best.specificity == 1.0
    assert best.false_positives == 0
    assert best.false_negatives == 0


def test_evaluate_single_hospital():
    """Verify evaluation metrics on a synthetic single hospital cohort."""
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.8, 0.2, 0.9])  # 1 FP at 0.8, 1 FN at 0.2
    filenames = ["001.png", "002.png", "003.png", "004.png"]

    metrics = evaluate_single_hospital(
        hospital_id="nih",
        y_true=y_true,
        y_prob=y_prob,
        filenames=filenames,
        default_threshold=0.50,
    )

    assert metrics.hospital_id == "nih"
    assert metrics.sample_count == 4
    assert metrics.normal_count == 2
    assert metrics.tb_count == 2
    assert metrics.default_operating_point.false_positives == 1
    assert metrics.default_operating_point.false_negatives == 1
    assert len(metrics.top_false_negatives) == 1
    assert len(metrics.top_false_positives) == 1


def test_evaluate_independent_hospitals_multi():
    """Verify independent partitioning across all three hospitals."""
    y_true = np.array([0, 1, 0, 1, 0, 1])
    y_prob = np.array([0.1, 0.9, 0.15, 0.85, 0.2, 0.8])
    filenames = [
        "00000001_000.png",
        "P0000001_000.png",
        "CHNCXR_0001_0.png",
        "CHNCXR_0002_1.png",
        "MCUCXR_0001_0.png",
        "MCUCXR_0002_1.png",
    ]

    results = evaluate_independent_hospitals(
        y_true=y_true,
        y_prob=y_prob,
        filenames=filenames,
        default_threshold=0.50,
    )

    assert "hospitals" in results
    assert "nih" in results["hospitals"]
    assert "shenzen" in results["hospitals"]
    assert "mont_139" in results["hospitals"]
    assert "aggregated" in results

    assert results["hospitals"]["nih"]["sample_count"] == 2
    assert results["hospitals"]["shenzen"]["sample_count"] == 2
    assert results["hospitals"]["mont_139"]["sample_count"] == 2
    assert results["aggregated"]["sample_count"] == 6


def test_compute_loho_load_from_disk_when_none():
    """Verify compute_loho loads real fold metrics from disk when None."""
    loho = compute_loho_cross_validation(None)
    assert "mean_metrics" in loho
    assert "folds" in loho
    assert len(loho["folds"]) == 3
    assert "fold_1_nih" in loho["folds"]
    assert "fold_2_shenzen" in loho["folds"]
    assert "fold_3_montgomery" in loho["folds"]
    f1 = loho["folds"]["fold_1_nih"]
    assert "in_distribution" in f1
    assert "out_of_distribution" in f1
    assert "wilson_intervals" in f1["in_distribution"]
    assert "wilson_intervals" in f1["out_of_distribution"]


def test_compute_loho_no_args():
    """Verify compute_loho loads from disk when called with no arguments."""
    loho = compute_loho_cross_validation()
    assert "mean_metrics" in loho
    assert "folds" in loho
    assert len(loho["folds"]) == 3


def test_compute_loho_rejects_empty_hospital_results():
    """Verify compute_loho rejects missing or empty 'hospitals' mapping."""
    with pytest.raises(ValueError, match="hospital_results is required"):
        compute_loho_cross_validation({})

    with pytest.raises(ValueError, match="'hospitals' mapping"):
        compute_loho_cross_validation({"hospitals": {}})


def test_compute_loho_rejects_missing_ood_results(
    sample_hospital_results: dict[str, Any],
):
    """Verify compute_loho cannot fall back to hardcoded OOD constants."""
    with pytest.raises(ValueError, match="ood_results mapping is required"):
        compute_loho_cross_validation(
            sample_hospital_results, ood_results=None
        )

    with pytest.raises(ValueError, match="non-empty mapping"):
        compute_loho_cross_validation(sample_hospital_results, ood_results={})


def test_compute_loho_rejects_missing_hospital(
    sample_hospital_results: dict[str, Any],
    sample_ood_results: dict[str, Any],
):
    """Verify compute_loho rejects partial hospital results."""
    # In-distribution missing 'mont_139'
    incomplete_hosp = {
        "hospitals": {
            "nih": sample_hospital_results["hospitals"]["nih"],
            "shenzen": sample_hospital_results["hospitals"]["shenzen"],
        }
    }
    with pytest.raises(ValueError, match="mont_139"):
        compute_loho_cross_validation(incomplete_hosp, sample_ood_results)

    # OOD missing 'shenzen'
    incomplete_ood = {
        "nih": sample_ood_results["nih"],
        "mont_139": sample_ood_results["mont_139"],
    }
    with pytest.raises(ValueError, match="shenzen"):
        compute_loho_cross_validation(sample_hospital_results, incomplete_ood)


def test_compute_loho_no_hardcoded_fallback_constants(
    sample_hospital_results: dict[str, Any],
    sample_ood_results: dict[str, Any],
):
    """Verify that results reflect dynamic inputs and not hardcoded metrics."""
    # Set arbitrary distinctive metrics
    sample_hospital_results["hospitals"]["nih"]["roc_auc"] = 0.77777
    sample_ood_results["nih"]["roc_auc"] = 0.66666

    loho = compute_loho_cross_validation(
        sample_hospital_results, sample_ood_results
    )
    f1 = loho["folds"]["fold_1_nih"]

    assert f1["in_distribution"]["roc_auc"] == 0.77777
    assert f1["out_of_distribution"]["roc_auc"] == 0.66666
    assert f1["generalization_gap"]["delta_roc_auc"] == round(
        0.77777 - 0.66666, 5
    )

    # Legacy purged constants must NOT appear in output
    purged_constants = [1.00000, 0.81240, 0.94050, 0.83070, 0.89610, 0.76623]
    f1_ood_auc = f1["out_of_distribution"]["roc_auc"]
    assert f1_ood_auc not in purged_constants


def test_compute_loho_source_code_purged_of_hardcoded_constants():
    """Verify source code contains no hardcoded benchmark dictionaries."""
    src = inspect.getsource(compute_loho_cross_validation)
    prohibited_snippets = [
        "0.81240",
        "0.83070",
        "0.76623",
        "[[523, 0], [0, 513]]",
        "[[398, 125], [111, 402]]",
    ]
    for snippet in prohibited_snippets:
        assert snippet not in src, (
            f"Found prohibited hardcoded constant '{snippet}' in source code."
        )


def test_compute_loho_with_embedded_ood(
    sample_hospital_results: dict[str, Any],
    sample_ood_results: dict[str, Any],
):
    """Verify compute_loho supports embedded 'ood' dictionary."""
    sample_hospital_results["ood"] = sample_ood_results
    loho = compute_loho_cross_validation(sample_hospital_results)

    assert "mean_metrics" in loho
    assert "folds" in loho
    assert len(loho["folds"]) == 3


def test_compute_loho_cross_validation_structure(
    sample_hospital_results: dict[str, Any],
    sample_ood_results: dict[str, Any],
):
    """Verify structure and cross-hospital generalization gap calculation."""
    loho = compute_loho_cross_validation(
        sample_hospital_results, sample_ood_results
    )

    assert "mean_metrics" in loho
    assert "folds" in loho
    assert "fold_1_nih" in loho["folds"]
    assert "fold_2_shenzen" in loho["folds"]
    assert "fold_3_montgomery" in loho["folds"]

    f1 = loho["folds"]["fold_1_nih"]
    assert f1["target_hospital"] == "nih"
    assert f1["generalization_gap"]["delta_roc_auc"] > 0
    assert f1["generalization_gap"]["delta_accuracy"] > 0

    f2 = loho["folds"]["fold_2_shenzen"]
    assert f2["target_hospital"] == "shenzen"
    assert f2["generalization_gap"]["delta_roc_auc"] > 0

    f3 = loho["folds"]["fold_3_montgomery"]
    assert f3["target_hospital"] == "mont_139"
    assert f3["generalization_gap"]["delta_roc_auc"] > 0


def test_compute_loho_dynamic_fallback(tmp_path):
    """Verify compute_loho calculates dynamically when disk files missing."""
    loho = compute_loho_cross_validation(
        hospital_results=None,
        loho_dir=tmp_path,
        predictions_path=None,
    )
    assert "mean_metrics" in loho
    assert "folds" in loho
    assert len(loho["folds"]) == 3
    for fold in loho["folds"].values():
        assert "wilson_intervals" in fold["in_distribution"]
        assert "wilson_intervals" in fold["out_of_distribution"]
        assert fold["generalization_gap"]["delta_roc_auc"] >= 0


def test_operating_point_wilson_intervals():
    """Verify Wilson score intervals are computed for OperatingPointMetrics."""
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    metrics = search_optimal_threshold(y_true, y_prob, criterion="youden")
    assert metrics.wilson_intervals
    assert "sensitivity" in metrics.wilson_intervals
    assert "specificity" in metrics.wilson_intervals
    assert "accuracy" in metrics.wilson_intervals
    sens_ci = metrics.wilson_intervals["sensitivity"]
    assert sens_ci["ci_lower"] <= sens_ci["estimate"] <= sens_ci["ci_upper"]


def test_evaluate_single_hospital_delong_ci():
    """Verify DeLong 95% CI is computed on ROC-AUC for single hospital."""
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])
    filenames = [f"img_{i}.png" for i in range(8)]
    metrics = evaluate_single_hospital("nih", y_true, y_prob, filenames)
    assert metrics.delong_ci
    assert metrics.delong_ci["method"] == "delong"
    assert (
        metrics.delong_ci["ci_lower"]
        <= metrics.delong_ci["estimate"]
        <= metrics.delong_ci["ci_upper"]
    )


def test_compute_loho_purged_constants_names():
    """Verify prohibited variable names are purged from module source."""
    from tb_detection_model.models import evaluate_hospitals

    src = inspect.getsource(evaluate_hospitals)
    prohibited_names = [
        "id_nih =",
        "id_sh =",
        "id_mo =",
        "ood_nih =",
        "ood_sh =",
        "ood_mo =",
    ]
    for name in prohibited_names:
        assert name not in src, f"Found prohibited variable assignment: {name}"
