import json
import math
from pathlib import Path

from jsonschema import Draft202012Validator
import pytest

from precision_layer.belief_metrics import load_jsonl, score_samples, validate_sample


SCHEMA = json.loads((Path(__file__).resolve().parents[2] /
                     "demo/precision-insertion/config/active_constraint_belief_sample.schema.json").read_text())


def _sample(*, predicted_active=(0.9, 0.1), true_active=(True, False)):
    return {
        "schema": "precision_active_constraint_belief_sample_v1",
        "sample_id": "s0", "program_id": "p0", "stage_id": "stage0",
        "prediction": {
            "predicate_beliefs": [
                {"predicate_id": "clearance", "probability_active": predicted_active[0],
                 "probability_violation": 0.8, "normalized_margin_mean": -1.0,
                 "normalized_margin_std": 0.5},
                {"predicate_id": "goal", "probability_active": predicted_active[1],
                 "probability_violation": 0.1, "normalized_margin_mean": 2.0,
                 "normalized_margin_std": 0.5},
            ],
            "contact_identity_probabilities": {"wall_a": 0.8, "wall_b": 0.2},
        },
        "truth": {
            "predicates": [
                {"predicate_id": "clearance", "active": true_active[0],
                 "violated": True, "normalized_margin": -1.0},
                {"predicate_id": "goal", "active": true_active[1],
                 "violated": False, "normalized_margin": 2.0},
            ],
            "contact_identity": "wall_a",
        },
    }


def test_scores_explicit_belief_calibration_and_identity():
    sample = _sample()
    Draft202012Validator(SCHEMA).validate(sample)
    metrics = score_samples([sample], ece_bins=5)

    assert metrics["predicate_predictions"] == 2
    assert metrics["active_constraint_brier"] == pytest.approx(0.01)
    assert metrics["violation_probability_brier"] == pytest.approx(0.025)
    assert metrics["false_safe_rate"] == 0.0
    assert metrics["false_alarm_rate"] == 0.0
    assert metrics["normalized_margin_mae"] == 0.0
    assert metrics["credible_interval_coverage"] == {
        "50pct": 1.0, "90pct": 1.0, "95pct": 1.0}
    assert metrics["active_set_recall_at_true_count"] == 1.0
    assert metrics["contact_identity_top1_accuracy"] == 1.0
    assert metrics["contact_identity_nll"] == pytest.approx(-math.log(0.8))
    assert metrics["contact_identity_macro_recall"] == 1.0
    assert metrics["contact_only_top1_accuracy"] == 1.0
    assert metrics["contact_identity_confusion"] == {
        "wall_a": {"wall_a": 1}}


def test_rejects_missing_predicate_and_degenerate_uncertainty():
    sample = _sample()
    sample["truth"]["predicates"].pop()
    with pytest.raises(ValueError, match="predicate IDs differ"):
        validate_sample(sample)

    sample = _sample()
    sample["prediction"]["predicate_beliefs"][0]["normalized_margin_std"] = 0.0
    with pytest.raises(ValueError, match="must be positive"):
        validate_sample(sample)

    sample = _sample()
    sample["truth"]["predicates"][0]["active"] = False
    with pytest.raises(ValueError, match="cannot be true while inactive"):
        validate_sample(sample)


def test_active_set_metric_handles_multiple_active_constraints():
    metrics = score_samples([
        _sample(predicted_active=(0.6, 0.7), true_active=(True, True))])
    assert metrics["active_set_recall_at_true_count"] == 1.0


def test_violation_alert_threshold_is_explicit_analysis_parameter():
    metrics = score_samples([_sample()], violation_alert_threshold=0.9)
    assert metrics["violation_alert_threshold"] == 0.9
    assert metrics["false_safe_rate"] == 1.0


def test_jsonl_loader_preserves_samples(tmp_path):
    path = tmp_path / "belief.jsonl"
    values = [_sample(), _sample(predicted_active=(0.8, 0.2))]
    path.write_text("\n".join(json.dumps(value) for value in values) + "\n")
    assert load_jsonl(path) == values
