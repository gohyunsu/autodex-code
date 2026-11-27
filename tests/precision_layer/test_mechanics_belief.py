import copy
import json
from pathlib import Path

from jsonschema import Draft202012Validator
import pytest

from precision_layer.mechanics_belief import validate_mechanics_world_belief


REPOSITORY = Path(__file__).resolve().parents[2]
SCHEMA = json.loads((
    REPOSITORY
    / "demo/precision-insertion/config/precision_mechanics_world_belief.schema.json"
).read_text(encoding="utf-8"))


def _pose(translation):
    return {
        "translation_m": list(translation),
        "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
        "covariance_diagonal": [1e-6] * 6,
        "weight": 1.0,
    }


def _belief():
    return {
        "schema": "precision_mechanics_world_belief_v1",
        "sample_id": "episode_001:00042",
        "timestamp_s": 0.84,
        "provenance": {
            "deployment_visible_inputs_only": True,
            "privileged_fields_used": [],
            "estimator_revision": "mechanics_filter_dev_v1",
        },
        "entity_beliefs": [
            {
                "entity_id": "payload",
                "pose_hypotheses": [_pose((0.1, 0.0, 0.2))],
                "twist": {
                    "mean": [0.0] * 6,
                    "std": [0.01] * 6,
                    "source": "filtered",
                },
            },
            {
                "entity_id": "boundary",
                "pose_hypotheses": [_pose((0.1, 0.03, 0.2))],
                "twist": None,
            },
        ],
        "interaction_hypotheses": [{
            "hypothesis_id": "payload:boundary:000",
            "entity_pair": ["payload", "boundary"],
            "probability": 0.65,
            "evidence_sources": [
                "geometry", "action_history", "wrench_history"],
            "patch_moments": {
                "entity_a_local_centroid_mean_m": [0.0, 0.02, 0.0],
                "entity_a_local_centroid_covariance_diagonal_m2": [
                    1e-6, 1e-6, 1e-6],
                "normal_on_entity_a_world_mean": [0.0, -1.0, 0.0],
                "signed_gap_mean_m": 0.0004,
                "signed_gap_std_m": 0.0008,
            },
            "relative_motion": {
                "normal_velocity_mean_mps": -0.002,
                "normal_velocity_std_mps": 0.001,
                "tangential_velocity_mean_mps": [0.0, 0.0, 0.0],
                "tangential_velocity_std_mps": [0.001, 0.001, 0.001],
            },
            "integrated_wrench": {
                "mean": [0.0, -3.0, 0.0, 0.0, 0.0, 0.0],
                "std": [0.5] * 6,
                "source": "robot_estimated",
            },
        }],
    }


def test_valid_mechanics_belief_passes_schema_and_semantics():
    belief = _belief()
    Draft202012Validator(SCHEMA).validate(belief)
    validate_mechanics_world_belief(
        belief, declared_entity_ids=("payload", "boundary"))


def test_twist_and_reaction_may_be_unobserved_without_inventing_values():
    belief = _belief()
    belief["entity_beliefs"][0]["twist"] = None
    belief["interaction_hypotheses"][0]["relative_motion"] = None
    belief["interaction_hypotheses"][0]["integrated_wrench"] = None
    Draft202012Validator(SCHEMA).validate(belief)
    validate_mechanics_world_belief(belief)


@pytest.mark.parametrize(
    "key",
    ["pointwise_pressure", "exact_contact_force", "simulator_contact"],
)
def test_unobservable_or_privileged_contact_fields_are_rejected(key):
    belief = _belief()
    belief["interaction_hypotheses"][0][key] = [1.0]
    with pytest.raises(ValueError, match="unobservable or privileged"):
        validate_mechanics_world_belief(belief)


def test_privileged_provenance_and_unknown_entities_are_rejected():
    belief = _belief()
    belief["provenance"]["privileged_fields_used"] = ["mujoco.contact"]
    with pytest.raises(ValueError, match="privileged fields"):
        validate_mechanics_world_belief(belief)
    belief = _belief()
    belief["interaction_hypotheses"][0]["entity_pair"][1] = "unknown"
    with pytest.raises(ValueError, match="unknown entity"):
        validate_mechanics_world_belief(belief)


def test_probabilities_normals_and_pose_mixtures_are_validated():
    belief = _belief()
    belief["interaction_hypotheses"][0]["probability"] = 1.2
    with pytest.raises(ValueError, match="probability"):
        validate_mechanics_world_belief(belief)
    belief = _belief()
    belief["interaction_hypotheses"][0]["patch_moments"][
        "normal_on_entity_a_world_mean"] = [0.0, -2.0, 0.0]
    with pytest.raises(ValueError, match="normal must be normalized"):
        validate_mechanics_world_belief(belief)
    belief = _belief()
    duplicate = copy.deepcopy(
        belief["entity_beliefs"][0]["pose_hypotheses"][0])
    duplicate["weight"] = 0.4
    belief["entity_beliefs"][0]["pose_hypotheses"][0]["weight"] = 0.7
    belief["entity_beliefs"][0]["pose_hypotheses"].append(duplicate)
    with pytest.raises(ValueError, match="weights must sum"):
        validate_mechanics_world_belief(belief)
