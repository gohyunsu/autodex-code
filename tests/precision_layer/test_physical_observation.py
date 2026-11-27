import json
from pathlib import Path

from jsonschema import Draft202012Validator
import numpy as np
import pytest

from precision_layer.generator import GeneratorConfig, generate_cases
from precision_layer.physical_observation import (
    build_physical_observation,
    export_physical_observation,
)
from precision_layer.point_state_baseline import (
    _scene,
    predict_point_state_sequence,
)


REPOSITORY = Path(__file__).resolve().parents[2]
SEQUENCE_SCHEMA = json.loads((
    REPOSITORY
    / "demo/precision-insertion/config/precision_estimator_observation_sequence.schema.json"
).read_text(encoding="utf-8"))
EXPORT_SCHEMA = json.loads((
    REPOSITORY
    / "demo/precision-insertion/config/precision_physical_observation_export.schema.json"
).read_text(encoding="utf-8"))


def _case():
    return generate_cases(GeneratorConfig(
        seed=7, train_count=3, validation_count=1, test_count=1))[0]


def _tracker(path: Path):
    rows = []
    for seq, x in enumerate((0.10, 0.11, 0.12), start=1):
        transform = np.eye(4)
        transform[0, 3] = x
        rows.append({
            "schema": "forgehand.tracked_pose.v1",
            "seq": seq,
            "object": "payload_cad",
            "frame": "world",
            "T": transform.tolist(),
            "valid": seq != 2,
            "status": "tracking" if seq != 2 else "lost",
            "score": None,
            "frame_ids": {"cam_a": seq * 10, "cam_b": seq * 10 + 1},
            "stamp_capture": float(seq),
            "stamp_publish": float(seq) + 0.01,
            "calib_session": "calib:test",
            "received_unix_ns": (100 + seq) * 1_000_000_000,
            "received_monotonic_ns": seq,
        })
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8")


def _controller(path: Path, *, with_action: bool = False):
    value = {
        "schema": "precision_insertion_franka_measured_transfer_trace_v1",
        "samples": [{
            "receipt_time_s": timestamp,
            "arm_q": [offset] * 7,
            "arm_qvel": [offset / 10.0] * 7,
            "wrench": [0.0] * 6,
            **({"base_action": {
                "kind": "cartesian_delta",
                "values": [offset / 100.0, 0.0, 0.0],
            }} if with_action else {}),
        } for timestamp, offset in ((101.1, 0.1), (102.1, 0.2), (103.1, 0.3))],
    }
    path.write_text(json.dumps(value), encoding="utf-8")


def _scene_value(case):
    return {
        "case_id": case["case_id"],
        "partition": case["partition"],
        "geometry_family": case["geometry_family"],
        "layout_family": case["layout_family"],
        "base_policy_class": case["base_policy_class"],
        "primitive": {"kind": "sphere", "size": [0.02]},
        "start_position": [0.1, 0.0, 0.1],
        "goal_position": [0.2, 0.0, 0.1],
        "boundary_boxes": [],
        "movable_neighbour_position": None,
        "trajectory_positions": [[0.1, 0.0, 0.1], [0.12, 0.0, 0.1]],
    }


def test_tracker_and_controller_export_preserves_unknown_measurements(tmp_path):
    tracker = tmp_path / "mvgotrack_pose_stream.jsonl"
    controller = tmp_path / "controller_trace.json"
    _tracker(tracker)
    _controller(controller)
    case = _case()

    result = build_physical_observation(
        tracker_journal=tracker,
        program=case["program"],
        case_id="physical_0001",
        partition="test",
        entity_id="payload",
        object_name="payload_cad",
        controller_traces=[controller],
    )

    Draft202012Validator(SEQUENCE_SCHEMA).validate(result.observation)
    assert len(result.observation["samples"]) == 2
    first, second = result.observation["samples"]
    hypothesis = first["vision"]["entity_hypotheses"][0]["hypotheses"][0]
    assert hypothesis["translation_m"] == [0.1, 0.0, 0.0]
    assert hypothesis["quaternion_wxyz"] == [1.0, 0.0, 0.0, 0.0]
    assert hypothesis["covariance_diagonal"] is None
    assert hypothesis["source_ids"] == ["cam_a:frame:10", "cam_b:frame:11"]
    assert first["base_action"] is None
    assert first["proprioception"]["tracking_error"] is None
    assert first["proprioception"]["wrench"] == [0.0] * 6
    assert second["base_action"] is None
    assert result.manifest["tracker_source"]["counts"] == {
        "total": 3,
        "wrong_schema": 0,
        "wrong_object": 0,
        "invalid_native_pose": 1,
        "accepted_valid_pose": 2,
    }
    assert result.manifest["time_alignment"]["acceptance_threshold_s"] is None
    assert result.manifest["controller_sources"][0]["action_samples"] == 0
    assert result.manifest["missing_modalities"] == [
        "pose_covariance", "base_action"]


def test_explicit_logged_action_is_preserved_without_deriving_from_q(tmp_path):
    tracker = tmp_path / "mvgotrack_pose_stream.jsonl"
    controller = tmp_path / "controller_trace.json"
    _tracker(tracker)
    _controller(controller, with_action=True)
    case = _case()

    result = build_physical_observation(
        tracker_journal=tracker,
        program=case["program"],
        case_id="physical_action",
        partition="test",
        entity_id="payload",
        object_name="payload_cad",
        controller_traces=[controller],
    )

    actions = [sample["base_action"] for sample in result.observation["samples"]]
    assert all(action["kind"] == "cartesian_delta" for action in actions)
    assert actions[0]["values"] == pytest.approx([0.001, 0.0, 0.0])
    assert actions[1]["values"] == pytest.approx([0.003, 0.0, 0.0])
    assert result.manifest["controller_sources"][0]["action_samples"] == 3
    assert result.manifest["missing_modalities"] == ["pose_covariance"]


def test_tracker_only_export_is_truthful_and_schema_valid(tmp_path):
    tracker = tmp_path / "mvgotrack_pose_stream.jsonl"
    _tracker(tracker)
    case = _case()
    program = tmp_path / "program.json"
    program.write_text(json.dumps(case["program"]), encoding="utf-8")

    observation_path, manifest_path = export_physical_observation(
        tracker_journal=tracker,
        program_path=program,
        output_directory=tmp_path / "export",
        case_id="physical_0002",
        partition="validation",
        entity_id="payload",
        object_name="payload_cad",
    )
    observation = json.loads(observation_path.read_text())
    manifest = json.loads(manifest_path.read_text())

    Draft202012Validator(SEQUENCE_SCHEMA).validate(observation)
    Draft202012Validator(EXPORT_SCHEMA).validate(manifest)
    assert all(sample["base_action"] is None for sample in observation["samples"])
    assert all(sample["proprioception"] is None for sample in observation["samples"])
    assert manifest["missing_modalities"] == [
        "pose_covariance", "base_action", "proprioception", "wrench"]
    assert manifest["symmetry_handling"].startswith("preserve_native_CAD_frame_pose")


def test_point_baseline_refuses_to_invent_physical_covariance(tmp_path):
    tracker = tmp_path / "mvgotrack_pose_stream.jsonl"
    _tracker(tracker)
    case = _case()
    result = build_physical_observation(
        tracker_journal=tracker,
        program=case["program"],
        case_id=case["case_id"],
        partition=case["partition"],
        entity_id="payload",
        object_name="payload_cad",
    )

    with pytest.raises(ValueError, match="calibrated numeric pose covariance"):
        predict_point_state_sequence(
            result.observation,
            case["program"],
            _scene(_scene_value(case), case["program"]),
        )


def test_corrupt_tracker_rotation_is_not_silently_normalized(tmp_path):
    tracker = tmp_path / "bad.jsonl"
    transform = np.eye(4)
    transform[0, 0] = 2.0
    tracker.write_text(json.dumps({
        "schema": "forgehand.tracked_pose.v1",
        "object": "payload_cad",
        "valid": True,
        "frame_ids": {"a": 1, "b": 1},
        "T": transform.tolist(),
        "received_unix_ns": 1,
    }) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"SO\(3\)"):
        build_physical_observation(
            tracker_journal=tracker,
            program=_case()["program"],
            case_id="bad",
            partition="test",
            entity_id="payload",
            object_name="payload_cad",
        )
