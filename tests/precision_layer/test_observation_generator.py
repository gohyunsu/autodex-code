import json
from pathlib import Path

from precision_layer.estimator_corpus import audit_estimator_corpus
from precision_layer.compositional_mujoco import (
    write_compositional_physics_corpus,
)
from precision_layer.compositional_program_generator import (
    CompositionalGeneratorConfig,
)
from precision_layer.generator import GeneratorConfig, generate_cases
from precision_layer.observation_generator import (
    ObservationGeneratorConfig,
    build_observation_sequence,
    generate_observation_corpus,
)


def _inputs():
    case = generate_cases(GeneratorConfig(
        seed=7, train_count=3, validation_count=1, test_count=1))[0]
    scene = {
        "case_id": case["case_id"],
        "goal_position": [0.2, 0.0, 0.1],
    }
    trajectory = {
        "case_id": case["case_id"],
        "positions_m": [[0.0, 0.0, 0.1], [0.01, 0.0, 0.1]],
    }
    return case, scene, trajectory


def test_sequence_is_deterministic_and_contains_no_privileged_labels():
    case, scene, trajectory = _inputs()
    config = ObservationGeneratorConfig(seed=4, view_count=3)
    first = build_observation_sequence(
        case=case, scene=scene, trajectory=trajectory,
        program=case["program"], config=config)
    second = build_observation_sequence(
        case=case, scene=scene, trajectory=trajectory,
        program=case["program"], config=config)

    assert first == second
    rendered = json.dumps(first)
    assert "normalized_margin" not in rendered
    assert "privileged" not in rendered
    assert first["samples"][1]["base_action"]["values"] == [0.01, 0.0, 0.0]


def test_sequence_can_render_noisy_environment_entity_hypotheses():
    case, scene, trajectory = _inputs()
    case["program"]["entities"].append({
        "entity_id": "movable_neighbour",
        "role": "environment",
        "geometry": None,
        "state_source": "online_estimate",
    })
    config = ObservationGeneratorConfig(
        seed=4, view_count=3, include_environment_entities=True,
        environment_entity_dropout_probability=0.0)
    environment = [
        {"entity_positions_m": {"movable_neighbour": [0.1, 0.0, 0.1]}},
        {"entity_positions_m": {"movable_neighbour": [0.11, 0.0, 0.1]}},
    ]

    sequence = build_observation_sequence(
        case=case, scene=scene, trajectory=trajectory,
        program=case["program"], config=config,
        environment_trace=environment)

    for sample in sequence["samples"]:
        identities = {
            item["entity_id"]
            for item in sample["vision"]["entity_hypotheses"]}
        assert "movable_neighbour" in identities


def test_environment_blackout_is_contiguous_deterministic_and_label_free():
    case, scene, trajectory = _inputs()
    case["program"]["entities"].append({
        "entity_id": "movable_neighbour",
        "role": "environment",
        "geometry": None,
        "state_source": "online_estimate",
    })
    trajectory["positions_m"] = [
        [0.01 * index, 0.0, 0.1] for index in range(8)]
    environment = [{
        "entity_positions_m": {
            "movable_neighbour": [0.1 + 0.001 * index, 0.0, 0.1],
        },
    } for index in range(8)]
    config = ObservationGeneratorConfig(
        seed=19,
        view_count=2,
        include_environment_entities=True,
        environment_entity_blackout_count=1,
        environment_entity_blackout_length_samples=3,
    )

    first = build_observation_sequence(
        case=case, scene=scene, trajectory=trajectory,
        program=case["program"], config=config,
        environment_trace=environment)
    second = build_observation_sequence(
        case=case, scene=scene, trajectory=trajectory,
        program=case["program"], config=config,
        environment_trace=environment)

    assert first == second
    missing = [
        sample["sample_index"] for sample in first["samples"]
        if "movable_neighbour" not in {
            item["entity_id"]
            for item in sample["vision"]["entity_hypotheses"]}]
    assert len(missing) == 3
    assert missing == list(range(missing[0], missing[0] + 3))


def test_environment_blackout_configuration_must_leave_visible_support():
    config = ObservationGeneratorConfig(
        include_environment_entities=True,
        environment_entity_blackout_count=2,
        environment_entity_blackout_length_samples=3,
    )
    case, scene, trajectory = _inputs()
    case["program"]["entities"].append({
        "entity_id": "movable_neighbour",
        "role": "environment",
        "geometry": None,
        "state_source": "online_estimate",
    })
    environment = [
        {"entity_positions_m": {"movable_neighbour": [0.1, 0.0, 0.1]}},
        {"entity_positions_m": {"movable_neighbour": [0.1, 0.0, 0.1]}},
    ]

    try:
        build_observation_sequence(
            case=case, scene=scene, trajectory=trajectory,
            program=case["program"], config=config,
            environment_trace=environment)
    except ValueError as error:
        assert "leave at least one visible sample" in str(error)
    else:
        raise AssertionError("invalid blackout support was accepted")


def test_generator_writes_auditable_corpus_without_reading_label_contents(
        tmp_path, monkeypatch):
    case, scene, trajectory = _inputs()
    physics = tmp_path / "physics"
    output = tmp_path / "observations"
    for directory in ("programs", "scenes", "trajectories", "labels"):
        (physics / directory).mkdir(parents=True, exist_ok=True)
    case_id = case["case_id"]
    (physics / "programs" / f"{case_id}.json").write_text(
        json.dumps(case["program"]), encoding="utf-8")
    (physics / "scenes" / f"{case_id}.json").write_text(
        json.dumps(scene), encoding="utf-8")
    (physics / "trajectories" / f"{case_id}.json").write_text(
        json.dumps(trajectory), encoding="utf-8")
    label_path = physics / "labels" / f"{case_id}.json"
    label_path.write_text("this is intentionally not JSON", encoding="utf-8")
    (physics / "index.json").write_text(json.dumps({
        "schema": "precision_benchmark_index_v1",
        "cases": [{
            "case_id": case_id,
            "partition": case["partition"],
            "program_path": f"programs/{case_id}.json",
        }],
    }), encoding="utf-8")
    (physics / "physics_manifest.json").write_text(json.dumps({
        "schema": "precision_physics_corpus_alpha_v1",
        "cases": [{
            "case_id": case_id,
            "scene_path": f"scenes/{case_id}.json",
            "trajectory_path": f"trajectories/{case_id}.json",
            "privileged_labels_path": f"labels/{case_id}.json",
        }],
    }), encoding="utf-8")

    manifest_path = generate_observation_corpus(
        physics, output,
        config=ObservationGeneratorConfig(seed=8, view_count=2))

    assert manifest_path.is_file()
    assert audit_estimator_corpus(output) == []
    linked_label = output / "labels" / f"{case_id}.json"
    assert linked_label.is_symlink()
    assert linked_label.read_text(encoding="utf-8") == "this is intentionally not JSON"


def test_compositional_observations_preserve_se3_and_variable_entities(
        tmp_path):
    physics = tmp_path / "compositional_physics"
    observations = tmp_path / "compositional_observations"
    write_compositional_physics_corpus(
        physics,
        CompositionalGeneratorConfig(
            seed=12, train_count=6, validation_count=2, test_count=3),
        physics_steps_per_waypoint=1)
    # Observation generation must not open privileged label contents.
    for label_path in (physics / "labels").glob("*.json"):
        label_path.write_text("not observation input", encoding="utf-8")

    manifest_path = generate_observation_corpus(
        physics, observations,
        config=ObservationGeneratorConfig(
            seed=21, view_count=3,
            translation_noise_std_m=1e-9,
            rotation_noise_std_rad=0.0,
            view_dropout_probability=0.0,
            include_environment_entities=True,
            environment_entity_dropout_probability=0.0))
    manifest = json.loads(manifest_path.read_text())
    first_case = manifest["cases"][0]
    program = json.loads(
        (observations / first_case["program_path"]).read_text())
    sequence = json.loads(
        (observations / first_case["observation_path"]).read_text())

    assert audit_estimator_corpus(observations) == []
    assert manifest["observation_model"]["full_se3_pose_hypotheses"] is True
    assert manifest["observation_model"]["variable_entity_graph"] is True
    assert manifest["observation_model"]["sample_period_s"] == 0.002
    assert manifest["passes_R2"] is False
    expected_entities = {
        entity["entity_id"] for entity in program["entities"]}
    for sample in sequence["samples"]:
        observed_entities = {
            item["entity_id"]
            for item in sample["vision"]["entity_hypotheses"]}
        assert observed_entities == expected_entities
        assert len(sample["base_action"]["values"]) == 6
        assert sample["base_action"]["representation"] == (
            "translation_m_rotation_vector_rad")
        assert len(sample["proprioception"]["q"]) == 6
        assert len(sample["proprioception"]["wrench"]) == 6
        assert sample["proprioception"]["q_representation"] == (
            "payload_position_m_rotation_vector_rad")
    assert sequence["samples"][1]["timestamp_s"] == 0.002
    midpoint = sequence["samples"][len(sequence["samples"]) // 2]
    payload = next(
        item for item in midpoint["vision"]["entity_hypotheses"]
        if item["entity_id"] == "payload")
    assert payload["hypotheses"][0]["quaternion_wxyz"] != [1.0, 0.0, 0.0, 0.0]
    rendered = json.dumps(sequence)
    assert "normalized_margin" not in rendered
    assert "contact_identity" not in rendered
