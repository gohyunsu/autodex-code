"""Explicit task-ID-free active-constraint/contact belief diagnostic.

The estimator keeps two interpretable latent structures rather than hiding
them in an unconstrained recurrent state:

* a categorical contact counterpart filtered through a learned transition
  model and known-geometry emission likelihoods; and
* a probabilistic stage/predicate activation graph driven by calibrated
  Gaussian margin beliefs.

Only training labels fit the contact dynamics and emission temperature.
Held-out predictions are materialized before their privileged labels are
opened.  This is an R2 diagnostic, not yet the final learned RSS model.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from .belief_metrics import score_samples, validate_sample
from .contact_association_baseline import (
    CONTACT_IDENTITIES,
    predict_geometry_contact_sequence,
)
from .estimator_corpus import audit_estimator_corpus
from .point_state_baseline import (
    _json,
    _normal_probability_negative,
    _scene,
    predict_pose_gaussian_sequence,
)
from .program import validate_program


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _normalize(values: np.ndarray, name: str) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 1 or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a finite vector")
    total = float(result.sum())
    if total <= 0:
        raise ValueError(f"{name} must have positive mass")
    return result / total


def _topological_stages(program: Mapping) -> list[Mapping]:
    remaining = {stage["stage_id"]: stage for stage in program["stages"]}
    ordered: list[Mapping] = []
    emitted: set[str] = set()
    while remaining:
        ready = sorted(
            stage_id for stage_id, stage in remaining.items()
            if set(stage.get("predecessors", ())) <= emitted)
        if not ready:
            raise ValueError("stage graph is not a DAG")
        for stage_id in ready:
            ordered.append(remaining.pop(stage_id))
            emitted.add(stage_id)
    return ordered


class ProbabilisticActivationGraph:
    """Forward belief over stage completion and predicate activation."""

    def __init__(self, program: Mapping):
        validate_program(program)
        self.program = program
        self.stages = _topological_stages(program)
        self.stage_completion = {
            stage["stage_id"]: 0.0 for stage in self.stages}
        self.satisfied_once = {
            predicate["predicate_id"]: 0.0
            for stage in self.stages for predicate in stage["predicates"]}

    def step(self, predicate_beliefs: Sequence[Mapping]) -> tuple[dict, dict]:
        beliefs = {
            item["predicate_id"]: item for item in predicate_beliefs}
        if set(beliefs) != set(self.satisfied_once):
            raise ValueError("predicate belief support differs from program")
        satisfied_now = {
            predicate_id: 1.0 - _normal_probability_negative(
                float(item["normalized_margin_mean"]),
                float(item["normalized_margin_std"]))
            for predicate_id, item in beliefs.items()
        }
        active: dict[str, float] = {}
        stage_active: dict[str, float] = {}
        updated_satisfied = dict(self.satisfied_once)

        # The topological pass permits a successor to receive probability mass
        # at the same sample in which its predecessor completes, matching the
        # declarative simulator semantics without a named-task state machine.
        for stage in self.stages:
            stage_id = stage["stage_id"]
            availability = math.prod(
                self.stage_completion[item]
                for item in stage.get("predecessors", ()))
            probability_stage_active = max(
                0.0, min(1.0, availability *
                         (1.0 - self.stage_completion[stage_id])))
            stage_active[stage_id] = probability_stage_active

            for predicate in stage["predicates"]:
                predicate_id = predicate["predicate_id"]
                activation = predicate.get("activation") or {
                    "mode": "stage_active"}
                mode = activation.get("mode", "stage_active")
                if mode == "belief_event":
                    probability_active = 0.0
                elif mode == "after_predicate":
                    probability_active = probability_stage_active * math.prod(
                        updated_satisfied[item]
                        for item in activation.get("depends_on", ()))
                else:
                    probability_active = probability_stage_active
                probability_active = max(0.0, min(1.0, probability_active))
                active[predicate_id] = probability_active
                satisfaction_event = (
                    probability_active * satisfied_now[predicate_id])
                previous = self.satisfied_once[predicate_id]
                updated_satisfied[predicate_id] = (
                    1.0 - (1.0 - previous) *
                    (1.0 - satisfaction_event))

            terminal = stage.get("terminal_success", ())
            if terminal:
                if probability_stage_active > 0:
                    terminal_event = probability_stage_active
                    for predicate_id in terminal:
                        conditional_activation = min(
                            1.0,
                            active[predicate_id] / probability_stage_active)
                        terminal_event *= (
                            conditional_activation *
                            satisfied_now[predicate_id])
                else:
                    terminal_event = 0.0
                previous = self.stage_completion[stage_id]
                self.stage_completion[stage_id] = max(
                    0.0, min(1.0,
                             1.0 - (1.0 - previous) *
                             (1.0 - terminal_event)))

        self.satisfied_once = updated_satisfied
        return active, stage_active


def filter_contact_sequence(
    emissions: Sequence[Mapping[str, float]],
    parameters: Mapping,
) -> list[dict[str, float]]:
    """Run a causal categorical Bayes filter over contact counterparts."""

    identities = tuple(parameters.get("contact_identities", ()))
    if identities != CONTACT_IDENTITIES:
        raise ValueError("contact parameter identity order differs")
    initial = _normalize(
        np.asarray(parameters["initial_probabilities"], dtype=float),
        "initial probabilities")
    transition = np.asarray(parameters["transition_probabilities"], dtype=float)
    if (transition.shape != (len(identities), len(identities)) or
            not np.isfinite(transition).all() or
            np.any(transition < 0) or
            not np.allclose(transition.sum(axis=1), 1.0)):
        raise ValueError("transition probabilities are not row stochastic")
    power = float(parameters["emission_power"])
    if not math.isfinite(power) or power <= 0:
        raise ValueError("emission_power must be finite and positive")

    belief = initial
    filtered = []
    for emission in emissions:
        if set(emission) != set(identities):
            raise ValueError("emission support differs from contact identities")
        predicted = belief @ transition
        likelihood = np.asarray([
            max(float(emission[identity]), 1e-12) ** power
            for identity in identities], dtype=np.float64)
        belief = _normalize(predicted * likelihood, "contact posterior")
        filtered.append({
            identity: float(belief[index])
            for index, identity in enumerate(identities)})
    return filtered


def _balanced_nll(
    probabilities: Sequence[Mapping[str, float]],
    labels: Sequence[str],
) -> float:
    per_class = {identity: [] for identity in CONTACT_IDENTITIES}
    for probability, label in zip(probabilities, labels):
        if label not in per_class:
            raise ValueError(f"unknown contact label: {label}")
        per_class[label].append(
            -math.log(max(float(probability[label]), 1e-12)))
    if any(not values for values in per_class.values()):
        raise ValueError("balanced contact NLL requires every class")
    return sum(
        sum(values) / len(values) for values in per_class.values()
    ) / len(per_class)


def fit_contact_dynamics(
    training_sequences: Sequence[tuple[
        Sequence[Mapping[str, float]], Sequence[str]]],
    *,
    dirichlet_alpha: float = 1.0,
    emission_powers: Sequence[float] = (0.5, 1.0, 2.0, 4.0),
    transition_tying: str = "identity_specific",
) -> tuple[dict, list[dict]]:
    """Fit categorical dynamics and select emission temperature on train."""

    if not training_sequences:
        raise ValueError("training_sequences cannot be empty")
    if not math.isfinite(dirichlet_alpha) or dirichlet_alpha <= 0:
        raise ValueError("dirichlet_alpha must be finite and positive")
    if transition_tying not in {"identity_specific", "shared_contact"}:
        raise ValueError(
            "transition_tying must be identity_specific or shared_contact")
    candidates = [float(value) for value in emission_powers]
    if (not candidates or any(
            not math.isfinite(value) or value <= 0 for value in candidates)):
        raise ValueError("emission powers must be finite and positive")
    identity_index = {
        identity: index for index, identity in enumerate(CONTACT_IDENTITIES)}
    initial_counts = np.full(len(CONTACT_IDENTITIES), dirichlet_alpha)
    transition_counts = np.full(
        (len(CONTACT_IDENTITIES), len(CONTACT_IDENTITIES)),
        dirichlet_alpha)
    label_counts: Counter[str] = Counter()
    for emissions, labels in training_sequences:
        if len(emissions) != len(labels) or not labels:
            raise ValueError("training contact sequence length mismatch")
        indices = []
        for label in labels:
            if label not in identity_index:
                raise ValueError(f"unknown contact label: {label}")
            label_counts[label] += 1
            indices.append(identity_index[label])
        initial_counts[indices[0]] += 1.0
        for left, right in zip(indices, indices[1:]):
            transition_counts[left, right] += 1.0
    if any(label_counts[identity] == 0 for identity in CONTACT_IDENTITIES):
        raise ValueError("training split lacks a contact identity")
    if transition_tying == "identity_specific":
        initial_probabilities = initial_counts / initial_counts.sum()
        transition_probabilities = (
            transition_counts /
            transition_counts.sum(axis=1, keepdims=True))
    else:
        # Preserve only the physical none/contact distinction. All contact
        # rows are tied so role-specific dwell statistics cannot be memorized.
        initial_none = initial_counts[0]
        initial_contact = initial_counts[1:].sum()
        initial_probabilities = np.asarray([
            initial_none,
            *(initial_contact / 3.0 for _ in range(3)),
        ], dtype=np.float64)
        initial_probabilities /= initial_probabilities.sum()

        none_stay = transition_counts[0, 0]
        none_to_contact = transition_counts[0, 1:].sum()
        none_total = none_stay + none_to_contact
        none_row = np.asarray([
            none_stay / none_total,
            *(none_to_contact / none_total / 3.0 for _ in range(3)),
        ], dtype=np.float64)

        contact_stay = sum(
            transition_counts[index, index] for index in range(1, 4))
        contact_to_none = transition_counts[1:, 0].sum()
        contact_to_other = sum(
            transition_counts[source, target]
            for source in range(1, 4) for target in range(1, 4)
            if source != target)
        contact_total = contact_stay + contact_to_none + contact_to_other
        probability_stay = contact_stay / contact_total
        probability_none = contact_to_none / contact_total
        probability_other = contact_to_other / contact_total / 2.0
        transition_probabilities = np.empty((4, 4), dtype=np.float64)
        transition_probabilities[0] = none_row
        for source in range(1, 4):
            transition_probabilities[source] = [
                probability_none,
                *(probability_stay if target == source
                  else probability_other for target in range(1, 4)),
            ]

    parameters = {
        "schema": "precision_structured_contact_filter_v1",
        "contact_identities": list(CONTACT_IDENTITIES),
        "initial_probabilities": initial_probabilities.tolist(),
        "transition_probabilities": transition_probabilities.tolist(),
        "dirichlet_alpha": dirichlet_alpha,
        "transition_tying": transition_tying,
    }
    selection = []
    for power in candidates:
        candidate = dict(parameters, emission_power=power)
        probabilities = []
        labels = []
        for emissions, sequence_labels in training_sequences:
            probabilities.extend(filter_contact_sequence(emissions, candidate))
            labels.extend(sequence_labels)
        score = _balanced_nll(probabilities, labels)
        selection.append({
            "emission_power": power,
            "training_balanced_contact_nll": score,
        })
    selected = min(
        selection,
        key=lambda item: (
            item["training_balanced_contact_nll"],
            item["emission_power"]))
    parameters["emission_power"] = selected["emission_power"]
    parameters["training_contact_counts"] = dict(sorted(label_counts.items()))
    return parameters, selection


def predict_structured_sequence(
    observation: Mapping,
    program: Mapping,
    scene,
    contact_parameters: Mapping,
    *,
    process_noise_std_m: float = 0.0005,
    normalized_std_floor: float = 0.05,
) -> list[dict]:
    """Predict margins, activation and contact as an explicit belief."""

    pose_predictions = predict_pose_gaussian_sequence(
        observation, program, scene,
        process_noise_std_m=process_noise_std_m,
        normalized_std_floor=normalized_std_floor)
    contact_emissions = predict_geometry_contact_sequence(
        observation, program, scene,
        process_noise_std_m=process_noise_std_m)
    contact_beliefs = filter_contact_sequence(
        contact_emissions, contact_parameters)
    if not (len(pose_predictions) == len(contact_beliefs) ==
            len(observation["samples"])):
        raise AssertionError("structured prediction stream length mismatch")
    graph = ProbabilisticActivationGraph(program)
    predictions = []
    for pose, contact in zip(pose_predictions, contact_beliefs):
        active, stage_active = graph.step(pose["predicate_beliefs"])
        predicate_beliefs = []
        for item in pose["predicate_beliefs"]:
            predicate_id = item["predicate_id"]
            probability_active = active[predicate_id]
            probability_negative = _normal_probability_negative(
                float(item["normalized_margin_mean"]),
                float(item["normalized_margin_std"]))
            predicate_beliefs.append({
                "predicate_id": predicate_id,
                "probability_active": probability_active,
                "probability_violation": (
                    probability_active * probability_negative),
                "normalized_margin_mean": float(
                    item["normalized_margin_mean"]),
                "normalized_margin_std": float(
                    item["normalized_margin_std"]),
            })
        predictions.append({
            "sample_index": pose["sample_index"],
            "stage_id": "+".join(sorted(
                stage_id for stage_id, probability in stage_active.items()
                if probability >= 0.5)) or "none_active",
            "stage_active_probabilities": stage_active,
            "predicate_beliefs": predicate_beliefs,
            "contact_identity_probabilities": contact,
        })
    return predictions


def train_and_export_structured_belief(
    corpus_root: Path,
    artifact_path: Path,
    *,
    partitions: Sequence[str] = ("validation", "test"),
    dirichlet_alpha: float = 1.0,
    emission_powers: Sequence[float] = (0.5, 1.0, 2.0, 4.0),
    transition_tying: str = "identity_specific",
    process_noise_std_m: float = 0.0005,
    normalized_std_floor: float = 0.05,
) -> tuple[list[dict], dict]:
    """Fit on train, freeze, then export held-out structured beliefs."""

    root = Path(corpus_root).expanduser().resolve()
    artifact_path = Path(artifact_path).expanduser().resolve()
    if artifact_path.exists():
        raise FileExistsError(f"belief artifact already exists: {artifact_path}")
    errors = audit_estimator_corpus(root)
    if errors:
        raise ValueError("estimator corpus audit failed: " + "; ".join(errors))
    requested = set(partitions)
    if not requested or not requested <= {"validation", "test"}:
        raise ValueError("evaluation partitions must be validation/test")
    manifest = _json(root / "estimator_manifest.json")
    train_items = [
        item for item in manifest["cases"] if item["partition"] == "train"]
    evaluation_items = [
        item for item in manifest["cases"] if item["partition"] in requested]
    if not train_items or not evaluation_items:
        raise ValueError("structured belief needs train and evaluation cases")

    training_sequences = []
    for item in train_items:
        program = _json(root / item["program_path"])
        observation = _json(root / item["observation_path"])
        scene = _scene(_json(root / item["scene_path"]), program)
        emissions = predict_geometry_contact_sequence(
            observation, program, scene,
            process_noise_std_m=process_noise_std_m)
        labels = _json(root / item["privileged_labels_path"])["waypoints"]
        identities = [
            row["native_contact"]["identity"] for row in labels]
        training_sequences.append((emissions, identities))
    contact_parameters, selection = fit_contact_dynamics(
        training_sequences,
        dirichlet_alpha=dirichlet_alpha,
        emission_powers=emission_powers,
        transition_tying=transition_tying)

    artifact = {
        **contact_parameters,
        "process_noise_std_m": process_noise_std_m,
        "normalized_std_floor": normalized_std_floor,
        "task_case_stage_or_predicate_ids_as_features": False,
        "fitted_from_partition": "train",
    }
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    artifact_path.write_text(
        json.dumps(artifact, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")

    # Freeze every held-out prediction before opening any held-out label file.
    predicted = {}
    for item in evaluation_items:
        program = _json(root / item["program_path"])
        observation = _json(root / item["observation_path"])
        scene = _scene(_json(root / item["scene_path"]), program)
        predicted[item["case_id"]] = {
            "program": program,
            "predictions": predict_structured_sequence(
                observation, program, scene, artifact,
                process_noise_std_m=process_noise_std_m,
                normalized_std_floor=normalized_std_floor),
        }

    samples = []
    for item in evaluation_items:
        case = predicted[item["case_id"]]
        labels = _json(root / item["privileged_labels_path"])["waypoints"]
        if len(labels) != len(case["predictions"]):
            raise ValueError(f"case {item['case_id']} label length mismatch")
        for prediction, waypoint in zip(case["predictions"], labels):
            index = int(waypoint["waypoint_index"])
            if prediction["sample_index"] != index:
                raise ValueError(f"case {item['case_id']} index mismatch")
            sample = {
                "schema": "precision_active_constraint_belief_sample_v1",
                "sample_id": f"{item['case_id']}:waypoint_{index:04d}",
                "program_id": case["program"]["program_id"],
                "stage_id": prediction["stage_id"],
                "prediction": {
                    "predicate_beliefs": prediction["predicate_beliefs"],
                    "contact_identity_probabilities": prediction[
                        "contact_identity_probabilities"],
                },
                "truth": {
                    "predicates": [{
                        "predicate_id": predicate_id,
                        "active": bool(value["active"]),
                        "violated": bool(
                            value["active"] and
                            value["normalized_margin"] < 0),
                        "normalized_margin": float(
                            value["normalized_margin"]),
                    } for predicate_id, value in waypoint["margins"].items()],
                    "contact_identity": waypoint["native_contact"]["identity"],
                },
            }
            validate_sample(sample)
            samples.append(sample)

    report = {
        "schema": "precision_structured_graph_belief_report_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "artifact_path": str(artifact_path),
        "artifact_sha256": _sha256(artifact_path),
        "corpus_manifest": str(root / "estimator_manifest.json"),
        "corpus_manifest_sha256": _sha256(root / "estimator_manifest.json"),
        "model": "explicit_contact_hmm_and_probabilistic_activation_graph",
        "task_case_stage_or_predicate_ids_as_features": False,
        "prediction_before_evaluation_label_read": True,
        "emission_power_selection": selection,
        "selected_emission_power": contact_parameters["emission_power"],
        "transition_tying": transition_tying,
        "training_contact_counts": contact_parameters[
            "training_contact_counts"],
        "training_cases": [item["case_id"] for item in train_items],
        "evaluation_cases": [item["case_id"] for item in evaluation_items],
        "metrics": score_samples(samples),
        "claim_scope": (
            "synthetic_structured_belief_diagnostic_only_not_R2_or_"
            "real_generalization_evidence"),
    }
    return samples, report
