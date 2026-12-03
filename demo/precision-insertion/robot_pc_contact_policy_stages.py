"""Latest ZeroDex stages with an evidence-bound contact-policy terminal.

Select this module as the FR3 integration ``stages_factory``.  All perception,
planning, pickup, transfer and same-trial correction come from the canonical
``robot_pc_stages`` profile; only the final insertion handler is replaced by
the stop-at-contact policy handoff.
"""

from __future__ import annotations

import os

from precision_insertion.contact_policy_handoff import (
    ContactPolicyHandoff, load_contact_policy_binding,
)
from precision_insertion.end_effector import end_effector_spec
from robot_pc_stages import configure as configure_zerodex


_BINDING_ENV = "PRECISION_CONTACT_POLICY_BINDING"


def configure(core, live, options):
    binding_path = os.environ.get(_BINDING_ENV, "").strip()
    if not binding_path:
        raise ValueError(
            f"{_BINDING_ENV} must name the learned-policy binding JSON")
    binding = load_contact_policy_binding(binding_path)
    active = end_effector_spec().name
    if active != binding.policy_end_effector:
        raise RuntimeError(
            "cannot connect ZeroDex to the learned policy: planner/controller "
            f"use {active!r}, checkpoint binding requires "
            f"{binding.policy_end_effector!r}. Build and commission a matching "
            "FR3+Robotiq planner route or retrain the policy for this tool.")
    result = configure_zerodex(core, live, options)
    stages = {name: dict(values) for name, values in result["stages"].items()}
    stages["task"]["contact_policy_handoff"] = ContactPolicyHandoff(
        binding.source)
    return {**result, "stages": stages}

