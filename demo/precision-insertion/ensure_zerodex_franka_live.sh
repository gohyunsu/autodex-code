#!/usr/bin/env bash
set -Eeuo pipefail

PY=/home/hyunsu/.venvs/precision-vlm/bin/python
UNIT=precision-zerodex-franka.service
PROBE=/home/hyunsu/precision-integrate-upright/demo/precision-insertion/probe_robot_feedback_only.py

state_live() {
  "$PY" - "$PROBE" <<'PY'
import importlib.util
import sys

probe = sys.argv[1]
spec = importlib.util.spec_from_file_location("feedback_probe", probe)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module.read_arm_feedback(host="127.0.0.1", timeout_s=2.0)
PY
}

if state_live; then
  exit 0
fi

systemctl --user restart "$UNIT"
for _ in {1..10}; do
  sleep 2
  if state_live; then
    exit 0
  fi
done

echo "FR3 state stream did not recover after restarting $UNIT" >&2
exit 1
