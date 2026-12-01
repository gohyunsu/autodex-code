#!/usr/bin/env bash
# Manage the ZeroDex Franka daemon as the logged-in user.
#
# The daemon binary keeps the two file capabilities required by libfranka's
# real-time loop. This service therefore must not be launched through sudo:
# doing so leaves a root-owned process that the precision pipeline cannot
# restart. A root-owned legacy daemon has to be stopped once before the first
# user-service start.
set -Eeuo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
UNIT_NAME=precision-zerodex-franka.service
UNIT_SOURCE="$SCRIPT_DIR/systemd/$UNIT_NAME"
UNIT_TARGET="$HOME/.config/systemd/user/$UNIT_NAME"
WATCHDOG_SERVICE=precision-zerodex-franka-watchdog.service
WATCHDOG_TIMER=precision-zerodex-franka-watchdog.timer
DAEMON=/home/hyunsu/vive-teleop/franka_control/franka_daemon/build/franka_daemon
ACTION=${1:-status}

require_capabilities() {
  local capabilities
  capabilities=$(getcap "$DAEMON" 2>/dev/null || true)
  if [[ $capabilities != *cap_ipc_lock* || $capabilities != *cap_sys_nice* ]]; then
    echo "Franka daemon lacks cap_ipc_lock and cap_sys_nice: $DAEMON" >&2
    echo "Set them once with sudo setcap before using the user service." >&2
    exit 2
  fi
}

install_unit() {
  require_capabilities
  install -Dm644 "$UNIT_SOURCE" "$UNIT_TARGET"
  install -Dm644 "$SCRIPT_DIR/systemd/$WATCHDOG_SERVICE" \
    "$HOME/.config/systemd/user/$WATCHDOG_SERVICE"
  install -Dm644 "$SCRIPT_DIR/systemd/$WATCHDOG_TIMER" \
    "$HOME/.config/systemd/user/$WATCHDOG_TIMER"
  chmod +x "$SCRIPT_DIR/ensure_zerodex_franka_live.sh"
  systemctl --user daemon-reload
  systemctl --user enable "$UNIT_NAME"
  systemctl --user enable --now "$WATCHDOG_TIMER"
  echo "Installed $UNIT_TARGET"
  echo "Run '$0 start' after any root-owned daemon on ports 5555/5556 is stopped."
}

case "$ACTION" in
  install)
    install_unit
    ;;
  start|restart)
    require_capabilities
    [[ -f $UNIT_TARGET ]] || install_unit
    systemctl --user "$ACTION" "$UNIT_NAME"
    systemctl --user --no-pager --full status "$UNIT_NAME"
    ;;
  stop)
    systemctl --user stop "$UNIT_NAME"
    ;;
  status)
    systemctl --user --no-pager --full status "$UNIT_NAME"
    ;;
  logs)
    journalctl --user -u "$UNIT_NAME" -n 100 --no-pager
    ;;
  *)
    echo "usage: $0 {install|start|stop|restart|status|logs}" >&2
    exit 2
    ;;
esac
