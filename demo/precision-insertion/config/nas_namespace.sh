#!/usr/bin/env bash
# ZeroDex project paths may use local storage, but any ParaDex2 NAS path must
# remain in Hyunsu's namespace. Camera-side ParaDex paths are not passed here.

precision_require_allowed_nas_path() {
  local label=$1
  local value=${2:-}
  [[ -z $value ]] && return 0
  [[ -z ${PRECISION_ALLOWED_NAS_ROOT:-} ]] && return 0

  local mount_root=${PRECISION_NAS_MOUNT_ROOT:-/mnt/paradex2}
  local resolved allowed mount=$mount_root
  resolved=$(realpath -m -- "$value")
  # Do not stat the network mount while validating an ordinary local path.
  # These two configured roots are absolute machine-profile constants.
  mount=${mount%/}
  allowed=${PRECISION_ALLOWED_NAS_ROOT%/}
  case "$resolved" in
    "$mount"|"$mount"/*)
      case "$resolved" in
        "$allowed"|"$allowed"/*) ;;
        *)
          echo "$label resolves outside the allowed NAS namespace: $resolved" >&2
          return 2
          ;;
      esac
      ;;
  esac
}

precision_require_independent_runtime_path() {
  local label=$1
  local value=${2:-}
  [[ -z $value ]] && return 0
  [[ -z ${PRECISION_LEGACY_ASSET_ROOTS:-} ]] && return 0

  local resolved legacy raw_roots=$PRECISION_LEGACY_ASSET_ROOTS
  resolved=$(realpath -m -- "$value")
  local IFS=:
  for legacy in $raw_roots; do
    [[ -z $legacy ]] && continue
    # Compare the configured legacy spelling without dereferencing it. A
    # local symlink into NAS is already rejected by the local-runtime check.
    [[ $legacy == /* ]] || legacy=$PWD/$legacy
    legacy=${legacy%/}
    case "$resolved" in
      "$legacy"|"$legacy"/*)
        echo "$label resolves into a legacy AutoDex asset root: $resolved" >&2
        return 2
        ;;
    esac
  done
}

precision_require_local_runtime_path() {
  local label=$1
  local value=${2:-}
  [[ -z $value ]] && return 0

  local mount_root=${PRECISION_NAS_MOUNT_ROOT:-/mnt/paradex2}
  local resolved mount=$mount_root
  resolved=$(realpath -m -- "$value")
  # Avoid resolving/statting the NAS mount for every local runtime input.
  mount=${mount%/}
  case "$resolved" in
    "$mount"|"$mount"/*)
      echo "$label must be local during a live ZeroDex run: $resolved" >&2
      return 2
      ;;
  esac
}
