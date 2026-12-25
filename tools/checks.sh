#!/usr/bin/env bash
# Run one named development target and keep a complete log of it.
#
# Usage: tools/checks.sh setup|lock|ruff|ruff-fix|mypy|test|model|test-gpu
#
# Output goes to the terminal and to a new file in scratch/test-logs/. The exit
# status is that of the first stage that failed, or 0 if every stage passed and
# the log was written. Never use this for private recordings: it logs all output.

set -uo pipefail
umask 077

root=$(dirname "$(dirname "$(realpath "${BASH_SOURCE[0]}")")")
cd "$root" || exit 1
export UV_PROJECT_ENVIRONMENT=$root/.venv

# Run one command, logging it and its exit status, and return that status.
stage() {
  local status
  printf '\n$ %s\n' "$(printf '%q ' "$@")"
  "$@"
  status=$?
  printf 'exit %s\n' "$status"
  return "$status"
}

# Refuse to continue unless the existing environment is Python 3.13, because uv
# might otherwise replace it.
preflight() {
  stage .venv/bin/python -c \
    'import sys; print(sys.version); sys.exit(sys.version_info[:2] != (3, 13))' &&
    return
  echo "error: .venv must already be a working Python 3.13 environment"
  return 1
}

lock() { stage uv lock --python .venv/bin/python --no-python-downloads; }

# Each target_NAME function below is a target that the user can name.

target_lock() { preflight && lock; }

# --inexact keeps packages that this project didn't install.
target_setup() {
  preflight || return
  [[ -f uv.lock ]] || lock || return
  stage uv sync --locked --inexact --no-python-downloads
}

target_ruff() {
  stage .venv/bin/ruff check src tests &&
    stage .venv/bin/ruff format --check src tests
}

target_ruff-fix() {
  stage .venv/bin/ruff check --fix src tests &&
    stage .venv/bin/ruff format src tests
}

target_mypy() { stage .venv/bin/mypy src tests; }

target_test() {
  target_ruff && target_mypy && stage .venv/bin/python -m pytest tests/unit
}

target_model() { stage .venv/bin/python -I -m transcribe_it.download; }

target_test-gpu() { stage .venv/bin/python -m pytest tests/integration; }

target=${1:-}
if ! declare -F "target_$target" > /dev/null; then
  echo "usage: tools/checks.sh setup|lock|ruff|ruff-fix|mypy|test|model|test-gpu" >&2
  exit 2
fi

mkdir -p scratch/test-logs || exit 1
log=$(mktemp "scratch/test-logs/$(date -u +%Y%m%dT%H%M%SZ)-$target-XXXXXX.log") ||
  exit 1
echo "log: $log"

"target_$target" 2>&1 | tee "$log"
statuses=("${PIPESTATUS[@]}")
verdict=${statuses[0]}
if ((verdict == 0 && statuses[1] != 0)); then
  echo "error: could not write $log" >&2
  verdict=1
fi
if ! printf '\nresult: %s exit %s\n' "$target" "$verdict" | tee -a "$log"; then
  ((verdict != 0)) || verdict=1
fi
exit "$verdict"
