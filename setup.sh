#!/usr/bin/env bash
# =============================================================================
# setup.sh
#
# PURPOSE
#   Build the two virtual environments the pipeline runs in. run_all.sh calls
#   this script when an environment is absent, so the user never runs it.
#
# USAGE
#   ./setup.sh              Build both environments.
#   ./setup.sh extraction   Build one of them.
#   ./setup.sh analysis
#
# INPUT
#   requirements-extraction.txt
#   requirements-analysis.txt
#
# OUTPUT
#   .venv-extraction/       The environment stage 1 runs in.
#   .venv-analysis/         The environment stages 0 and 2 to 6 run in.
#   .venv-<profile>/.requirements.md5
#                           The md5 of the file the environment was built from.
#                           If it is unchanged, the profile is skipped.
#
#   pip needs the network. Once the environments exist, no stage needs it.
#
# EXIT CODES
#   0   Every requested profile is ready.
#   1   An interpreter is too old, or pip failed.
# =============================================================================
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

die() { printf '\nERROR: %s\n' "$*" >&2; exit 1; }

# Return the path of a Python 3.11 or newer interpreter. PYTHON chooses one.
find_python() {
  local candidate
  for candidate in "${PYTHON:-}" python3.13 python3.12 python3.11 python3 python; do
    [[ -n "$candidate" ]] || continue
    command -v "$candidate" >/dev/null 2>&1 || continue
    if "$candidate" -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" 2>/dev/null; then
      command -v "$candidate"
      return 0
    fi
  done
  return 1
}

# Return the md5 of one file. Python gives the same result on Linux and macOS.
md5_of() {
  "$PY_BIN" -c "import hashlib,sys;print(hashlib.md5(open(sys.argv[1],'rb').read()).hexdigest())" "$1"
}

# Build one environment. It installs environment.lock/<profile>/packages.txt,
# which pins every version of the published run, or requirements-<profile>.txt
# when there is no record.
build_profile() {
  local profile="$1"
  local venv=".venv-${profile}"
  local requirements="requirements-${profile}.txt"
  local lock="environment.lock/${profile}/packages.txt"
  local stamp="${venv}/.requirements.md5"

  [[ -f "$lock" ]] && requirements="$lock"
  [[ -f "$requirements" ]] || die "${requirements} not found."

  local wanted
  wanted="$(md5_of "$requirements")"

  if [[ -f "$stamp" ]] && [[ "$(cat "$stamp")" == "$wanted" ]] && [[ -x "${venv}/bin/python" ]]; then
    printf '  %-11s ready. %s is unchanged.\n' "${profile}:" "$requirements"
    return 0
  fi

  if [[ ! -x "${venv}/bin/python" ]]; then
    printf '  %-11s creating %s with %s\n' "${profile}:" "$venv" "$("$PY_BIN" -V 2>&1)"
    "$PY_BIN" -m venv "$venv" || die "Could not create ${venv}."
  else
    printf '  %-11s %s changed. Installing again.\n' "${profile}:" "$requirements"
  fi

  # Without the stamp, an interrupted install is repeated on the next run.
  rm -f "$stamp"

  printf '  %-11s installing %s\n' "${profile}:" "$requirements"
  # The record pins pip, so pip is upgraded only when there is no record.
  if [[ "$requirements" != "$lock" ]]; then
    "${venv}/bin/python" -m pip install -q -U pip \
      || die "pip could not be upgraded in the ${profile} environment. Check the network."
  fi
  "${venv}/bin/python" -m pip install -q -r "$requirements" \
    || die "pip failed for the ${profile} profile. The error is above. Check that the package index is reachable."

  printf '%s' "$wanted" > "$stamp"
  printf '  %-11s ready.\n' "${profile}:"
}

PY_BIN="$(find_python)" || die "Python 3.11 or newer is required, and none was found.
Set PYTHON to the interpreter you want, for example:
  PYTHON=/usr/bin/python3.11 ./setup.sh
On a machine with no Python 3.11, uv installs one without administrator rights:
  curl -LsSf https://astral.sh/uv/install.sh | sh
  uv python install 3.11"

echo "Interpreter: ${PY_BIN} ($("$PY_BIN" -V 2>&1))"

if [[ $# -gt 0 ]]; then
  for name in "$@"; do
    case "$name" in
      extraction|analysis) build_profile "$name" ;;
      *) die "Unknown profile '${name}'. Use 'extraction' or 'analysis'." ;;
    esac
  done
else
  build_profile extraction
  build_profile analysis
fi
