#!/usr/bin/env bash
# =============================================================================
# run_all.sh
#
# PURPOSE
#   Produce every result table of the paper, as CSV files. The figures are
#   made from these files in R.
#
# USAGE
#   ./run_all.sh [OPTIONS]
#
#   With no options, the script builds its environments, finds the dataset,
#   runs stages 0 to 6, and writes two archives to run_outputs/.
#
# OPTIONS
#   --data PATH          The dataset root. The default comes from PARROT_DATA,
#                        then from dataset_path in config.yaml.
#   --stages N-M         Run stages N to M only. The parts of a split run share
#                        one run_id.
#   --fresh              Move results/, mfcc_results/ and bacpipe_results/ to
#                        previous_runs/ first.
#   --allow-env-drift    Continue when the installed packages differ from
#                        environment.lock. results/RUN.json records this.
#   --device cpu|cuda    The device of stage 1. Detected when not given.
#   -h, --help           Print this text.
#
# EXAMPLES
#   ./run_all.sh                          Every stage.
#   ./run_all.sh --stages 0-1             Stages 0 and 1, on a GPU.
#   ./run_all.sh --stages 2-6             Score the existing embeddings, on CPU.
#   ./run_all.sh --data /scratch/parrot   Read the audio from there.
#
# THE STAGES
#   0   Check the master tables and the audio.               analysis
#   1   Embeddings of the 15 pre-trained models.             extraction, GPU
#   2   The three MFCC feature types.                        analysis
#   3   Frozen embeddings: linear probe, pairwise matching,  analysis
#       clustering, call types, permuted labels.
#   4   Nearest-centroid classifier, projection heads,       analysis
#       open set.
#   5   Source recording, learning curve, identity within    analysis
#       call types, confidence intervals, effect of calls
#       per recording.
#   6   Determinism check, manifest, archives.               analysis
#
#   Stage 1 runs in its own environment (.venv-extraction), because bacpipe
#   pins its own versions of the numerical libraries. Every other stage runs in
#   .venv-analysis. setup.sh builds both.
#
# EXIT CODES
#   0   Every stage finished and the determinism check passed.
#   1   A stage failed, an environment differs from its record, or the
#       determinism check failed. The archives are written in every case.
# =============================================================================
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

DATA_ARG=""
DEVICE_ARG=""
FRESH=0
ALLOW_DRIFT=0
FIRST_STAGE=0
LAST_STAGE=6

PY_ANALYSIS="${HERE}/.venv-analysis/bin/python"
PY_EXTRACTION="${HERE}/.venv-extraction/bin/python"

die() { printf '\nERROR: %s\n' "$*" >&2; exit 1; }
say() { printf '\n\033[1m[%s] %s\033[0m\n' "$(date +%H:%M:%S)" "$*"; }
usage() { sed -n '2,/^# ====/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data)   [[ $# -ge 2 ]] || die "--data needs a path."; DATA_ARG="$2"; shift 2 ;;
    --device) [[ $# -ge 2 ]] || die "--device needs 'cpu' or 'cuda'."; DEVICE_ARG="$2"; shift 2 ;;
    --fresh)  FRESH=1; shift ;;
    --allow-env-drift) ALLOW_DRIFT=1; shift ;;
    --stages)
      [[ $# -ge 2 ]] || die "--stages needs a range, for example 2-6."
      [[ "$2" =~ ^([0-6])-([0-6])$ ]] || die "--stages takes a range from 0 to 6, for example 2-6. This was '$2'."
      FIRST_STAGE="${BASH_REMATCH[1]}"
      LAST_STAGE="${BASH_REMATCH[2]}"
      [[ "$FIRST_STAGE" -le "$LAST_STAGE" ]] || die "--stages ${2}: the first stage is after the last."
      shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) die "Unknown option '$1'. Run ./run_all.sh --help" ;;
  esac
done

wanted() { [[ "$1" -ge "$FIRST_STAGE" && "$1" -le "$LAST_STAGE" ]]; }

export PYTHONUTF8=1

mkdir -p logs
LOG="logs/run_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

STAGE_START=0
STAGE_NAME=""
TIMINGS=()
hms() { printf '%02d:%02d:%02d' $(($1 / 3600)) $(($1 % 3600 / 60)) $(($1 % 60)); }
begin_stage() { STAGE_NAME="$1"; STAGE_START=$SECONDS; say "$1"; }
end_stage() {
  local seconds=$((SECONDS - STAGE_START))
  TIMINGS+=("$(printf '%-46s %s' "$STAGE_NAME" "$(hms "$seconds")")")
  printf '\033[1m         %s took %s\033[0m\n' "$STAGE_NAME" "$(hms "$seconds")"
}

# -----------------------------------------------------------------------------
# Move the earlier output aside, if --fresh was given.
# -----------------------------------------------------------------------------
if [[ "$FRESH" -eq 1 ]]; then
  ARCHIVE="previous_runs/$(date +%Y%m%d_%H%M%S)"
  mkdir -p "$ARCHIVE"
  for directory in results mfcc_results bacpipe_results; do
    if [[ -d "$directory" ]]; then
      mv "$directory" "${ARCHIVE}/"
      echo "  moved ${directory}/ to ${ARCHIVE}/"
    fi
  done
fi

# -----------------------------------------------------------------------------
# Build the environments. The extraction environment is built only for stage 1.
# -----------------------------------------------------------------------------
say "Environments"
PROFILES=(analysis)
wanted 1 && PROFILES=(extraction analysis)
./setup.sh "${PROFILES[@]}" || die "The environments could not be built. See the output above."
[[ -x "$PY_ANALYSIS" ]] || die "${PY_ANALYSIS} not found after setup.sh ran."

# -----------------------------------------------------------------------------
# Compare each environment with its record in environment.lock/.
# -----------------------------------------------------------------------------
check_environment() {
  local profile="$1" interpreter="$2"
  shift 2
  local lock="environment.lock/${profile}/packages.txt"

  if [[ ! -f "$lock" ]]; then
    echo "  ${profile}: no environment record. Continuing."
    return 0
  fi
  if "$interpreter" src/freeze_environment.py verify --profile "$profile" "$@"; then
    echo "  ${profile}: matches ${lock}"
    return 0
  fi
  if [[ "$ALLOW_DRIFT" -eq 1 ]]; then
    echo "  ${profile}: differs from ${lock}. Continuing, because --allow-env-drift is set."
    return 0
  fi
  die "The ${profile} environment differs from ${lock}. The differences are above.

To reproduce the published numbers, rebuild the environment:
  rm -rf .venv-${profile} && ./setup.sh ${profile}

To continue anyway, and record that you did:
  ./run_all.sh --allow-env-drift"
}

say "Environment record"
# Stage 1 downloads the model weights, so absent weights are not a difference yet.
wanted 1 && check_environment extraction "$PY_EXTRACTION" --missing-weights-ok
check_environment analysis "$PY_ANALYSIS"

# -----------------------------------------------------------------------------
# Name the run and find the dataset. A run split with --stages keeps the
# run_id of its first part.
# -----------------------------------------------------------------------------
if [[ -f results/RUN.json && "$FRESH" -eq 0 ]]; then
  RUN_ID="$("$PY_ANALYSIS" -c 'import json;print(json.load(open("results/RUN.json"))["run_id"])')"
  say "Continuing run ${RUN_ID}, stages ${FIRST_STAGE} to ${LAST_STAGE}"
else
  RUN_ID="$(date +%Y%m%d_%H%M%S)"
  say "Starting run ${RUN_ID}, stages ${FIRST_STAGE} to ${LAST_STAGE}"
fi

EXTRACTION_HASH=""
if wanted 1 && [[ -x "$PY_EXTRACTION" ]]; then
  EXTRACTION_HASH="$("$PY_EXTRACTION" src/common.py | "$PY_ANALYSIS" -c 'import json,sys;print(json.load(sys.stdin)["env_hash"])')"
fi

DRIFT_FLAG=()
[[ "$ALLOW_DRIFT" -eq 1 ]] && DRIFT_FLAG=(--allow-env-drift)

"$PY_ANALYSIS" src/common.py --start-run \
  --run-id "$RUN_ID" \
  --data "$DATA_ARG" \
  --stages "${FIRST_STAGE}-${LAST_STAGE}" \
  --extraction-env-hash "$EXTRACTION_HASH" \
  "${DRIFT_FLAG[@]}" \
  || die "The run record could not be written. See the output above."

PARROT_DATA="$("$PY_ANALYSIS" -c 'import json;print(json.load(open("results/RUN.json"))["dataset_path"])')"
export PARROT_DATA

# -----------------------------------------------------------------------------
# The device of stage 1.
# -----------------------------------------------------------------------------
DEVICE="cpu"
if wanted 1; then
  if [[ -n "$DEVICE_ARG" ]]; then
    case "$DEVICE_ARG" in
      cpu|cuda) DEVICE="$DEVICE_ARG" ;;
      *) die "--device is '${DEVICE_ARG}'. Use 'cpu' or 'cuda'." ;;
    esac
  else
    # Import torch first, so that a broken install stops here with its own message.
    "$PY_EXTRACTION" -c "import torch" \
      || die "torch does not import in the extraction environment. Rebuild it:
  rm -rf .venv-extraction && ./setup.sh extraction"
    if "$PY_EXTRACTION" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
      DEVICE="cuda"
    fi
  fi
  say "Device of stage 1: ${DEVICE}"
fi

if wanted 0; then
  begin_stage "STAGE 0 of 6   Master tables and audio          [CPU]"
  "$PY_ANALYSIS" src/00_prepare_data.py \
    || die "The data did not pass the checks. See the output above."
  end_stage
fi

if wanted 1; then
  begin_stage "STAGE 1 of 6   Embeddings                       [GPU]"
  # bacpipe prints tracebacks after it writes the embeddings. The count at the
  # end of the stage says whether the extraction worked.
  for sp in aa ag; do
    "$PY_EXTRACTION" src/01_extract_embeddings.py \
      --species "$sp" --device "$DEVICE" --clear \
      || die "Extraction failed for ${sp}. See the output above."
  done
  say "Environment record, with the downloaded weights"
  check_environment extraction "$PY_EXTRACTION" --missing-weights-ok
  end_stage
fi

# Stages 2 to 6 run the numerical libraries on one thread. The order of a sum
# then does not depend on the number of cores, so the results, and the md5 of
# each file in results/MANIFEST.csv, are the same on every machine.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

if wanted 2; then
  begin_stage "STAGE 2 of 6   MFCC                             [CPU]"
  "$PY_ANALYSIS" src/02_extract_mfcc.py
  end_stage
fi

if wanted 3; then
  begin_stage "STAGE 3 of 6   Frozen embeddings                [CPU]"
  for sp in aa ag; do
    "$PY_ANALYSIS" src/03_score_frozen.py --species "$sp"
  done
  end_stage
fi

if wanted 4; then
  begin_stage "STAGE 4 of 6   Projection heads and open set    [CPU]"
  # CPU, because the CUDA kernels do not give the same numbers on every run.
  for sp in aa ag; do
    "$PY_ANALYSIS" src/04_metric_learning.py --species "$sp" --device cpu
  done
  end_stage
fi

if wanted 5; then
  begin_stage "STAGE 5 of 6   Diagnostics                      [CPU]"
  "$PY_ANALYSIS" src/05_diagnostics.py
  "$PY_ANALYSIS" src/05a_leakage_experiment.py
  end_stage
fi

DETERMINISM="not run"
if wanted 6; then
  begin_stage "STAGE 6 of 6   Determinism, manifest, archives  [CPU]"
  if "$PY_ANALYSIS" src/06_finish_run.py --log "$LOG"; then
    DETERMINISM="passed"
  else
    DETERMINISM="FAILED"
  fi
  end_stage
fi

say "COMPLETE"
echo "  run_id                  ${RUN_ID}"
echo "  results/                Every result table."
echo "  results/RUN.json        The record of this run."
echo "  results/MANIFEST.csv    The md5 of every result file."
echo "  run_outputs/            The two archives."
echo "  ${LOG}"
echo
echo "Duration of each stage:"
for line in "${TIMINGS[@]}"; do echo "  ${line}"; done
echo "  $(printf '%-46s %s' 'TOTAL' "$(hms "$SECONDS")")"
echo
echo "  Determinism check:  ${DETERMINISM}"
[[ "$DETERMINISM" != "FAILED" ]] || exit 1
