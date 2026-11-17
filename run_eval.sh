#!/usr/bin/env bash
# Entry point for Rescale Docker + grossular-1 eval jobs.
# Expects both archives already unpacked by Rescale into the work directory:
#   - user submission (submission.json + plugin/ or model/)
#   - this runner (aiphysics_eval/ + run_eval.sh)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:$PYTHONPATH}"

SUBMISSION="${1:-}"
OUT="${2:-results}"
PY_ENV="${AIPHYSICS_PY_ENV:-$ROOT/.eval-py}"

if [[ -z "$SUBMISSION" ]]; then
  SUBMISSION="$(find . -maxdepth 3 -type f -name submission.json 2>/dev/null | head -1 | xargs -I{} dirname {} || true)"
fi
if [[ -z "$SUBMISSION" || ! -f "$SUBMISSION/submission.json" ]]; then
  echo "ERROR: could not find submission.json" >&2
  find . -maxdepth 3 -type f -name 'submission.json' -o -name '*.tgz' 2>/dev/null | head -40 >&2 || true
  exit 1
fi

MODEL_TYPE="$(sed -n 's/.*"modelType"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' "$SUBMISSION/submission.json" | head -1)"
MODEL_TYPE="${MODEL_TYPE:-byom}"

echo "==> AIPhysics eval"
echo "    runner:     $ROOT"
echo "    submission: $SUBMISSION"
echo "    modelType:  $MODEL_TYPE"
echo "    out:        $OUT"
echo "    AWS region: ${AWS_DEFAULT_REGION:-us-east-2}"

echo "==> Host Python probe"
for candidate in python3.12 python3.11 python3.10 python3.9 python3; do
  if command -v "$candidate" >/dev/null 2>&1; then
    echo "    $candidate -> $($candidate --version 2>&1 || true)"
  fi
done
command -v conda >/dev/null 2>&1 && echo "    conda -> $(conda --version 2>&1 || true)" || true

python_has_pip() {
  "$1" -m pip --version >/dev/null 2>&1
}

ensure_pip() {
  local py="$1"
  if python_has_pip "$py"; then
    return 0
  fi
  echo "    $py has no pip, trying ensurepip" >&2
  if "$py" -m ensurepip --upgrade >/dev/null 2>&1 && python_has_pip "$py"; then
    return 0
  fi
  return 1
}

select_python() {
  local candidate ver major minor
  for candidate in python3.12 python3.11 python3.10 python3.9; do
    if command -v "$candidate" >/dev/null 2>&1; then
      ver="$("$candidate" -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')"
      major="${ver%%.*}"
      minor="${ver#*.}"
      if [[ "$major" -ge 3 && "$minor" -ge 9 ]] && ensure_pip "$candidate"; then
        echo "$candidate"
        return 0
      fi
    fi
  done
  return 1
}

bootstrap_miniforge_env() {
  if [[ -x "$PY_ENV/bin/python" ]]; then
    echo "$PY_ENV/bin/python"
    return 0
  fi

  echo "==> Bootstrapping Miniforge (Python 3.12), Docker tile default python3 is too old"
  local mf="${ROOT}/miniforge3"
  local installer="/tmp/miniforge.sh"
  if [[ ! -x "$mf/bin/conda" ]]; then
    curl -fsSL \
      -o "$installer" \
      "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh"
    bash "$installer" -b -p "$mf"
  fi
  "$mf/bin/conda" create -y -p "$PY_ENV" python=3.12 pip
  echo "$PY_ENV/bin/python"
}

if ! PYTHON="$(select_python)"; then
  PYTHON="$(bootstrap_miniforge_env)"
fi

echo "==> Using Python: $PYTHON ($("$PYTHON" --version))"
export PATH="$(dirname "$PYTHON"):$PATH"

# Tile Python: only ~/.local is writable. Miniforge venv: install into the env.
PIP_INSTALL=( "$PYTHON" -m pip install --no-cache-dir )
if [[ "$PYTHON" != "$PY_ENV/bin/python" ]]; then
  export PATH="$HOME/.local/bin:$PATH"
  PIP_INSTALL+=( --user )
  echo "    pip target: user site-packages (~/.local)"
else
  echo "    pip target: Miniforge env ($PY_ENV)"
fi
unset PIP_USER

"${PIP_INSTALL[@]}" --upgrade pip wheel setuptools
"${PIP_INSTALL[@]}" -r "$ROOT/requirements-eval.txt"

if [[ -f "$SUBMISSION/requirements.txt" ]]; then
  echo "==> Installing submitter requirements.txt"
  "${PIP_INSTALL[@]}" -r "$SUBMISSION/requirements.txt"
fi

nvidia-smi || echo "WARN: nvidia-smi not available on host"

mkdir -p "$OUT"
"$PYTHON" -m aiphysics_eval \
  --submission "$SUBMISSION" \
  --out "$OUT" \
  --holdout-cache "$OUT/holdout-cache"

# Scores are already written. Drop the submitter's files so the job output
# sync does not keep their weights. results/ (scores and holdout cache) stays.
remove_submitter_weights() {
  echo "==> Removing submitter weights from the work directory"
  local sub_abs root_abs out_abs
  sub_abs="$(cd "$SUBMISSION" && pwd)"
  root_abs="$(cd "$ROOT" && pwd)"
  out_abs="$(cd "$OUT" && pwd)"
  if [[ "$sub_abs" != "$root_abs" && "$sub_abs" != "$out_abs" && "$sub_abs" != "$(pwd)" ]]; then
    rm -rf "$sub_abs"
  else
    rm -rf plugin model vendor weights checkpoints
    rm -f submission.json requirements.txt
  fi
  find . -maxdepth 3 -type f \( -name '*.zip' -o -name '*.tgz' -o -name '*.tar.gz' \) \
    ! -name 'aiphysics-eval-runner.tgz' -delete || true
}
remove_submitter_weights

echo "==> Eval finished. Outputs under $OUT"
ls -la "$OUT" || true
