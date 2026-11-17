#!/usr/bin/env bash
# Pack the eval runner and the sample BYOM submission.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
OUT="${OUT:-$ROOT/dist}"
mkdir -p "$OUT"

# --- eval runner (US) ---
RUNNER_STAGE="$(mktemp -d)"
mkdir -p "$RUNNER_STAGE/aiphysics-eval-runner"
cp -a "$ROOT/aiphysics_eval" "$RUNNER_STAGE/aiphysics-eval-runner/"
cp "$ROOT/run_eval.sh" "$RUNNER_STAGE/aiphysics-eval-runner/"
cp "$ROOT/requirements-eval.txt" "$RUNNER_STAGE/aiphysics-eval-runner/"
chmod +x "$RUNNER_STAGE/aiphysics-eval-runner/run_eval.sh"
# Drop caches
find "$RUNNER_STAGE" -type d -name '__pycache__' -exec rm -rf {} + 2>/dev/null || true

RUNNER_TGZ="$OUT/aiphysics-eval-runner.tgz"
tar -C "$RUNNER_STAGE" -czf "$RUNNER_TGZ" aiphysics-eval-runner
rm -rf "$RUNNER_STAGE"
echo "Wrote $RUNNER_TGZ ($(du -h "$RUNNER_TGZ" | awk '{print $1}'))"

# --- sample user submission ---
SUB_STAGE="$(mktemp -d)"
cp -a "$ROOT/fixtures/plate-byom-submission" "$SUB_STAGE/plate-byom-submission"
SUB_TGZ="$OUT/plate-byom-submission.tgz"
tar -C "$SUB_STAGE" -czf "$SUB_TGZ" plate-byom-submission
rm -rf "$SUB_STAGE"
echo "Wrote $SUB_TGZ ($(du -h "$SUB_TGZ" | awk '{print $1}'))"

echo
echo "Packed:"
echo "  runner: dist/aiphysics-eval-runner.tgz"
echo "  smoke:  dist/plate-byom-submission.tgz"
