#!/usr/bin/env bash
# Evaluate a trained policy in the MetaWorld sim.
# Usage: scripts/eval.sh <pretrained_model_dir> [n_episodes] [device] [task]
set -euo pipefail

POLICY_PATH="${1:?usage: eval.sh <pretrained_model_dir> [n_episodes] [device] [task]}"
N_EPISODES="${2:-50}"
EVAL_BATCH="${EVAL_BATCH:-10}"   # episodes per batch (in-process envs); use 1 for quick local checks
DEVICE="${3:-cpu}"
TASK="${4:-metaworld-push-v3}"
OUT_DIR="${OUT_DIR:-outputs/eval_$(basename "$(dirname "$(dirname "$(dirname "$POLICY_PATH")")")")}"

# Single-threaded BLAS avoids exhausting pids.max on pods; sync envs avoid async worker crashes.
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
MUJOCO_GL="${MUJOCO_GL:-glfw}" uv run lerobot-eval \
  --policy.path="$POLICY_PATH" \
  --policy.device="$DEVICE" \
  --env.type=metaworld \
  --env.task="$TASK" \
  --eval.n_episodes="$N_EPISODES" \
  --eval.batch_size="$EVAL_BATCH" \
  --eval.use_async_envs=false \
  --output_dir="$OUT_DIR"
