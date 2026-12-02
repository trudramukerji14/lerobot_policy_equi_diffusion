#!/usr/bin/env bash
# Launch training inside a detached tmux session so it survives SSH disconnects.
#
#   bash scripts/gpu_run.sh                      # baseline run with defaults below
#   STEPS=20 BATCH_SIZE=8 JOB=gpu_smoke bash scripts/gpu_run.sh   # cheap 20-step GPU test
#   AUTO_SHUTDOWN=1 bash scripts/gpu_run.sh      # power off the machine when training ends
#   RESUME=outputs/<JOB>_diffusion_lerobot_metaworld_mt50/checkpoints/<step>/pretrained_model \
#     JOB=<JOB> bash scripts/gpu_run.sh          # continue a previous session
#
# Watch:   tmux attach -t train      (detach with Ctrl-b then d)
# Log:     tail -f outputs/<JOB>.log
set -euo pipefail

JOB="${JOB:-baseline}"
STEPS="${STEPS:-27500}"          # paper: 50000/n epochs = 1000 epochs for 50 demos; 3521 frames / 128 = 27.5 steps/epoch
EVAL_FREQ="${EVAL_FREQ:-2750}"   # 10 eval rounds over 27,500 steps (paper: 50; cost trade-off)
EVAL_EPISODES="${EVAL_EPISODES:-10}"  # not stated in the paper; trade-off vs. eval time
LOG_FREQ="${LOG_FREQ:-50}"       # loss line every N steps (use 10 for short tests)
# Native 480x480 images OOM a 23GB GPU at batch 128. Resize + random crop (ratio 0.9, like the
# robomimic 84 -> 76 crop). Must be identical for baseline and EquiDiff. RESIZE="" disables.
RESIZE="${RESIZE:-128 128}"
CROP_RATIO="${CROP_RATIO:-0.9}"
BATCH_SIZE="${BATCH_SIZE:-128}"  # paper: 128
SAVE_FREQ="${SAVE_FREQ:-2750}"   # = EVAL_FREQ so every eval round has a checkpoint
# Auto worker count = min(16, cpus, mem_GB/4). 16 was fine on a 250GB pod; 8 workers got OOM-killed on
# a 47GB pod (~0.7GB float32 batches x prefetch 4). Override with NUM_WORKERS=.
if [ -z "${NUM_WORKERS:-}" ]; then
  memmax=$(cat /sys/fs/cgroup/memory.max 2>/dev/null || echo max)
  if [ "$memmax" = "max" ]; then
    mem_gb=$(awk '/MemTotal/{print int($2/1048576)}' /proc/meminfo 2>/dev/null || echo 64)
  else
    mem_gb=$((memmax / 1073741824))
  fi
  NUM_WORKERS=$((mem_gb / 4))
  [ "$NUM_WORKERS" -gt 16 ] && NUM_WORKERS=16
  [ "$NUM_WORKERS" -gt "$(nproc)" ] && NUM_WORKERS=$(nproc)
  [ "$NUM_WORKERS" -lt 1 ] && NUM_WORKERS=1
  echo "Auto NUM_WORKERS=${NUM_WORKERS} (mem=${mem_gb}GB, cpus=$(nproc))"
fi
# Run the eval episodes of each in-training eval in parallel (one ~3 min episode vs 10 in series).
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-${EVAL_EPISODES}}"
# Each checkpoint is ~4.9GB (3GB of it optimizer state), so 10 of them overflow a 50GB pod disk.
# Keep training_state only for the newest N checkpoints (older ones stay usable for eval). "" keeps all.
KEEP_STATE="${KEEP_STATE:-1}"
POLICY="${POLICY:-diffusion}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-0}"
# Resume a previous session: RESUME=<.../checkpoints/<step>/pretrained_model> with the same JOB/STEPS.
# (Never combined with --overwrite, which would delete the run being resumed.)
RESUME="${RESUME:-}"
if [ -n "${RESUME}" ]; then
  RUN_FLAGS="--resume ${RESUME}"; TEE_FLAGS="-a"
else
  RUN_FLAGS="--overwrite"; TEE_FLAGS=""
fi

mkdir -p outputs
LOG="outputs/${JOB}.log"

# Pod fixes: single-threaded BLAS (OpenBLAS spawned 64 threads/process and hit pids.max), headless EGL
# rendering for MetaWorld, and in-process eval envs (async workers crashed on the pod).
PODENV="HF_XET_HIGH_PERFORMANCE=${HF_XET_HIGH_PERFORMANCE:-1} OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=${MUJOCO_GL:-egl}"

CMD="env ${PODENV} uv run python train.py \
  --repo-id lerobot/metaworld_mt50 --episodes 2000 2049 \
  --drop-features observation.environment_state \
  --policy ${POLICY} --horizon 16 --n-action-steps 8 \
  --device cuda --steps ${STEPS} --batch-size ${BATCH_SIZE} \
  --save-freq ${SAVE_FREQ} --num-workers ${NUM_WORKERS} --log-freq ${LOG_FREQ} \
  ${RESIZE:+--resize-shape ${RESIZE} --crop-ratio ${CROP_RATIO}} \
  --env-task metaworld-push-v3 --env-eval-freq ${EVAL_FREQ} --eval-episodes ${EVAL_EPISODES} \
  --eval-batch-size ${EVAL_BATCH_SIZE} --no-eval-async-envs \
  ${KEEP_STATE:+--keep-training-state ${KEEP_STATE}} \
  --job-name ${JOB} ${RUN_FLAGS} 2>&1 | tee ${TEE_FLAGS} ${LOG}"

if [ "${AUTO_SHUTDOWN}" = "1" ]; then
  # Shut down whether training succeeded or failed, so a crash doesn't keep billing.
  CMD="${CMD}; sudo shutdown -h now || shutdown -h now"
fi

tmux kill-session -t train 2>/dev/null || true
tmux new-session -d -s train "${CMD}"

echo "Started tmux session 'train' (job=${JOB}, steps=${STEPS}, batch=${BATCH_SIZE})."
echo "Attach: tmux attach -t train    Log: tail -f ${LOG}"
echo "Checkpoints: outputs/${JOB}_${POLICY}_lerobot_metaworld_mt50/checkpoints/"
[ "${AUTO_SHUTDOWN}" = "1" ] && echo "AUTO_SHUTDOWN=1: the machine will power off when training ends."
