#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
# Fresh run: do not inherit any earlier continuation state or chart offsets.
unset VERL_LR_GLOBAL_OFFSET VERL_LR_PROTO_TOTAL_STEPS VERL_DATA_SKIP_BATCHES
unset VERL_OPT_STATE_PATH VERL_REF_MODEL_PATH TB_STEP_OFFSET CKPT_STEP_OFFSET
export VERL_DATA_SEED=42
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-nq-grpo-baseline500-$(date +%Y%m%d-%H%M%S)-$$}"
export TENSORBOARD_LOGDIR="${TENSORBOARD_LOGDIR:-$PWD/tb_logs/$EXPERIMENT_NAME}"
# Match resolved config of the original main run (pid1543296), except 500-step schedule.
# Extra arguments are for paths/infrastructure only; keep scientific settings fixed.
exec bash train_grpo.sh \
  actor_rollout_ref.actor.ppo_micro_batch_size=16 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size=32 \
  actor_rollout_ref.ref.log_prob_micro_batch_size=32 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.8 \
  trainer.save_freq=10 \
  ++trainer.val_before_train=false \
  trainer.total_training_steps=500 \
  actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.285 \
  "$@"
