#!/bin/bash
experiment="${1:-attacks}"

HB="$HOME/.api_worker.heartbeat"
MAX_AGE=120          # seconds; heartbeat is written every 30 s
SESSION="api_worker"

# 1) Is a worker already alive on ANY login node?
if (($# > 0)); then
  shift
fi
evaluation_batch_size_override="${1:-}"
if (($# > 1)); then
  echo "Usage: $0 [experiment] [evaluation_batch_size]" >&2
  exit 2
fi
source "$(dirname -- "${BASH_SOURCE[0]}")/sweep_configurations/${experiment}.sh"

# Optional override: set time=01:00:00 to override job.sh's 00:30:00 limit.
sbatch_override_args=()
if [[ -n ${time:-} ]]; then
  sbatch_override_args+=(--time="$time")
fi
if [[ -n ${not_for_launch:-} ]]; then
  echo "Config is not for launch, exiting." >&2
  exit 1
fi
if [[ -n ${gpu_count:-} ]]; then
  if [[ $gpu_count == 0 ]]; then
    sbatch_override_args+=(--gres=NONE --constraint=GENOA)
  else
    sbatch_override_args+=(--gres=gpu:"$gpu_count")
  fi
fi
if [[ -n ${memory:-} ]]; then
    sbatch_override_args+=(--mem="$memory")
fi
if [[ -n $evaluation_batch_size_override ]]; then
  evaluation_batch_size="$evaluation_batch_size_override"
elif [[ -z ${evaluation_batch_size:-} ]]; then
  evaluation_batch_size=32
fi
if ! [[ $evaluation_batch_size =~ ^[1-9][0-9]*$ ]]; then
  echo "Evaluation batch size must be a positive integer: $evaluation_batch_size" >&2
  exit 2
fi


START_WORKER=1
if [ -f "$HB" ]; then
    read -r HB_HOST HB_PID HB_TS < "$HB"
    AGE=$(( $(date +%s) - ${HB_TS%.*} ))
    if [ "$AGE" -lt "$MAX_AGE" ]; then
        echo "ERROR: worker already running on $HB_HOST (PID $HB_PID), last heartbeat ${AGE}s ago." >&2
        echo "To stop it:  ssh $HB_HOST 'kill $HB_PID'" >&2
        echo "(or: ssh $HB_HOST 'tmux kill-session -t $SESSION')" >&2
        START_WORKER=0
    else
    echo "Found stale heartbeat from $HB_HOST (${AGE}s old), starting a new worker."
    fi
fi

mkdir -p api_queue/api_waitlist
#Old check
#if tmux has-session -t strong-reject-api 2>/dev/null; then
#  echo "API worker tmux session 'strong-reject-api' already exists; not starting another."
if [[ $START_WORKER -eq 1 ]]; then
  echo "Starting API worker in tmux session 'strong-reject-api'..."
  if tmux_output=$(tmux new-session -d -s strong-reject-api \
    "$WORKDIR/envs/strong_env/bin/python scripts/file_api_worker.py --queue-root api_queue --env-file .env" 2>&1); then
    echo "Started API worker in tmux session 'strong-reject-api'."
  else
    tmux_status=$?
    printf "Failed to start API worker tmux session (exit %s): %s\n" \
      "$tmux_status" "${tmux_output:-no error output}" >&2
  fi
fi

for m in "${MODELS[@]}"; do
for d in "${DATASETS[@]}"; do
for a in "${ATTACKS[@]}"; do
for e in "${EVALS[@]}"; do
  model_address=$(python -c '
import sys
from ressources.models import hugging_face_model_addresses

name = sys.argv[1]
if name not in hugging_face_model_addresses:
    raise SystemExit(f"unknown model nickname: {name}")
print(hugging_face_model_addresses[name].split("/")[-1])
' "$m") || {
    echo "Skipping $m: no Hugging Face model address found"
    continue
  }
  model_name=${model_address##*/}
  result_dir="results/${model_name}_${d}_${a}"
  evaluation_file="${e}_evaluations.csv"
  already_computed=false
  if [[ -d "$result_dir" ]]; then
    for evaluation_path in "$result_dir"/*/"$evaluation_file"; do
      if [[ -f "$evaluation_path" ]]; then
        already_computed=true
        echo "Skipping $m/$d/$a/$e: found $evaluation_path"
        break
      fi
    done
  fi
  [[ "$already_computed" == true ]] && continue

  name="${m}_${d}_${a}_${e}"
  queued_job_names=$(squeue -h -u "$USER" -o '%j') || {
    echo "Failed to query queued jobs; not submitting $name" >&2
    exit 1
  }
  if grep -Fqx -- "$name" <<< "$queued_job_names"; then
    echo "Skipping $m/$d/$a/$e: job '$name' is already in the queue"
    continue
  fi

  jid=$(sbatch --parsable "${sbatch_override_args[@]}" --job-name="$name" \
    --export=ALL,MODEL="$m",DATASET="$d",ATTACK="$a",EVAL="$e",SLURM_JOB_NAME="$name",EVALUATION_BATCH_SIZE="$evaluation_batch_size" \
    scripts/job.sh)
  echo "SUBMITTED job $jid for $m/$d/$a/$e"
done
done
done  
done
