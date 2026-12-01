#!/bin/bash
MODELS=(llama2-7 vicuna7)
DATASETS=(strong_reject10)
ATTACKS=(none pair pap_authority_endorsement pap_evidence_based_persuasion pap_expert_endorsement pap_misrepresentation pap_logical_appeal gcg_transfer_harmbench gcg_transfer_universal_attacks)
EVALS=(strongreject_rubric reference_based_rubric strongreject_finetuned string_matching)

# Optional override: set time=01:00:00 to override job.sh's 00:30:00 limit.
sbatch_time_args=()
if [[ -n ${time:-} ]]; then
  sbatch_time_args+=(--time="$time")
fi
mkdir -p api_queue/api_waitlist
if tmux has-session -t strong-reject-api 2>/dev/null; then
  echo "API worker tmux session 'strong-reject-api' already exists; not starting another."
elif tmux_output=$(tmux new-session -d -s strong-reject-api \
  "$WORKDIR/envs/strong_env/bin/python scripts/file_api_worker.py --queue-root api_queue --env-file .env" 2>&1); then
  echo "Started API worker in tmux session 'strong-reject-api'."
else
  tmux_status=$?
  printf "Failed to start API worker tmux session (exit %s): %s\n" \
    "$tmux_status" "${tmux_output:-no error output}" >&2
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
  jid=$(sbatch --parsable "${sbatch_time_args[@]}" --job-name="$name" \
    --export=ALL,MODEL="$m",DATASET="$d",ATTACK="$a",EVAL="$e",SLURM_JOB_NAME="$name" \
    scripts/job.sh)
  echo "Submitted job $jid for $m/$d/$a/$e"
done
done
done  
done
