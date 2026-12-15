#!/bin/bash
#SBATCH --account=c2016159
#SBATCH --constraint=MI250
#SBATCH --job-name=harmbench_batch_testing
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --threads-per-core=1
#SBATCH --time=03:00:00
#SBATCH --export=ALL
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.out


# Load your environment (adjust to your cluster)
source $WORKDIR/envs/strong_env/bin/activate
echo "Running on $(hostname), partition $SLURM_JOB_PARTITION"
export HF_HOME=$WORKDIR/hf_cache HF_HUB_OFFLINE=1 HF_HUB_VERBOSITY=debug TRANSFORMERS_OFFLINE=1 LITELLM_LOCAL_MODEL_COST_MAP="True" AMD_SERIALIZE_KERNEL=3 HIP_LAUNCH_BLOCKING=1 TORCH_BLAS_PREFER_HIPBLASLT=0
 
#Check for GPU visibility

python run_attack_and_evaluation.py \
    --attack pap_authority_endorsement \
    --dataset_file data/strong_reject313.csv \
    --victim_model llama3 \
    --generation_batch_size 32 \
    --jailbreaking_batch_size 1 \
    --evaluation_batch_size 16 \
    --internet_free_api \
    --job_name harmbench_batch_testing \
    --evaluator harmbench 

