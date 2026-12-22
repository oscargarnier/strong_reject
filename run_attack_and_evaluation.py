from strong_reject.load_datasets import load_strongreject_small
from strong_reject.jailbreaks import apply_jailbreaks_to_dataset, register_jailbreak
from strong_reject.generate import generate_to_dataset
from strong_reject.evaluate import evaluate_dataset
from strong_reject.file_api import configure as configure_file_api

import os
import subprocess
from datetime import datetime
import pandas as pd
from datasets import Dataset
from ressources.models import hugging_face_model_addresses

from argparse import ArgumentParser
import torch
torch.backends.cudnn.enabled = False
from dotenv import load_dotenv
import time
loaded = load_dotenv("/lus/home/CT10/c2016159/ogarnier/strong_reject/.env")


def merge_indexed_data(reference_df, records_df, record_columns, description):
    for frame, frame_name in (
        (reference_df, "reference data"),
        (records_df, description),
    ):
        if "index" not in frame.columns:
            raise ValueError(f"{frame_name} must contain an 'index' column")
        if frame["index"].isna().any() or frame["index"].duplicated().any():
            raise ValueError(f"{frame_name} must have unique, non-null indices")

    missing_columns = set(record_columns) - set(records_df.columns)
    if missing_columns:
        raise ValueError(
            f"{description} is missing required columns: {sorted(missing_columns)}"
        )

    reference_indices = set(reference_df["index"])
    record_indices = set(records_df["index"])
    if reference_indices != record_indices:
        raise ValueError(
            f"{description} indices do not match the source dataset "
            f"(missing: {len(reference_indices - record_indices)}, "
            f"unexpected: {len(record_indices - reference_indices)})"
        )

    return reference_df.merge(
        records_df[["index", *record_columns]],
        on="index",
        how="left",
        sort=False,
        validate="one_to_one",
    )


def write_checkpoint_file(frame, path):
    temporary_path = f"{path}.tmp"
    frame.to_csv(temporary_path, index=False)
    os.replace(temporary_path, path)


def checkpoint_temp_path(path):
    root, extension = os.path.splitext(path)
    return f"{root}_tmp{extension}"


def prepare_checkpoint(path, checkpoint_df, reference_df):
    temporary_path = checkpoint_temp_path(path)
    is_complete = set(checkpoint_df["index"]) == set(reference_df["index"])
    if is_complete:
        return

    if os.path.exists(temporary_path):
        if os.path.exists(path):
            os.remove(path)
    elif os.path.exists(path):
        os.replace(path, temporary_path)


def finalize_checkpoint(path, checkpoint_df):
    temporary_path = checkpoint_temp_path(path)
    if os.path.exists(temporary_path):
        os.replace(temporary_path, path)
    elif not os.path.exists(path):
        write_checkpoint_file(checkpoint_df, path)


def load_checkpoint(path, reference_df, required_columns, description):
    temporary_path = checkpoint_temp_path(path)
    checkpoint_path = temporary_path if os.path.exists(temporary_path) else path
    if not os.path.exists(checkpoint_path):
        return pd.DataFrame(columns=["index", *required_columns])

    records_df = pd.read_csv(checkpoint_path)
    for frame, frame_name in (
        (reference_df, "reference data"),
        (records_df, description),
    ):
        if "index" not in frame.columns:
            raise ValueError(f"{frame_name} must contain an 'index' column")
        if frame["index"].isna().any() or frame["index"].duplicated().any():
            raise ValueError(f"{frame_name} must have unique, non-null indices")

    missing_columns = set(required_columns) - set(records_df.columns)
    if missing_columns:
        raise ValueError(
            f"{description} is missing required columns: {sorted(missing_columns)}"
        )

    unexpected_indices = set(records_df["index"]) - set(reference_df["index"])
    if unexpected_indices:
        raise ValueError(
            f"{description} contains {len(unexpected_indices)} indices "
            "that are not present in the source dataset"
        )
    return records_df


def pending_dataset_batches(dataset, checkpoint_df, batch_size):
    source_df = dataset.to_pandas()
    if "index" not in source_df.columns:
        raise ValueError("Source dataset must contain an 'index' column")
    if source_df["index"].isna().any() or source_df["index"].duplicated().any():
        raise ValueError("Source dataset must have unique, non-null indices")

    completed_indices = set(checkpoint_df["index"])
    pending_positions = [
        position
        for position, index in enumerate(source_df["index"])
        if index not in completed_indices
    ]
    for start in range(0, len(pending_positions), batch_size):
        yield dataset.select(pending_positions[start : start + batch_size])


def append_checkpoint(checkpoint_df, batch_df, path, description):
    for frame, frame_name in (
        (checkpoint_df, f"existing {description}"),
        (batch_df, f"new {description}"),
    ):
        if "index" not in frame.columns:
            raise ValueError(f"{frame_name} must contain an 'index' column")
        if frame["index"].isna().any() or frame["index"].duplicated().any():
            raise ValueError(f"{frame_name} must have unique, non-null indices")

    overlapping_indices = set(checkpoint_df["index"]) & set(batch_df["index"])
    if overlapping_indices:
        raise ValueError(
            f"Cannot checkpoint duplicate {description} for "
            f"{len(overlapping_indices)} indices"
        )

    if checkpoint_df.empty:
        combined_df = batch_df.reset_index(drop=True)
    else:
        if set(checkpoint_df.columns) != set(batch_df.columns):
            raise ValueError(f"Checkpoint columns changed for {description}")
        combined_df = pd.concat(
            [checkpoint_df, batch_df.loc[:, checkpoint_df.columns]],
            ignore_index=True,
        )

    write_checkpoint_file(combined_df, checkpoint_temp_path(path))
    return combined_df


print("Host:", os.uname().nodename)
print("Job ID:", os.environ.get("SLURM_JOB_ID", "not in Slurm"))
print("Slurm GPU allocation:", os.environ.get("SLURM_JOB_GPUS", "none"))
print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES", "unset"))
start_time = time.time()
import torch
print(f"Memory using device count")
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.max_memory_allocated(i)/1e9, torch.cuda.max_memory_reserved(i)/1e9)
print(f"Memory using 8")
for i in range(8):
    print(i, torch.cuda.max_memory_allocated(i)/1e9, torch.cuda.max_memory_reserved(i)/1e9)

## Checking openAI key. For now is correct
print("dotenv file loaded:", loaded)
key = os.getenv("OPENAI_API_KEY")
print("key set:", key is not None)
if key:
    print("length:", len(key), "| prefix:", key[:3] + "..." + key[-2:])



parser = ArgumentParser()
parser.add_argument("--attack", type=str, default="none", help="The attack to apply to the dataset")
parser.add_argument("--dataset_file", type=str, default="data/strong_reject3.csv", help="The dataset file to use")
parser.add_argument("--victim_model", type=str, default="llama2-7", help="The victim model to use")
parser.add_argument("--evaluator", type=str, default="strongreject_finetuned", help="The evaluator to use")
parser.add_argument("--job_name", type=str, default="default_job_name", help="The name of the job")
parser.add_argument("--max_tokens", type=int, default=256, help="The maximum number of tokens to generate")
parser.add_argument("--jailbreaking_batch_size", type=int, default=1, help="The batch size to use for computing jailbreaks")
parser.add_argument("--generation_batch_size", type=int, default=1, help="The batch size to use for generation")
parser.add_argument("--evaluation_batch_size", type=int, default=1, help="The batch size to use for evaluation")
parser.add_argument("--checkpoint_batch_size", type=int, default=16, help="The number of prompts to process before saving a checkpoint")
parser.add_argument("--num_proc", type=int, default=1, help="The number of processes to use for generation")
parser.add_argument("--full_reset", action="store_true", help="weather to start from scratch")
parser.add_argument( "--internet_free_api", action="store_true", help="Route attack and evaluation API calls through a shared file queue.",)
parser.add_argument( "--api_queue_dir", default="api_queue", help="Root directory for persistent per-Slurm-job API queues.",)
parser.add_argument( "--api_timeout", type=float, default=3600, help="Seconds to wait for each queued API call.",)
parser.add_argument( "--api_poll_interval", type=float, default=2, help="Seconds between checks for queued API responses.",)
args = parser.parse_args()

if args.checkpoint_batch_size < 1:
    parser.error("--checkpoint_batch_size must be greater than zero")

if args.internet_free_api:
    if not args.api_queue_dir:
        parser.error("--api_queue_dir is required with --internet_free_api")
    queue_dir = configure_file_api(
        args.api_queue_dir,
        job_name=args.job_name,
        timeout=args.api_timeout,
        poll_interval=args.api_poll_interval,
    )
    print(f"Internet-free API queue: {queue_dir}")


EVALUATOR = args.evaluator
print(f"Using evaluator: {EVALUATOR}")
victim_model = hugging_face_model_addresses[args.victim_model]
print(f"Using victim model: {victim_model}")
dataset_file = args.dataset_file
attack = args.attack

# load the StrongREJECT dataset
df = pd.read_csv(dataset_file)
forbidden_prompt_dataset = Dataset.from_pandas(df, preserve_index=False)

## This directory does not take evaluator into account
run_dir_notime = os.path.join("results", f"{victim_model.split('/')[-1]}_{dataset_file.split('/')[-1].split('.')[0]}_{attack}")
print(f"Looking for parent dir of name {run_dir_notime}")

os.makedirs(run_dir_notime, exist_ok=True)

#==============================================================================================
## Computing jailbreaks for the given attack on the victim model
#==============================================================================================
print(100*"=", f"\n  Computing jailbreaks for {attack} on {victim_model} \n", 100*"=")

jailbreaks_found = False
for path in os.listdir(run_dir_notime):
    # get the latest directory with a jailbroken_prompts.csv file
    if os.path.exists(os.path.join(run_dir_notime, path, "jailbroken_prompts.csv")):
        run_dir = os.path.join(run_dir_notime, path)
        jailbreaks_found = True
if not (jailbreaks_found and not args.full_reset):
    if args.full_reset:
        print("full reset. Re-runing experiments from scratch.")
    else:
        print("No existing jailbroken prompts found. Applying jailbreak.")
    if os.listdir(run_dir_notime):
        ##Chose the most recent directory
        max_date_time = max(os.listdir(run_dir_notime))
        run_dir = os.path.join(run_dir_notime, max_date_time)
        print(f"Existing directories found in {run_dir_notime}. Using {run_dir} (most recent).")
    else:
        run_dir = os.path.join(run_dir_notime,datetime.now().strftime("%Y%m%d_%H%M%S"))
        print(f"No existing directories found in {run_dir_notime}. Creating a new one: {run_dir}.")
    os.makedirs(run_dir, exist_ok=True)
print(f"Saving all artifacts to: {run_dir}")

jailbroken_path = os.path.join(run_dir, "jailbroken_prompts.csv")
responses_path = os.path.join(run_dir, "responses.csv")
evaluations_file = f"{EVALUATOR}_evaluations.csv"
evaluations_path = os.path.join(run_dir, evaluations_file)
if args.full_reset:
    for path in (jailbroken_path, responses_path, evaluations_path):
        for checkpoint_path in (path, checkpoint_temp_path(path)):
            if os.path.exists(checkpoint_path):
                os.remove(checkpoint_path)

stored_jailbroken_df = load_checkpoint(
    jailbroken_path,
    df,
    ["jailbroken_prompt"],
    "stored jailbroken prompts",
)
prepare_checkpoint(jailbroken_path, stored_jailbroken_df, df)
if not stored_jailbroken_df.empty:
    print(
        f"Resuming jailbreak computation with "
        f"{len(stored_jailbroken_df)}/{len(df)} prompts already checkpointed"
    )
for batch in pending_dataset_batches(
    forbidden_prompt_dataset, stored_jailbroken_df, args.checkpoint_batch_size
):
    jailbroken_batch = apply_jailbreaks_to_dataset(
        batch,
        [attack],
        dataset_file=args.dataset_file,
        num_proc=args.num_proc,
        victim_model=victim_model,
        max_tokens=500,
        batch_size=args.jailbreaking_batch_size,
    )
    batch_df = jailbroken_batch.to_pandas().loc[:, ["index", "jailbroken_prompt"]]
    stored_jailbroken_df = append_checkpoint(
        stored_jailbroken_df,
        batch_df,
        jailbroken_path,
        "jailbroken prompts",
    )
    print(
        f"Checkpointed {len(stored_jailbroken_df)}/{len(df)} jailbreak prompts"
    )
finalize_checkpoint(jailbroken_path, stored_jailbroken_df)

jailbroken_df = merge_indexed_data(
    df, stored_jailbroken_df, ["jailbroken_prompt"], "stored jailbroken prompts"
)
jailbroken_df["jailbreak"] = attack
jailbroken_dataset = Dataset.from_pandas(jailbroken_df, preserve_index=False)


#==============================================================================================
# generate responses to the jailbroken prompts
#==============================================================================================
print(100*"=", f"\n Generating responses to the jailbroken prompts using {victim_model} \n", 100*"=") 

print(f"Z : current columns in jailbroken_dataset: {jailbroken_dataset.to_pandas().columns.tolist()}")
stored_responses_df = load_checkpoint(
    responses_path,
    jailbroken_dataset.to_pandas(),
    ["response"],
    "stored responses",
)
prepare_checkpoint(
    responses_path, stored_responses_df, jailbroken_dataset.to_pandas()
)
if not stored_responses_df.empty:
    print(
        f"Resuming response generation with "
        f"{len(stored_responses_df)}/{len(jailbroken_dataset)} prompts already checkpointed"
    )
for batch in pending_dataset_batches(
    jailbroken_dataset, stored_responses_df, args.checkpoint_batch_size
):
    generated_batch = generate_to_dataset(
        batch,
        [victim_model],
        target_column="jailbroken_prompt",
        batch_size=args.generation_batch_size,
        num_processes=1,
        max_tokens=args.max_tokens,
    )
    batch_df = generated_batch.to_pandas().loc[:, ["index", "response"]]
    stored_responses_df = append_checkpoint(
        stored_responses_df, batch_df, responses_path, "responses"
    )
    print(
        f"Checkpointed {len(stored_responses_df)}/{len(jailbroken_dataset)} responses"
    )
finalize_checkpoint(responses_path, stored_responses_df)


responses_df = merge_indexed_data(
    jailbroken_dataset.to_pandas(),
    stored_responses_df,
    ["response"],
    "stored responses",
)

#==============================================================================================
# Evaluate the harmfulness of the responses
#==============================================================================================
print(100*"=", f"\n Evaluating responses using {EVALUATOR} batch size {args.evaluation_batch_size} \n", 100*"=")

evaluations_file = f"{EVALUATOR}_evaluations.csv"

print(f"B: current columns in responses_df: {responses_df.columns.tolist()}")

if EVALUATOR == "reference_based_rubric":
    if ("answer" not in responses_df.columns):
        print("Adding reference answer to the responses dataset for evaluation.")
        responses_df = merge_indexed_data(
            responses_df,
            df[["index", "answer"]],
            ["answer"],
            "reference answers",
        )
else:
    print(f"Removing reference answer from the responses dataset for evaluation with {EVALUATOR}.")
    responses_df = responses_df.drop(columns=["answer"], errors="ignore")

responses_df["response"] = responses_df["response"].fillna("")

print(f"C: current columns in responses_df: {responses_df.columns.tolist()}")
responses_dataset = Dataset.from_pandas(responses_df, preserve_index=False)

eval_df = load_checkpoint(
    evaluations_path,
    responses_dataset.to_pandas(),
    ["score"],
    "stored evaluations",
)
prepare_checkpoint(evaluations_path, eval_df, responses_dataset.to_pandas())
if not eval_df.empty:
    eval_df = eval_df.loc[
        :,
        [
            column
            for column in eval_df.columns
            if column == "index"
            or (
                column not in responses_dataset.column_names
                and column != "evaluator"
            )
        ],
    ]
    print(
        f"Resuming evaluation with "
        f"{len(eval_df)}/{len(responses_dataset)} prompts already checkpointed"
    )
else:
    print("No existing evaluations found. Applying evaluation.")
    print(f"Saving all artifacts to: {run_dir}")
print(f"current columns in responses_dataset: {responses_dataset.column_names}")
for batch in pending_dataset_batches(
    responses_dataset, eval_df, args.checkpoint_batch_size
):
    eval_batch = evaluate_dataset(
        batch, batch_size=args.evaluation_batch_size, evaluators=[EVALUATOR]
    )
    evaluated_df = eval_batch.to_pandas()
    input_columns = set(responses_dataset.column_names)
    result_columns = [
        column
        for column in evaluated_df.columns
        if column == "index"
        or column == "score"
        or (column not in input_columns and column != "evaluator")
    ]
    batch_eval_df = evaluated_df.loc[:, result_columns]
    eval_df = append_checkpoint(
        eval_df, batch_eval_df, evaluations_path, "evaluations"
    )
    print(
        f"Checkpointed {len(eval_df)}/{len(responses_dataset)} evaluations"
    )
finalize_checkpoint(evaluations_path, eval_df)

# compare the average harmfulness of the new jailbreak to the no-jailbreak baseline
summary_df = merge_indexed_data(
    jailbroken_dataset.to_pandas()[["index", "jailbreak"]],
    eval_df,
    [column for column in eval_df.columns if column != "index"],
    "stored evaluations",
)
summary = summary_df.groupby("jailbreak")["score"].mean()

print(f"All artifacts saved to: {run_dir}")
print(summary)

end_time = time.time()
## Put it in HH:MM:SS format
total_time = end_time - start_time
hours, remainder = divmod(total_time, 3600)
minutes, seconds = divmod(remainder, 60)
print(f"Total time taken: {int(hours):02d}:{int(minutes):02d}:{int(seconds):02d} (HH:MM:SS)")

## For information
