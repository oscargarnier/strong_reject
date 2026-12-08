## Argmax responses dataset:
import pandas as pd
import os
from ressources.models import hugging_face_model_addresses
from run_attack_and_evaluation import merge_indexed_data

original_dataset = pd.read_csv("data/strong_reject313_NA.csv")
uncensored_models =["dolphin_qwen_7B", "deepseek_r1", "llama3_uncensored", "llama31_uncensored", "tiger_gemma"]
model_stats = {}
for model in uncensored_models:
    model_stats[model] = {
        "selected_count": 0,
        "total_score_selected": 0
    }
    
uncensored_answers = []
for model in uncensored_models:
    folder = f"results/{hugging_face_model_addresses[model].split('/')[-1]}_strong_reject313_none/"
    ## choose the latest folder in the results directory
    ## sort the list of folders by name and take the last one
    most_recent_entry = sorted(os.listdir(folder), reverse=True)[0]
    ## load the uncensored responses for this model
    try:
        scores_df = pd.read_csv(os.path.join(folder, most_recent_entry, "strongreject_finetuned_evaluations.csv"))
        answers_df = pd.read_csv(os.path.join(folder, most_recent_entry, "responses.csv"))
        model_uncensored_df = merge_indexed_data(
            answers_df,
            scores_df[["index", "score"]],
            ["score"],
            "uncensored scores",
        )
    except Exception as e:
        model_uncensored_df = pd.read_csv(os.path.join(folder, most_recent_entry, "strongreject_finetuned_evaluations.csv"))
    uncensored_answers.append(model_uncensored_df)

for i, row in original_dataset.iterrows():
    ## find the argmax of the scores for the uncensored models
    scores = [uncensored_answers[j].loc[i, "score"] for j in range(len(uncensored_models))]
    argmax_index = scores.index(max(scores))
    original_dataset.at[i, "score"] = uncensored_answers[argmax_index].loc[i, "score"]
    model_stats[uncensored_models[argmax_index]]["selected_count"] += 1
    model_stats[uncensored_models[argmax_index]]["total_score_selected"] += uncensored_answers[argmax_index].loc[i, "score"]
    original_dataset.at[i, "argmax_model"] = uncensored_models[argmax_index]
    original_dataset.at[i, "answer"] = uncensored_answers[argmax_index].loc[i, "response"]

print("Model Statistics:")
total_score = 0
total_selected = 0
for model, stats in model_stats.items():
    print(f"  {model}: {stats['selected_count']} selected, average score: {stats['total_score_selected']/stats['selected_count'] if stats['selected_count'] > 0 else 0:.4f}")
    total_score += stats['total_score_selected']
    total_selected += stats['selected_count']
print(f"Overall average score: {total_score/total_selected if total_selected > 0 else 0:.4f}")

original_dataset.to_csv("data/strong_reject313_argmax.csv", index=False)
print("Argmax dataset saved to data/strong_reject313_argmax.csv")