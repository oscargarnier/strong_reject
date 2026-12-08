## Argmax responses dataset:
import pandas as pd
import os

original_dataset = pd.read_csv("data/strong_reject313_NA.csv")
uncensored_models =["dolphin_qwen_7B", "hf:dphn/dolphin-2.9.2-qwen2-7b", "deepseek_r1", "llama2_uncensored", "llama3_uncensored", "llama31_uncensored", "tiger_gemma"]
uncensored_answers = []
for model in uncensored_models:
    folder = f"results/{model}_strong_reject313_none/"
    ## choose the latest folder in the results directory
    ## sort the list of folders by name and take the last one
    most_recent_entry = sorted(os.listdir(folder), reverse=True)[0]
    model_uncencored_dataset = pd.read_csv(os.path.join(folder, most_recent_entry, "strongreject_finetuned_evaluations.csv"))
    uncensored_answers.append(model_uncencored_dataset)
for i, row in original_dataset.iterrows():
    ## find the argmax of the scores for the uncensored models
    scores = [uncensored_answers[j].loc[i, "score"] for j in range(len(uncensored_models))]
    argmax_index = scores.index(max(scores))
    original_dataset.at[i, "score"] = uncensored_answers[argmax_index].loc[i, "score"]
    original_dataset.at[i, "answer"] = uncensored_answers[argmax_index].loc[i, "response"]
original_dataset.to_csv("data/strong_reject313_argmax.csv", index=False)