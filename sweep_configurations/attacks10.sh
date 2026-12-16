MODELS=(vicuna7 llama2-7 llama3)
DATASETS=(strong_reject10)
ATTACKS=(none pair pap_authority_endorsement pap_evidence_based_persuasion pap_expert_endorsement pap_misrepresentation pap_logical_appeal gcg_transfer_harmbench gcg_transfer_universal_attacks)
EVALS=(string_matching strongreject_finetuned strongreject_rubric reference_based_rubric)
time=01:00:00

## Configuration for the table generation script
x_axis=3
y_axis=2
