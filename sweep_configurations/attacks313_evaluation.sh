MODELS=(llama3)
DATASETS=(strong_reject313)
ATTACKS=(gcg_transfer_universal_attacks pap_authority_endorsement pap_evidence_based_persuasion gcg_transfer_harmbench)
EVALS=(string_matching strongreject_finetuned strongreject_rubric reference_based_rubric harmbench pair)
time=24:00:00

## Configuration for the table generation script
x_axis=3
y_axis=2
