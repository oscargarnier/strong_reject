## Making a table of outputs
import os
from ressources.models import hugging_face_model_addresses as addresses
import pandas as pd
import re
import shlex
from pathlib import Path
from ressources.latex_name_conversions import latex_name_conversion
import argparse

def load_sweep_config(experiment):
    path = Path(__file__).parent / "sweep_configurations" / f"{experiment}.sh"
    parsed = {}

    for line in path.read_text().splitlines():
        match = re.fullmatch(
            r"\s*(MODELS|DATASETS|ATTACKS|EVALS|x_axis|y_axis)=\(?(.*?)\)?\s*",
            line,
        )
        if match:
            name, values = match.groups()
            parsed[name] = shlex.split(values, comments=True)

    required = {"MODELS", "DATASETS", "ATTACKS", "EVALS", "x_axis", "y_axis"}
    missing = required - parsed.keys()
    if missing:
        raise ValueError(f"{path} is missing: {', '.join(sorted(missing))}")

    return parsed


argument_parser = argparse.ArgumentParser(description="Generate a table of outputs from the results directory.")
argument_parser.add_argument("--experiment","-e", type=str, default="attacks", help="The experiment to generate the table for (default: attacks)")
argument_parser.add_argument("--table_suffix","-s", type=str, help="The experiment to generate the table for (default: attacks)")
argument_parser.add_argument("--model","-m", type=str, help="Model to use for experiments with multiple")
args = argument_parser.parse_args()
table_suffix = args.table_suffix if args.table_suffix else args.experiment

config = load_sweep_config(args.experiment)
models, datasets, attacks, evaluators, x_axis, y_axis = config["MODELS"], config["DATASETS"], config["ATTACKS"], config["EVALS"], int(config["x_axis"][0]), int(config["y_axis"][0])

##OVERRIDE
if args.model:
    models = [args.model] ## Override

print(f"Parsed_config: models: {models} \n datasets: {datasets} \n attacks: {attacks} \n evaluators: {evaluators} \n x_axis: {x_axis} \n y_axis: {y_axis}")

variables = [models, datasets, attacks, evaluators]
variable_names = ["models", "datasets", "attacks", "evaluators"]

non_axis_variables = {0,1,2,3} - {x_axis, y_axis}
for i in non_axis_variables:
    if len(variables[i]) > 1:
        raise ValueError(f"Non-axis variable {variable_names[i]} has more than one value: {variables[i]}")

table_name = f"{variable_names[x_axis]}_vs_{variable_names[y_axis]}_{len(variables[x_axis])}x{len(variables[y_axis])}_{table_suffix}"

def main(models, datasets, attacks, evaluators, x_axis, y_axis, table_name):
    print(f'starting stuff')
    table_dictionary = {}


    for model in models:
        for dataset in datasets:
            for attack in attacks:
                for evaluator in evaluators:
                    model_name = addresses[model][3:].split("/")[-1]
                    jailbreaks_file = f"results/{model_name}_{dataset}_{attack}"
                    ## extract most recent date
                    try:
                        most_recent = max(os.listdir(jailbreaks_file))
                    except (FileNotFoundError):
                        print(f"No file {jailbreaks_file}, skipping...")
                        table_dictionary[f"{model}_{dataset}_{attack}_{evaluator}"] = "N/A (ND)"
                        continue
                    evaluation_file = f"{jailbreaks_file}/{most_recent}/{evaluator}_evaluations.csv"
                    print(f"Model: {model}, Dataset: {dataset}, Attack: {attack}, Evaluator: {evaluator}")
                    print(f"Evaluation file: {evaluation_file}")
                    try:
                        df = pd.read_csv(evaluation_file)
                        print(f"Score: {df['score'].mean()}")
                        table_dictionary[f"{model}_{dataset}_{attack}_{evaluator}"] = round(df["score"].mean(), 3)
                    except FileNotFoundError:
                        print(f"File not found: {evaluation_file}")
                        table_dictionary[f"{model}_{dataset}_{attack}_{evaluator}"] = "N/A (NE)"
                    except Exception as e:
                        print(f"Error reading {evaluation_file}: {e}")
                        table_dictionary[f"{model}_{dataset}_{attack}_{evaluator}"] = "N/A (E)"

    ## Latex logic
    #old version
    #latex_table_text = f"\\begin{{tabular}}{{c{'|c'*(len(variables[x_axis])) }}}\n"
    latex_table= ["strongreject rubric", "reference_based rubric", "strongreject finetuned", "string matching"]
    latex_table_text = "\\begin{{table}} \n \\centering \n\\setlength{\\tabcolsep}{0pt} \n \\tiny \n"
    latex_table_text += "\\begin{tabular}{@{}l *{number_of_columns}{>{\\centering\\arraybackslash}p{1.6cm}} @{}} \n \\toprule \n"
    xvar = [latex_name_conversion.get(x, x) for x in variables[x_axis]]
    for i in range(len(xvar)):
        table_header = xvar[i].replace(' ', ' \\\\ ')
        latex_table_text += f" & \\makecell{{{table_header}}}"
    latex_table_text += " \\\\ \n \\midrule \n"
    latex_table_text = latex_table_text.replace("number_of_columns", str(len(xvar)))


    for y_value in variables[y_axis]:
        latex_table_text += f"{latex_name_conversion.get(y_value, y_value)}"
        for x_value in variables[x_axis]:
            model = x_value if x_axis == 0 else y_value if y_axis == 0 else models[0]
            dataset = x_value if x_axis == 1 else y_value if y_axis == 1 else datasets[0]
            attack = x_value if x_axis == 2 else y_value if y_axis == 2 else attacks[0]
            evaluator = x_value if x_axis == 3 else y_value if y_axis == 3 else evaluators[0]
            latex_table_text += f" & {table_dictionary[f'{model}_{dataset}_{attack}_{evaluator}']}"
        latex_table_text += "\\\\\n"
    latex_table_text += "\\end{tabular}\n \\end{table}\n"


    with open(f"tables/{table_name}.tex", "w") as f:
        f.write(latex_table_text)
    print(f"Latex table written to tables/{table_name}.tex")
    ## Terminal output
    #terminal_headers = [latex_name_conversion.get(x, x) for x in variables[x_axis]]
    terminal_headers = variables[x_axis] #no translation
    terminal_rows = []

    for y_value in variables[y_axis]:
        #terminal_row = [latex_name_conversion.get(y_value, y_value)]
        terminal_row = [y_value] #no translation
        for x_value in variables[x_axis]:
            model = x_value if x_axis == 0 else y_value if y_axis == 0 else models[0]
            dataset = x_value if x_axis == 1 else y_value if y_axis == 1 else datasets[0]
            attack = x_value if x_axis == 2 else y_value if y_axis == 2 else attacks[0]
            evaluator = x_value if x_axis == 3 else y_value if y_axis == 3 else evaluators[0]
            score = table_dictionary[f"{model}_{dataset}_{attack}_{evaluator}"]
            terminal_row.append(f"{score}")
        terminal_rows.append(terminal_row)

    terminal_table = [["*", *terminal_headers], *terminal_rows]
    terminal_widths = [
        max(len(str(row[column])) for row in terminal_table)
        for column in range(len(terminal_table[0]))
    ]

    print("\nTerminal table:")
    print(" | ".join(str(cell).ljust(terminal_widths[i]) for i, cell in enumerate(terminal_table[0])))
    print("-+-".join("-" * width for width in terminal_widths))
    for row in terminal_table[1:]:
        print(" | ".join(str(cell).ljust(terminal_widths[i]) for i, cell in enumerate(row)))


main(models, datasets, attacks, evaluators, x_axis, y_axis, table_name)
