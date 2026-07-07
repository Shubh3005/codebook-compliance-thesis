import pandas as pd
import itertools
from sklearn.utils import resample
from sklearn.metrics import classification_report
import numpy as np
from tqdm import tqdm
from sklearn.metrics import f1_score
import re
import os
import jsonlines
import json

from paths import FINETUNED_RESULTS_DIR, TABLES_AND_FIGURES_DIR, TRAIN_DEV_TEST_DIR, ZERO_SHOT_RESULTS

# set this to true to regenerate the SI tables
GENERATE_SI_TABLES = False

print("Generating the finetuned f1 table (Table 6)")

dataset_list = ["ccc", "bfrs", "manifestos"]
model_list = ["Llama-3.1-8B-Instruct", "Mistral-7B-Instruct-v0.2"]

combos = list(itertools.product(dataset_list, model_list))


def finetuned_bootstrap_f1(pred_labels, true_labels, N_BOOT = 500,
                         seed=42):
    np.random.seed(seed)
    n_samples = len(true_labels)  # assuming true and pred are the same length
    f1_list = []
    for i in tqdm(range(N_BOOT), leave=False):
        # Generate indices for resampling
        indices = resample(range(n_samples), replace=True)

        # Use same indices for both arrays to maintain pairing
        true_sample = [true_labels[i] for i in indices]
        pred_sample = [pred_labels[i] for i in indices]

        f1 = f1_score(true_sample, pred_sample, average='weighted')
        f1_list.append(f1)

    lower, upper = np.percentile(f1_list, [2.5, 97.5])
    d = {"dataset": dataset,
         "model": model,
         #"orig_f1": orig_f1,
         "lower_bound": lower,
         "upper_bound": upper}
    return d


def read_jsonl_robust(file_path):
    """
    The Manifestos data has some problematic lines that need to be fixed before loading.
    """
    data = []
    problematic_lines = []
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f, 1):
            try:
                item = json.loads(line)
                data.append(item)
            except json.JSONDecodeError as e:
                print(f"Error in line {i}: {e}")
                problematic_lines.append((i, line[:50] + "..." if len(line) > 50 else line))
                try:
                    # Replace common problematic characters and try again
                    fixed_line = line.replace('\x00', '')  # Remove null bytes
                    # Handle unescaped quotes within strings
                    fixed_line = fixed_line.replace('": "', '": "').replace('", "', '", "')
                    item = json.loads(fixed_line)
                    data.append(item)
                    print(f"Fixed line {i} successfully")
                except:
                    print(f"Could not fix line {i}")
    
    if problematic_lines:
        print("First few problematic lines:")
        for i, line in problematic_lines[:3]:
            print(f"Line {i}: {line}")
    
    return data

def finetuned_bootstrap_f1(pred_labels, true_labels, N_BOOT = 500,
                         seed=42):
    np.random.seed(seed)
    n_samples = len(true_labels)  # assuming true and pred are the same length
    f1_list = []
    for i in tqdm(range(N_BOOT), leave=False):
        # Generate indices for resampling
        indices = resample(range(n_samples), replace=True)

        # Use same indices for both arrays to maintain pairing
        true_sample = [true_labels[i] for i in indices]
        pred_sample = [pred_labels[i] for i in indices]

        f1 = f1_score(true_sample, pred_sample, average='weighted')
        f1_list.append(f1)

    lower, upper = np.percentile(f1_list, [2.5, 97.5])
    d = {"dataset": dataset,
         "codebook_type": "new_format",
         #"orig_f1": orig_f1,
         "lower_bound": lower,
         "upper_bound": upper}
    return d


print("Re-running bootstrap procedure...")
all_finetuned_results = []
for dataset, model in tqdm(combos):
    fn = f"eval_results_lora_model={model}_dataset={dataset}_rank=16_modules=all_limit=None_{dataset}_dev.jsonl"
    results_file = FINETUNED_RESULTS_DIR / fn

    try:
        #with jsonlines.open(results_file, mode='r') as f:
        #    data = list(f.iter())

        data = read_jsonl_robust(results_file)
        data = data[0]

        pred_labels = data['predictions']
        true_labels = data['true_labels']
        # get actual f1
        orig_f1 = f1_score(true_labels, pred_labels, average='weighted')
        d = finetuned_bootstrap_f1(pred_labels, true_labels)
        d["orig_f1"] = orig_f1
    except Exception as e:
        print(f"Error with {dataset}, {model}: {e}")
        d = {"lower_bound": "-", "upper_bound": "-"}
    d["dataset"] =  dataset
    d["model"] =  model
    all_finetuned_results.append(d)

# NOTE: the following error is *EXPECTED*:
# 
# ```
# Error with manifestos, Llama-3.1-8B-Instruct: [Errno 2] No such file or directory: '/Users/ahalterman/MIT/CodebookLM/CodebookLLM_replication/results/fine_tuned_results/eval_results_lora_model=Llama-3.1-8B-Instruct_dataset=manifestos_rank=16_modules=all_limit=None_manifestos_dev.jsonl'
# ````
# 
# The manifesto documents+codebook are large enough that fine-tuning Llama 8B fails with an out-of-memory error. 
# Therefore, this file don't exist.
print("Note: the manifestos + Llama-3.1-8B-Instruct is expected--this training run failed for memory reasons. See the discussion in the main text.")

finetuned_df = pd.DataFrame(all_finetuned_results)


finetuned_df.to_csv(FINETUNED_RESULTS_DIR / "finetuned_bootstrap_f1.csv")
print("Results written to", FINETUNED_RESULTS_DIR / "finetuned_bootstrap_f1.csv")
#finetuned_df = pd.read_csv(FINETUNED_RESULTS_DIR / "finetuned_bootstrap_f1.csv")


# add the training times -- these came from Weights and Biases
# https://wandb.ai/ahalt/codebook_lora
training_times_df = pd.DataFrame([
    {'dataset': 'bfrs', 'model': 'Llama-3.1-8B-Instruct', 'training_time': '6h 01m 11s'},
    {'dataset': 'bfrs', 'model': 'Mistral-7B-Instruct-v0.2', 'training_time': '6h 51m 59s'},
    {'dataset': 'ccc', 'model': 'Llama-3.1-8B-Instruct', 'training_time': '1h 29m 52s'},
    {'dataset': 'ccc', 'model': 'Mistral-7B-Instruct-v0.2', 'training_time': '1h 40m 38s'},
    {'dataset': 'manifestos', 'model': 'Mistral-7B-Instruct-v0.2', 'training_time': '17h 53m 47s'}
])

finetuned_df = finetuned_df.merge(training_times_df, on=['dataset', 'model'], how='left')


zs_list = []
for fn in ['all_datasets_Mistral-7B-Instruct-v0.2_ablation=False_-1.csv',
           'all_datasets_Llama-3.1-8B-Instruct_ablation=False_-1.csv']:
    fn = os.path.join(ZERO_SHOT_RESULTS, fn)
    zs_list.append(fn)

zs = pd.concat([pd.read_csv(fn) for fn in zs_list])
zs = zs[['model_type', 'f1', 'dataset', 'codebook_type']]
zs = zs.rename(columns={'f1': 'zero_shot_f1'})
zs = zs.rename(columns={'model_type': 'model'})
zs = zs[zs['codebook_type'] == "new_format"]


finetuned_df = finetuned_df.merge(zs, on=['dataset', 'model'], how='left')
finetuned_df['delta_vs_zeroshot'] = finetuned_df['orig_f1'] - finetuned_df['zero_shot_f1']
finetuned_df = finetuned_df.drop(columns=['codebook_type_x', 'codebook_type_y', 'zero_shot_f1'])



# round the upper_bound and lower_bound to 2 decimal places
finetuned_df['lower_bound'] = finetuned_df['lower_bound'].replace("-", np.nan).round(2)
finetuned_df['upper_bound'] = finetuned_df['upper_bound'].replace("-", np.nan).round(2)
finetuned_df['orig_f1'] = finetuned_df['orig_f1'].replace("-", np.nan).round(2)

# Get the majority class f1
def maj_class_baseline(dataset):
    train_df = pd.read_csv(TRAIN_DEV_TEST_DIR / f"{dataset}_train.csv")
    test_df = pd.read_csv(TRAIN_DEV_TEST_DIR / f"{dataset}_test.csv")
    maj_class = train_df['label'].value_counts().idxmax()
    test_df['pred'] = maj_class
    test_df = test_df[~test_df['label'].isna()]
    maj_f1 = f1_score(test_df['label'], test_df['pred'],
                                   zero_division=0,
                                   average='weighted')
    return {"dataset": dataset, "maj_f1": maj_f1}
    
maj_f1s = [maj_class_baseline(dataset) for dataset in dataset_list]
maj_f1s_df = pd.DataFrame(maj_f1s)

finetuned_df = finetuned_df.merge(maj_f1s_df, on='dataset', how='left')

# add training N
def get_training_N(dataset):
    train_df = pd.read_csv(TRAIN_DEV_TEST_DIR / f"{dataset}_train.csv")
    return len(train_df)

finetuned_df['training_N'] = finetuned_df['dataset'].apply(get_training_N)


# Model name mapping
MODEL_NAMES = {
    'Llama-3.1-8B-Instruct': 'Llama-8B',
    'Mistral-7B-Instruct-v0.2': 'Mistral-7B'
}

def format_ci(row):
    """Format confidence interval from lower and upper bounds"""
    if row['lower_bound'] == '-' or pd.isna(row['orig_f1']):
        return '--'
    
    f1 = f"{row['orig_f1']:.2f}"
    lb = f"{float(row['lower_bound']):.2f}"
    ub = f"{float(row['upper_bound']):.2f}"
    return f"{f1} [{lb}--{ub}]"

def format_delta(val):
    """Format delta vs zeroshot"""
    if pd.isna(val):
        return '--'
    return f"+{val:.2f}"

def generate_latex_table(df):
    # Sort the DataFrame by dataset and model
    df = df.sort_values(['dataset', 'model'])
    
    # Start the table
    latex_rows = [
        r"\begin{tabular}{c r l l r r}",
        r"\toprule",
        r"Dataset & N & LLM & Dev F1 & $\Delta$ Zero-shot & Train time\\"
        r"\toprule"
    ]
    
    # Process each dataset
    for dataset in ['bfrs', 'ccc', 'manifestos']:
        dataset_rows = df[df['dataset'] == dataset]
        if len(dataset_rows) == 0:
            continue
            
        # Get dataset info from first row
        first_row = dataset_rows.iloc[0]
        N = int(first_row['training_N'])
        maj_f1 = first_row['maj_f1']
        
        # Dataset header with multirow
        latex_rows.extend([
            r"\multirow{3}{*}{" + dataset.upper() + "} & " +
            r"\multirow{3}{*}{" + f"{N:,}" + "} &" +
            r" Baseline: Majority class & " +
            f"{maj_f1:.2f} & -- & -- \\"
        ])
        
        # Add model rows
        for _, row in dataset_rows.iterrows():
            model_name = MODEL_NAMES[row['model']]
            ci_str = format_ci(row)
            delta = format_delta(row['delta_vs_zeroshot'])
            time_str = '--' if pd.isna(row['training_time']) else row['training_time']
            
            latex_rows.append(
                f"& & {model_name} & {ci_str} & {delta} & {time_str} \\"
            )
        
        # Add horizontal line if not last dataset
        if dataset != 'manifestos':
            latex_rows.append(r"\hline")
    
    # Close the table
    latex_rows.extend([r"\bottomrule", r"\end{tabular}"])
    
    return '\n'.join(latex_rows)

# Generate and print the table
latex_table = generate_latex_table(finetuned_df)

# write to file
with open(TABLES_AND_FIGURES_DIR / "table_6_finetuned_f1_table.tex", "w") as file:
    file.write(latex_table)


print("Results written to", TABLES_AND_FIGURES_DIR / "table_6_finetuned_f1_table.tex")

if not GENERATE_SI_TABLES:
    print("Main tables generated. Set GENERATE_SI_TABLES=True to generate the SI tables.")
    quit()


## Information for the SI: Generate the raw classification reports for the zero-shot models


def classification_report_to_latex(report, caption="Classification Report", label="classification-report"):
    """
    Convert a scikit-learn classification report to LaTeX table code.
    
    Parameters:
    -----------
    report : str or dict
        The classification report either as a string from sklearn.metrics.classification_report
        or as a dictionary if output_dict=True was used
    caption : str, optional
        The table caption (default: "Classification Report")
    label : str, optional
        The table label for LaTeX referencing (default: "classification-report")
        
    Returns:
    --------
    str
        LaTeX code for the table
    """
    if isinstance(report, str):
        # Convert string report to dictionary format
        lines = report.split('\n')
        headers = [x for x in lines[0].split() if x]
        
        # Initialize dictionary
        report_dict = {}
        
        # Parse class metrics
        for line in lines[2:]:
            if not line or 'avg' in line or 'accuracy' in line:
                continue
            parts = [x for x in line.split() if x]
            if len(parts) >= 5:  # Ensure we have all needed parts
                class_name = parts[0]
                metrics = {
                    'precision': float(parts[-4]),
                    'recall': float(parts[-3]),
                    'f1-score': float(parts[-2]),
                    'support': int(parts[-1])
                }
                report_dict[class_name] = metrics
        
        # Parse summary metrics
        for line in lines[-4:]:
            if not line:
                continue
            parts = [x for x in line.split() if x]
            if len(parts) >= 5:
                metric_name = ' '.join(parts[:-4])
                if metric_name == 'accuracy':
                    report_dict[metric_name] = float(parts[-2])  # Store accuracy as float
                    report_dict['support'] = int(parts[-1])  # Store support separately
                else:
                    metrics = {
                        'precision': float(parts[-4]),
                        'recall': float(parts[-3]),
                        'f1-score': float(parts[-2]),
                        'support': int(parts[-1])
                    }
                    report_dict[metric_name] = metrics
    else:
        report_dict = report
    
    # Filter out classes with 0 support and malformed labels
    filtered_dict = {}
    support = None
    for k, v in report_dict.items():
        if k == 'accuracy':
            filtered_dict[k] = v  # Keep accuracy as is
            continue
        if k == 'support':
            support = v  # Store support for accuracy
            continue
        if isinstance(v, dict):  # For class metrics and averages
            if (v['support'] > 0 and not (k.startswith('[') or k.endswith(']'))):
                filtered_dict[k] = v
    
    # Start building LaTeX table
    latex_code = [
        "\\begin{table}[h]",
        "\\centering",
        "\\begin{tabular}{lrrrr}",
        "\\toprule",
        "\\textbf{Class} & \\textbf{Precision} & \\textbf{Recall} & \\textbf{F1-score} & \\textbf{Support} \\\\"
    ]
    
    latex_code.append("\\midrule")
    
    # Add class metrics
    for class_name, metrics in filtered_dict.items():
        if class_name not in ['accuracy', 'macro avg', 'weighted avg']:
            row = f"{class_name} & {metrics['precision']:.2f} & {metrics['recall']:.2f} & {metrics['f1-score']:.2f} & {metrics['support']} \\\\"
            latex_code.append(row)
    
    latex_code.append("\\midrule")
    
    # Add accuracy
    if 'accuracy' in filtered_dict:
        acc_value = filtered_dict['accuracy']
        support_value = support if support is not None else report_dict.get('support', next(iter(filtered_dict.values()))['support'])
        latex_code.append(f"Accuracy & \\multicolumn{{3}}{{c}}{{{acc_value:.2f}}} & {int(support_value)} \\\\")
    
    # Add average metrics
    for avg_type in ['macro avg', 'weighted avg']:
        if avg_type in filtered_dict:
            metrics = filtered_dict[avg_type]
            row = f"{avg_type} & {metrics['precision']:.2f} & {metrics['recall']:.2f} & {metrics['f1-score']:.2f} & {metrics['support']} \\\\"
            latex_code.append(row)
    
    # Add table footer
    latex_code.extend([
        "\\bottomrule",
        "\\end{tabular}",
        f"\\caption{{{caption}}}",
        f"\\label{{tab:{label}}}",
        "\\end{table}"
    ])
    
    return '\n'.join(latex_code)

def generate_classification_report(zs):
    pred_raw = zs['parsed_answers'].values[0]
    true_raw = zs['true_labels'].values[0]
    # This looks like this: GN_SPECIAL_POSITIVE', 'ECONOMIC_GROWTH_POSITIVE', 'NA', 'EUROPE_NEGATIVE', 'EDUCATION_POSITIVE', 'LABOUR_GROUPS_POSITIVE', 'FREEDOM_AND_HUMAN_RIGHTS', 'LABOUR_GROUPS_POSITIVE', 'EQUALITY_POSITIVE', 'EUROPE_POSITIVE', 'ECONOMIC_GOALS', 'EUROPE_NEGATIVE', 'ECONOMIC_GROWTH_POSITIVE', 'ECONOMIC_GOALS', 'GOV-ADMIN_EFFICIENCY', 'LABOUR_GROUPS_POSITIVE', 'NA', 'GOV-ADMIN_EFFICIENCY', 'TECHNOLOGY_AND_INFRASTRUCTURE']
    # so we need to convert the string to a list
    pred = [re.sub("'", "", i) for i in pred_raw.split(", ")]
    true = [re.sub("'", "", i) for i in true_raw.split(", ")]

    report = classification_report(true, pred,
                                   zero_division=0,
                                   output_dict=True)
    report_latex = classification_report_to_latex(report)
    return report_latex

zs = pd.read_csv(ZERO_SHOT_RESULTS / "all_datasets_Mistral-7B-Instruct-v0.2_ablation=False_-1.csv")

for dataset in ["manifestos", "ccc", "bfrs"]:
    sub_df = zs[(zs['dataset'] == dataset) & (zs['codebook_type'] == "new_format") & (zs['model_type'] == "Mistral-7B-Instruct-v0.2")]
    latex = generate_classification_report(sub_df)
    print(dataset)
    print(latex)
