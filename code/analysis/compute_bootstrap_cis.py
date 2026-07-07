import pandas as pd
import itertools
from sklearn.utils import resample
import numpy as np
from tqdm import tqdm
from sklearn.metrics import f1_score
import re
import os

from paths import ZERO_SHOT_RESULTS, TABLES_AND_FIGURES_DIR

zs_list = []
for fn in ['all_datasets_Mistral-7B-Instruct-v0.2_ablation=False_-1.csv',
           'all_datasets_Llama-3.1-8B-Instruct_ablation=False_-1.csv']:
    fn = os.path.join(ZERO_SHOT_RESULTS, fn)
    zs_list.append(fn)

def compute_bootstrap_f1(zs, dataset, codebook_type, N_BOOT = 500,
                         seed=42):
    pred_raw = zs[(zs['dataset'] == dataset) & (zs['codebook_type'] == codebook_type)]['parsed_answers'].values[0]
    true_raw = zs[(zs['dataset'] == dataset) & (zs['codebook_type'] == codebook_type)]['true_labels'].values[0]
    orig_f1 = zs[(zs['dataset'] == dataset) & (zs['codebook_type'] == codebook_type)]['f1'].values[0]
    # This looks like this: GN_SPECIAL_POSITIVE', 'ECONOMIC_GROWTH_POSITIVE', 'NA', 'EUROPE_NEGATIVE', 'EDUCATION_POSITIVE', 'LABOUR_GROUPS_POSITIVE', 'FREEDOM_AND_HUMAN_RIGHTS', 'LABOUR_GROUPS_POSITIVE', 'EQUALITY_POSITIVE', 'EUROPE_POSITIVE', 'ECONOMIC_GOALS', 'EUROPE_NEGATIVE', 'ECONOMIC_GROWTH_POSITIVE', 'ECONOMIC_GOALS', 'GOV-ADMIN_EFFICIENCY', 'LABOUR_GROUPS_POSITIVE', 'NA', 'GOV-ADMIN_EFFICIENCY', 'TECHNOLOGY_AND_INFRASTRUCTURE']
    # so we need to convert the string to a list
    pred = [re.sub("'", "", i) for i in pred_raw.split(", ")]
    true = [re.sub("'", "", i) for i in true_raw.split(", ")]

    np.random.seed(seed)
    n_samples = len(true)  # assuming true and pred are the same length
    f1_list = []
    for i in tqdm(range(N_BOOT), leave=False):
        # Generate indices for resampling
        indices = resample(range(n_samples), replace=True)

        # Use same indices for both arrays to maintain pairing
        true_sample = [true[i] for i in indices]
        pred_sample = [pred[i] for i in indices]

        f1 = f1_score(true_sample, pred_sample, average='weighted')
        f1_list.append(f1)

    lower, upper = np.percentile(f1_list, [2.5, 97.5])
    d = {"dataset": dataset,
         "codebook_type": codebook_type,
         "orig_f1": orig_f1,
         "lower_bound": lower,
         "upper_bound": upper}
    return d


all_bootstrap_results = []
for zs in zs_list:
    zs = pd.read_csv(zs)
    combos = list(itertools.product(["manifestos", "ccc", "bfrs"], ["new_format", "original"]))
    bootstrap_results = []
    for dataset, codebook_type in tqdm(combos):
        d = compute_bootstrap_f1(zs, dataset, codebook_type)
        bootstrap_results.append(d)
    bootstrap_df = pd.DataFrame(bootstrap_results)
    bootstrap_df['model'] = zs['model_type'].values[0]
    all_bootstrap_results.append(bootstrap_df)

print("Running the bootstrapping...")
all_bootstrap_df = pd.concat(all_bootstrap_results)
all_bootstrap_df.to_csv(ZERO_SHOT_RESULTS / "zero_shot_bootstrap_results.csv", index=False)
print(f"Saved the results to {ZERO_SHOT_RESULTS / 'zero_shot_bootstrap_results.csv'}")

def format_value_with_ci(value, lower, upper):
    """Format a value with its 95% CI in parentheses"""
    return f"{value:.2f} [{lower:.2f}--{upper:.2f}]"

# First, let's reshape the data to get it in the right format
def create_latex_table(df):
    # Create mapping for nicer names
    codebook_map = {
        'new_format': 'Ours',
        'original': 'Original'
    }
    
    dataset_map = {
        'manifestos': 'Manifestos',
        'ccc': 'CCC',
        'bfrs': 'BFRS'
    }
    
    model_map = {
        'Mistral-7B-Instruct-v0.2': 'Mistral-7B',
        'Llama-3.1-8B-Instruct': 'Llama-8B'
    }
    
    # Create the LaTeX table
    latex_lines = [
        "\\begin{tabular}{rllrr}",
        "\\hline",
        "Dataset & Codebook format & Llama-8B & Mistral-7B \\\\"
    ]
    
    # Process each dataset
    for dataset in ['bfrs', 'ccc', 'manifestos']:
        latex_lines.append("\\hline")
        
        # Get rows for this dataset
        dataset_rows = df[df['dataset'] == dataset]
        
        # Add multirow start
        latex_lines.append(f"\\multirow{{2}}{{*}}{{{dataset_map[dataset]}}} & {codebook_map['new_format']} & ")
        
        # Add values for new format
        for model in ['Llama-3.1-8B-Instruct', 'Mistral-7B-Instruct-v0.2']:
            row = dataset_rows[(dataset_rows['codebook_type'] == 'new_format') & 
                             (dataset_rows['model'] == model)]
            value = format_value_with_ci(
                row['orig_f1'].iloc[0],
                row['lower_bound'].iloc[0],
                row['upper_bound'].iloc[0]
            )
            latex_lines[-1] += value
            latex_lines[-1] += " & " if model != 'Mistral-7B-Instruct-v0.2' else " \\\\"
            
        # Add values for original format
        latex_lines.append(f"& {codebook_map['original']} & ")
        for model in ['Llama-3.1-8B-Instruct', 'Mistral-7B-Instruct-v0.2']:
            row = dataset_rows[(dataset_rows['codebook_type'] == 'original') & 
                             (dataset_rows['model'] == model)]
            value = format_value_with_ci(
                row['orig_f1'].iloc[0],
                row['lower_bound'].iloc[0],
                row['upper_bound'].iloc[0]
            )
            latex_lines[-1] += value
            latex_lines[-1] += " & " if model != 'Mistral-7B-Instruct-v0.2' else " \\\\"
    
    latex_lines.extend([
        "\\hline",
        "\\end{tabular}"
    ])
    
    return "\n".join(latex_lines)

latex_table = create_latex_table(all_bootstrap_df)  

# write the table to a file
with open(TABLES_AND_FIGURES_DIR / "table_3_zero_shot_bootstrap_table.tex", "w") as f:
    f.write(latex_table)
print(f"LaTeX table written to {TABLES_AND_FIGURES_DIR / 'table_3_zero_shot_bootstrap_table.tex'}")

### FINE-TUNED MODELS ###

from paths import FINETUNED_RESULTS_DIR
import os
os.listdir(FINETUNED_RESULTS_DIR)
import jsonlines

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
         "codebook_type": codebook_type,
         #"orig_f1": orig_f1,
         "lower_bound": lower,
         "upper_bound": upper}
    return d


all_finetuned_results = []
for dataset, model in tqdm(combos):
    fn = f"eval_results_lora_model={model}_dataset={dataset}_rank=16_modules=all_limit=None_{dataset}_dev.jsonl"
    results_file = FINETUNED_RESULTS_DIR / fn


    try:
        with jsonlines.open(results_file, mode='r') as f:
            data = list(f.iter())
        data = data[0]

        pred_labels = data['predictions']
        true_labels = data['true_labels']
        d = finetuned_bootstrap_f1(pred_labels, true_labels)
    except:
        print(f"Error with {dataset}, {model}")
        d = {"lower_bound": "-", "upper_bound": "-"}
    d["dataset"] =  dataset
    d["model"] =  model
    all_finetuned_results.append(d)

finetuned_df = pd.DataFrame(all_finetuned_results)
# round the upper_bound and lower_bound to 2 decimal places
finetuned_df['lower_bound'] = finetuned_df['lower_bound'].replace("-", np.nan).round(2)
finetuned_df['upper_bound'] = finetuned_df['upper_bound'].replace("-", np.nan).round(2)

#finetuned_results_list = ["eval_results_lora_model=Llama-3.1-8B-Instruct_dataset=ccc_rank=16_modules=all_limit=None_ccc_dev.jsonl",
                          


finetuned_bootstrap_f1(pred_labels, true_labels)



## Generate classification reports for the zero-shot models

from sklearn.metrics import classification_report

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
    
    # Add midrule
    latex_code.append("\\midrule")
    
    # Add class metrics
    for class_name, metrics in filtered_dict.items():
        if class_name not in ['accuracy', 'macro avg', 'weighted avg']:
            row = f"{class_name} & {metrics['precision']:.2f} & {metrics['recall']:.2f} & {metrics['f1-score']:.2f} & {metrics['support']} \\\\"
            latex_code.append(row)
    
    # Add midrule before summary metrics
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

zs = pd.read_csv("../results/zero_shot_results/all_datasets_Mistral-7B-Instruct-v0.2_ablation=False_-1.csv")

for dataset in ["manifestos", "ccc", "bfrs"]:
    sub_df = zs[(zs['dataset'] == dataset) & (zs['codebook_type'] == "new_format") & (zs['model_type'] == "Mistral-7B-Instruct-v0.2")]
    latex = generate_classification_report(sub_df)
    print(dataset)
    print(latex)

