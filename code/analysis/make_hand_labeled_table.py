import pandas as pd
from pathlib import Path

from paths import TABLES_AND_FIGURES_DIR, RESULTS_DIR

df = pd.read_csv(RESULTS_DIR / "manual_analysis" / "hand_labeled_bfrs.csv")

num_classes = len(df['label'].unique())
num_examples = len(df)

df['Hand Label'].value_counts() / len(df)


counts = df['Hand Label'].value_counts().sort_index() / len(df) 
counts = counts.round(2)
counts = dict(counts)
counts['num_classes'] = num_classes
counts['num_examples'] = num_examples
# {'0-LLM Correct': 0.38, '1-Gold standard wrong': 0.04, '2-Doc lacking context': 0.04, '3-LLM mistake (word knowledge/semantics/reasoning)': 0.5, '5-Other': 0.04, 'num_classes': 12, 'num_examples': 24}


# Function to process each file and extract statistics
def process_file(filename):
    df = pd.read_csv(RESULTS_DIR / "manual_analysis" / filename)
    
    num_classes = len(df['label'].unique())
    num_examples = len(df)
    
    # Calculate proportions and round to 2 decimal places
    counts = df['Hand Label'].value_counts().sort_index() / len(df)
    counts = counts.round(2)
    counts = dict(counts)
    
    # Add metadata
    counts['num_classes'] = num_classes
    counts['num_examples'] = num_examples
    
    return counts

# Process all three files
bfrs_counts = process_file("hand_labeled_bfrs.csv")
ccc_counts = process_file("hand_labeled_ccc.csv")
manifestos_counts = process_file("hand_labeled_manifestos.csv")
# Function to generate LaTeX table
def generate_latex_table(bfrs, ccc, manifestos):
    # Start of the table with escaped curly braces
    latex = r"""
\begin{{tabular}}{{l | r r r}}
\toprule
& BFRS & CCC & Manifestos \\
\toprule 

% Begin paste from code here 
Sample: Num.~Examples & {bfrs_examples} & {ccc_examples} & {manifestos_examples}\\
Sample: Num. of Unique Classes & {bfrs_classes} & {ccc_classes} & {manifestos_classes}\\
\hline
""".format(
        bfrs_examples=bfrs['num_examples'],
        ccc_examples=ccc['num_examples'],
        manifestos_examples=manifestos['num_examples'],
        bfrs_classes=bfrs['num_classes'],
        ccc_classes=ccc['num_classes'],
        manifestos_classes=manifestos['num_classes']
    )
    
    # Define the order of categories to ensure consistency
    # Use all possible categories from all three datasets
    all_categories = set()
    for dataset in [bfrs, ccc, manifestos]:
        for key in dataset.keys():
            if key not in ['num_classes', 'num_examples']:
                all_categories.add(key)
    
    # Sort categories to maintain the order
    categories = sorted(all_categories)
    
    # Add each category row
    for category in categories:
        bfrs_val = bfrs.get(category, 0.00)
        ccc_val = ccc.get(category, 0.00)
        manifestos_val = manifestos.get(category, 0.00)
        
        # Use the original raw label text
        latex += f"{category} &{bfrs_val:.2f} & {ccc_val:.2f} & {manifestos_val:.2f}\\\\\n"
    
    # End of the table
    latex += r"""
% End paste 
\bottomrule
\end{{tabular}}
"""
    
    return latex


# Generate and print the LaTeX table
latex_table = generate_latex_table(bfrs_counts, ccc_counts, manifestos_counts)
print(latex_table)


with open(TABLES_AND_FIGURES_DIR / "table_5_manual_error_analysis.tex", "w") as f:
    f.write(latex_table)
print(f"LaTeX table written to {TABLES_AND_FIGURES_DIR}/table_5_manual_error_analysis.tex")