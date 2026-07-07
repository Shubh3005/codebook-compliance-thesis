# 1. basic token length, classes, etc.
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, classification_report
import numpy as np

from codebook_utils import parse_new_codebook_format
from paths import TRAIN_DEV_TEST_DIR, RESULTS_DIR, TABLES_AND_FIGURES_DIR

from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")

def get_dataset_stats(dataset):
    codebook_list, _ = parse_new_codebook_format(dataset)
    num_cats = len(codebook_list)
    #def_desc_lens = [len(i['Definition']) + len(i['Clarification']) for i in codebook_list if 'Clarification' in i.keys()]
    # use the llama tokenizer to get the length of the description
    total_desc_len = []
    def_desc_lens = []
    all_text = []
    for i in codebook_list:
        entry_len = len(i['Definition'].split(" "))
        all_text.append(i['Definition'])
        def_desc_lens.append(entry_len)
        for entry in ['Clarification', 'Negative Clarification', 'Positive Example', 'Negative Example']:
            if entry in i.keys():
                entry_len += len(i[entry].split(" "))
                all_text.append(i[entry])
        total_desc_len.append(entry_len)
    #def_desc_lens = [len(i['Definition']) + len(i['Clarification']) for i in codebook_list if 'Clarification' in i.keys()]
    median_desc = np.median(def_desc_lens)
    total_desc = np.sum(total_desc_len)
    all_text_str = " ".join(all_text)
    tokenized = tokenizer(all_text_str, return_tensors='pt', padding=False, truncation=False)
    llama_length = len(tokenized['input_ids'][0])
    train_df = pd.read_csv(TRAIN_DEV_TEST_DIR / f"{dataset}_train.csv")
    dev_df = pd.read_csv(TRAIN_DEV_TEST_DIR / f"{dataset}_dev.csv")
    test_df = pd.read_csv(TRAIN_DEV_TEST_DIR / f"{dataset}_test.csv")
    doc_lens = [len(i.split(" ")) for i in train_df['text'].values]
    median_doc_len = np.median(doc_lens)

    num_train = len(train_df)
    num_dev = len(dev_df)
    num_test = len(test_df)

    d = {"dataset": dataset,
            "num_categories": num_cats,
            "median_description_length": median_desc,
            "total_description_length": total_desc,
            "llama_token_length": llama_length,
            "median_document_length": median_doc_len,
            "num_train": num_train,
            "num_dev": num_dev,
            "num_test": num_test}
    return d

def write_dataset_descriptions():
    d_list = []
    for dataset in ["ccc", "bfrs", "manifestos"]:
        d = get_dataset_stats(dataset)
        d_list.append(d)
    stats_df = pd.DataFrame(d_list)
    # reorirent so the columns are CCC, BFRS, Manifestos, and the rows are num categories, median desc, etc.
    stats_df = stats_df.set_index('dataset').T
    # round to 0 decimal places and make into int
    stats_df = stats_df.round(0).astype(int)
    # write to file
    stats_df.to_csv(RESULTS_DIR / "dataset_descriptive_stats.csv", index=True)
    print(f"Results written to {RESULTS_DIR}/dataset_descriptive_stats.csv")


def maj_class_baseline(dataset):
    train_df = pd.read_csv(TRAIN_DEV_TEST_DIR / f"{dataset}_train.csv")
    test_df = pd.read_csv(TRAIN_DEV_TEST_DIR / f"{dataset}_test.csv")
    maj_class = train_df['label'].value_counts().idxmax()
    test_df['pred'] = maj_class
    test_df = test_df[~test_df['label'].isna()]
    report = classification_report(test_df['label'], test_df['pred'],
                                   zero_division=0)
    
    with open(RESULTS_DIR / f"{dataset}_baseline_results.txt", "w") as file:
        file.write(f"Majority class baseline for {dataset}\nMajority class: {maj_class}\n\n")
        file.write(report)
    
    print(f"Results written to {RESULTS_DIR}/majority_class_baseline_{dataset}.txt")


def run_majority_baselines():
    for dataset in ["bfrs", "ccc", "manifestos"]:
        maj_class_baseline(dataset)

def generate_latex_table():
    # Read the generated dataset stats
    stats_df = pd.read_csv(RESULTS_DIR / "dataset_descriptive_stats.csv", index_col=0)
    
    # Reorder columns alphabetically
    stats_df = stats_df[['bfrs', 'ccc', 'manifestos']]
    
    # Format numbers with commas for thousands
    formatted_df = stats_df.copy()
    for col in stats_df.columns:
        for idx in stats_df.index:
            if idx in ['total_description_length', 'llama_token_length']:
                formatted_df.loc[idx, col] = f"{stats_df.loc[idx, col]:,}"
    
    # Create the template string
    latex_table = r"""\begin{table}[t]
  \centering
  %\resizebox{0.98\linewidth}{!}{ %makes it fit within the margin limits
      \begin{tabular}{lrrr}
      \toprule
      Dataset & BFRS & CCC & Manifestos \\
      \toprule
      Num.~classes&  NUM_CAT_BFRS & NUM_CAT_CCC & NUM_CAT_MANIFESTOS\\
      Per-class definition median whitespace toks. & MED_DESC_BFRS & MED_DESC_CCC & MED_DESC_MANIFESTOS \\
      Codebook total whitespace toks. & TOTAL_DESC_BFRS & TOTAL_DESC_CCC & TOTAL_DESC_MANIFESTOS \\ 
      Codebook total Llama toks. & LLAMA_BFRS & LLAMA_CCC & LLAMA_MANIFESTOS \\ 
      Input text (doc.) median whitespace toks. & MED_DOC_BFRS & MED_DOC_CCC & MED_DOC_MANIFESTOS \\
      \hline
      Num. train instances& TRAIN_BFRS & TRAIN_CCC & TRAIN_MANIFESTOS \\
      Num. dev.~instances & DEV_BFRS & DEV_CCC & DEV_MANIFESTOS\\
      Num. test~ instances & TEST_BFRS & TEST_CCC & TEST_MANIFESTOS\\
      \bottomrule
  \end{tabular}
  %}
  \caption{\textbf{Descriptive statistics about the codebook datasets}. For length of the codebooks, we report both whitespace tokens and number of tokens after using the Llama-3 tokenizer (Llama toks.).
  \label{t:codebooks} 
  }
\end{table}
"""
    
    # Replace the placeholders with actual values
    latex_table = latex_table.replace('NUM_CAT_BFRS', str(stats_df.loc['num_categories', 'bfrs']))
    latex_table = latex_table.replace('NUM_CAT_CCC', str(stats_df.loc['num_categories', 'ccc']))
    latex_table = latex_table.replace('NUM_CAT_MANIFESTOS', str(stats_df.loc['num_categories', 'manifestos']))
    
    latex_table = latex_table.replace('MED_DESC_BFRS', str(stats_df.loc['median_description_length', 'bfrs']))
    latex_table = latex_table.replace('MED_DESC_CCC', str(stats_df.loc['median_description_length', 'ccc']))
    latex_table = latex_table.replace('MED_DESC_MANIFESTOS', str(stats_df.loc['median_description_length', 'manifestos']))
    
    latex_table = latex_table.replace('TOTAL_DESC_BFRS', str(formatted_df.loc['total_description_length', 'bfrs']))
    latex_table = latex_table.replace('TOTAL_DESC_CCC', str(formatted_df.loc['total_description_length', 'ccc']))
    latex_table = latex_table.replace('TOTAL_DESC_MANIFESTOS', str(formatted_df.loc['total_description_length', 'manifestos']))
    
    latex_table = latex_table.replace('LLAMA_BFRS', str(formatted_df.loc['llama_token_length', 'bfrs']))
    latex_table = latex_table.replace('LLAMA_CCC', str(formatted_df.loc['llama_token_length', 'ccc']))
    latex_table = latex_table.replace('LLAMA_MANIFESTOS', str(formatted_df.loc['llama_token_length', 'manifestos']))
    
    latex_table = latex_table.replace('MED_DOC_BFRS', str(stats_df.loc['median_document_length', 'bfrs']))
    latex_table = latex_table.replace('MED_DOC_CCC', str(stats_df.loc['median_document_length', 'ccc']))
    latex_table = latex_table.replace('MED_DOC_MANIFESTOS', str(stats_df.loc['median_document_length', 'manifestos']))
    
    latex_table = latex_table.replace('TRAIN_BFRS', str(stats_df.loc['num_train', 'bfrs']))
    latex_table = latex_table.replace('TRAIN_CCC', str(stats_df.loc['num_train', 'ccc']))
    latex_table = latex_table.replace('TRAIN_MANIFESTOS', str(stats_df.loc['num_train', 'manifestos']))
    
    latex_table = latex_table.replace('DEV_BFRS', str(stats_df.loc['num_dev', 'bfrs']))
    latex_table = latex_table.replace('DEV_CCC', str(stats_df.loc['num_dev', 'ccc']))
    latex_table = latex_table.replace('DEV_MANIFESTOS', str(stats_df.loc['num_dev', 'manifestos']))
    
    latex_table = latex_table.replace('TEST_BFRS', str(stats_df.loc['num_test', 'bfrs']))
    latex_table = latex_table.replace('TEST_CCC', str(stats_df.loc['num_test', 'ccc']))
    latex_table = latex_table.replace('TEST_MANIFESTOS', str(stats_df.loc['num_test', 'manifestos']))
    
    # Write the LaTeX table to a file
    with open(TABLES_AND_FIGURES_DIR / "table_1_dataset_descriptives.tex", "w") as f:
        f.write(latex_table)
    
    print(f"LaTeX table written to {TABLES_AND_FIGURES_DIR}/table_1_dataset_descriptives.tex")



if __name__ == "__main__":
    print("Calculating dataset descriptive statistics...")
    write_dataset_descriptions()
    print("Calculating majority class baselines...")
    run_majority_baselines()
    print("Generating LaTeX table...")
    generate_latex_table()

