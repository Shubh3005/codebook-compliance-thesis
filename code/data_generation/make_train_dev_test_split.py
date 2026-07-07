
import jsonlines
import re
import pandas as pd
from sklearn.model_selection import train_test_split
import os
from pathlib import Path

from codebook_utils import parse_new_codebook_format, parse_manifestos
from paths import RAW_DATA_DIR, TRAIN_DEV_TEST_DIR


def format_data_for_save(dataset_name, output_dir=TRAIN_DEV_TEST_DIR,
                         raw_data_dir=RAW_DATA_DIR):
    print(f"Loading data for {dataset_name}...")
    if dataset_name == "bfrs":
        codebook_list, _ = parse_new_codebook_format(dataset_name)
        fn = os.path.join(raw_data_dir, "BFRS", "PK_Political_Violence_Codesheet_V10 (03JUN2013).xls")
        df = pd.read_excel(fn)

        df['text'] = df['Description'].tolist()
        label_convert_dict = {i['Category']: i['Label'] for i in codebook_list if 'Label' in i.keys()}
        df['label'] = df['Event'].map(label_convert_dict).tolist()
        df['context'] = ""
        df['meta'] = "a news story from Pakistan."
        df = df[['text', 'label', 'meta', 'context']]

    elif dataset_name == "ccc":
        fn = os.path.join(raw_data_dir, "CCC", "ccc_text_merged.jsonl")
        with jsonlines.open(fn, "r") as f:
            data = list(f.iter())
        codebook_list, _ = parse_new_codebook_format(dataset_name)
        legal_labels = list(set([i['Label'] for i in codebook_list]))
        clean_data = []
        too_long = 0
        for i in data:
            if type(i['type']) != str:
                continue
            raw_label = i['type'].upper().strip()
            label_list = [i.strip() for i in raw_label.split(",")]
            # only take documents with valid labels
            if len(set(label_list).intersection(set(legal_labels))) != len(set(label_list)):
                continue
            if len(i['text'].split(" ")) < 100:
                continue
            if len(i['text'].split(" ")) > 1000:
                too_long += 1
                continue
            ## FOR NOW: only take single-label documents
            if len(label_list) > 1:
                continue
            # remove docs that seem to be login pages/inproperly scraped
            if re.search("log in|register|subscript|subscrib", i['text'][0:150].lower()):
                continue
            clean_label = label_list[0]
            ## Future work: multi-label, multi-class
            # arrange the labels in the same order as the codebook
            #label_list = [i for i in legal_labels if i in label_list]
            #clean_label = "; ".join(label_list)
            d = {"text": i['text'], "label": clean_label}
            clean_data.append(d)

        df = pd.DataFrame(clean_data)
        df['meta'] = "a news story from the United States."
        df['context'] = ""
        df = df[['text', 'label', 'context', 'meta']]


    elif dataset_name == "manifestos":
        codebook_list, _ = parse_new_codebook_format(dataset_name)

        fn = os.path.join(raw_data_dir, "Manifestos", "codebook_categories_MPDS2020a.csv")
        structured_codebook = pd.read_csv(fn)
        label_convert_dict = {i['code']: i['label'] for i in structured_codebook.to_dict("records")}
        label_category = {i['code']: i['domain_name'] for i in structured_codebook.to_dict("records")}

        party_info_df = pd.read_csv(raw_data_dir / "Manifestos"/ "parties_long_MPDataset_MPDS2024a.csv")
        
        df_list = []
        for fn in ["62623_201510.csv", 
                   "181980_201905.csv",
                   "181210_201405.csv",
                   "181420_200904.csv",
                   "53951_201602.csv", 
                   "63320_201008.csv",
                   "62420_201510.csv",
                   "64951_198407.csv",
                   "51901_201505.csv",
                   "51421_201505.csv",
                   "51421_199705.csv",
                   "53110_201602.csv",
                   "53110_201102.csv"]:
            fn_exp = os.path.join(raw_data_dir, "Manifestos", fn)
            df = parse_manifestos(fn_exp, party_info_df)
            df_list.append(df)
        df = pd.concat(df_list)

        # drop categories that don't appear in the corpus
        df['label'] = df['cmp_code'].map(label_convert_dict)
        codebook_list = [i for i in codebook_list if i['Category'] in df['label'].unique()]
        label_conversion = {i['Category']: i['Label'] for i in codebook_list if 'Label' in i.keys()}

        # convert labels to human readable/codebook format
        df['label_category'] = df['cmp_code'].map(label_category)
        df['label'] = df['label'].map(label_conversion).tolist()
        del df['cmp_code']
        del df['eu_code']
        # replace NA labels with "NA"
        df['label'] = df['label'].fillna("NA")
    else:
        raise ValueError("Invalid dataset. Must be one of 'ccc', 'manifestos, or 'bfrs'")

    # Now, split the data into train, dev, and test
    df_train, df_dev_and_train = train_test_split(df, test_size=0.3, random_state=42)
    df_dev, df_test = train_test_split(df_dev_and_train, test_size=0.5, random_state=42)
    print(f"Dataset: {dataset_name}\nTrain: {len(df_train)} Dev: {len(df_dev)} Test: {len(df_test)}")

    df_train.to_csv(f"{output_dir}/{dataset_name}_train.csv", index=False)
    df_dev.to_csv(f"{output_dir}/{dataset_name}_dev.csv", index=False)
    df_test.to_csv(f"{output_dir}/{dataset_name}_test.csv", index=False) 

if __name__ == "__main__":
    format_data_for_save("manifestos")
    format_data_for_save("ccc")
    format_data_for_save("bfrs")
