"""
Inspect load_codebook() output for bfrs and manifestos so generate_synthetic_data.py's
build_categories_dict() can be adjusted to match the real structure.
"""
import json
from codebook_utils import load_codebook
import pandas as pd
from paths import TRAIN_DEV_TEST_DIR

for dataset in ["bfrs", "manifestos", "ccc"]:
    print("=" * 80)
    print(dataset.upper())
    print("=" * 80)
    try:
        codebook_list, instruction_dict, extra = load_codebook(dataset)
        print(f"codebook_list type: {type(codebook_list)}")
        print(f"codebook_list length: {len(codebook_list) if hasattr(codebook_list, '__len__') else 'N/A'}")
        if codebook_list:
            print(f"First entry type: {type(codebook_list[0])}")
            print(f"First entry: {json.dumps(codebook_list[0], indent=2, default=str)[:500]}")

        print(f"\ninstruction_dict type: {type(instruction_dict)}")
        if isinstance(instruction_dict, dict):
            keys = list(instruction_dict.keys())[:5]
            print(f"instruction_dict keys (first 5): {keys}")
            if keys:
                print(f"Sample value for '{keys[0]}': {json.dumps(instruction_dict[keys[0]], indent=2, default=str)[:300]}")

        print(f"\nextra: {extra}")
    except Exception as e:
        print(f"ERROR loading codebook for {dataset}: {e}")

    try:
        df = pd.read_csv(TRAIN_DEV_TEST_DIR / f"{dataset}_train.csv")
        print(f"\n{dataset}_train.csv label values (unique): {sorted(df['label'].unique().tolist())}")
    except Exception as e:
        print(f"ERROR reading {dataset}_train.csv: {e}")

    print()
