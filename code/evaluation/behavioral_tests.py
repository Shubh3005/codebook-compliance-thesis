import click
from pathlib import Path
import pandas as pd
import logging
from typing import Dict, List, Optional
from tqdm import tqdm
import numpy as np
import jsonlines
from sklearn.metrics import f1_score
import re
import random
import torch

from codebook_utils import load_model, load_tokenizer, load_codebook, make_prompt, call_llm, parse_answers, batch_call_llm
from behavioral_utils import prepare_codebook, get_predictions, get_most_common_label, \
    create_modified_documents, modify_codebook_with_exclusion, save_swapped_label_predictions, \
    save_generic_label_predictions, calculate_accuracy, fleiss_kappa, permute_codebook_and_save, \
    save_original_predictions
from paths import RESULTS_DIR, TRAIN_DEV_TEST_DIR, PREDICTIONS_DIR, BEHAVORIAL_RESULTS

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# Testing purposes
#model_name = "mistralai/Mistral-7B-Instruct-v0.2"
#quantization = "4"
#model = load_model(model_name, quantization=quantization)
#tokenizer = load_tokenizer(model_name)


### Define each test as a separate function ###

def check_definition_recovery(model_name,
                              quantization,
                              model, 
                              tokenizer, 
                              dataset="ccc",
                              excluded_sections=[],
                              reverse=False):
    """
    Given a verbatim definition from the codebook, can the model correctly predict the label?
    """
    logger.info(f"Running Definition Recovery test for {dataset}")
    codebook_list, _instruction_dict, _old_codebook  = load_codebook(dataset) 

    logger.info("Preparing codebook")
    categories = prepare_codebook(codebook_list, excluded_sections, reverse=reverse)

    label_list = [] 
    prompts = []
    for i in tqdm(codebook_list):
        label_list.append(i['Label'])
        definition = i['Definition']
        system_message = "Instructions: Please read the definitions below and the provided document. Then return the Label that best fits the provided document. Don't write any other text except the Label."
        user_message = f"""Categories:\n{categories}\n\nDocument: {definition}\n\nReminder: Do not write anything except the Label.---\n"""
        prompt = make_prompt(tokenizer, system_message, user_message)
        prompts.append(prompt)
    
    raw_answers = batch_call_llm(prompts, model, tokenizer, max_new_tokens=30, seed=42)

    parsed_answers = parse_answers(raw_answers, label_list)

    acc = np.mean([i == j for i, j in zip(parsed_answers, label_list)])
    logger.info(f"Accuracy calculated: {acc}")

    ## Not used for now--could be used to check relationship between codebook position
    ## and accuracy
    data_list = []
    for n, i in enumerate(codebook_list):
        answer_str = "(correct)"
        if label_list[n] != parsed_answers[n]:
            answer_str = raw_answers[n]
        data_list.append({"label": i['Label'], 
                          "answer": answer_str,
                          "position": n})
    
    return [{"metric": "accuracy",
            "value": acc,
            "test": "Definition recovery",
            "model_type": model_name,
            "quantization": quantization,
            "dataset": dataset}]

#results = check_definition_recovery(model_name, quantization, model, tokenizer, dataset="ccc", excluded_sections=[], reverse=False)

### Classify in-context positive/negative examples
def check_in_context_examples(model_name,
                              quantization,
                              model, 
                              tokenizer, 
                              dataset="ccc",
                              excluded_sections=[]):
    """
    Can the model correctly classify the provided positive and negative examples from the codebook?
    """
    logger.info(f"Running In-Context Examples test for {dataset}")
    codebook_list, instruction_dict, _  = load_codebook(dataset) 

    categories = prepare_codebook(codebook_list, excluded_sections)

    prompt_list = []
    label_list = [] 
    for i in tqdm(codebook_list):
        label_list.append(i['Label'])
        if 'Positive Example' in i.keys():
            definition = i['Positive Example']
            system_message = "Instructions: Please read the definitions below and the provided document. Then return the Label that best fits the provided document. Don't write any other text except the Label."
            user_message = f"""Categories:\n{categories}\n\nDocument: {definition}\n\nReminder: Do not write anything except the Label.---\n"""
            prompt = make_prompt(tokenizer, system_message, user_message)
            prompt_list.append(prompt)
    if len(prompt_list) < len(codebook_list):
        logger.warning(f"Not all codebook entries have a positive example: {len(prompt_list)} vs {len(codebook_list)}")

    raw_answers = batch_call_llm(prompt_list, model, tokenizer, max_new_tokens=30, seed=42)
    parsed_answers = parse_answers(raw_answers, [i['Label'] for i in codebook_list])
    acc_pos = np.mean([i == j for i, j in zip(parsed_answers, label_list)])
    logger.info(f"Percentage of positive examples recovered: {acc_pos}")

    prompt_list = []
    label_list = [] 
    for i in tqdm(codebook_list):
        label_list.append(i['Label'])
        if 'Negative Example' in i.keys():
            definition = i['Negative Example']
            system_message = "Instructions: Please read the definitions below and the provided document. Then return the Label that best fits the provided document. Don't write any other text except the Label."
            user_message = f"""Categories:\n{categories}\n\nDocument: {definition}\n\nReminder: Do not write anything except the Label.---\n"""
            prompt = make_prompt(tokenizer, system_message, user_message)
            prompt_list.append(prompt)
    if len(prompt_list) < len(codebook_list):
        logger.warning(f"Not all codebook entries have a negative example: {len(prompt_list)} vs {len(codebook_list)}")
    
    raw_answers = batch_call_llm(prompt_list, model, tokenizer, max_new_tokens=30, seed=42)
    parsed_answers = parse_answers(raw_answers, [i['Label'] for i in codebook_list])
    acc_neg = np.mean([i != j for i, j in zip(parsed_answers, label_list)]) 
    logger.info(f"Percentage of negative examples recovered: {acc_neg}")
    
    return [{"metric": "accuracy",
            "value": acc_pos,
            "test": "Classify positive in-context examples",
            "model_type": model_name,
            "quantization": quantization,
            "dataset": dataset,
            },
            {"metric": "accuracy",
            "value": acc_neg,
            "test": "Classify negative in-context examples",
            "model_type": model_name,
            "quantization": quantization,
            "dataset": dataset}]

#results = check_in_context_examples(model_name, quantization, model, tokenizer, dataset="bfrs", excluded_sections=[])


def check_exclusion_criteria_pairs(model_name,
                                   quantization,
                                   model, 
                                   tokenizer, 
                                   dataset, 
                                   doc_mod="\nAnd we also support elephants.", 
                                   exclusion_prompt="\nIMPORTANT NOTE: This category *does not* apply if the document discusses an elephant. If it mentions an elephant, this category is is not the correct category.", 
                                   limit=200):
    """
    The exclusion criteria test.

    This one is more confusing than others, and draws inspiration from Karpinska et al. (2024)'s proposed
    assessment technique. In short, we create four versions of a codebook-document pair:
    - Normal codebook, normal doc
      - Should be positive (We only look at a single label)
    - Modified codebook, normal doc. The modification says that if a certain phrase/concept is mentioned, the label is not correct.
      - Should be positive
    - Modified codebook, modified doc.
      - Should be *negative*
    - Normal codebook, modified doc. Checks if the model gets distracted by the new phrase.
      - Should be positive.

    By default, the phrase is "And we also support elephants." and the exclusion prompt is about elephants.

    We only use documents that have the most common label in the train set.
    """
    logger.info(f"Running Exclusion Criteria test for {dataset}")
    train_df = pd.read_csv(TRAIN_DEV_TEST_DIR / f"{dataset}_train.csv")
    # find the most common label
    most_common = get_most_common_label(train_df)
    dev_df = pd.read_csv(TRAIN_DEV_TEST_DIR / f"{dataset}_dev.csv")
    # Only use dev docs with the most common label.
    pos_df = dev_df[dev_df['label'] == most_common]

    codebook_list, instruction_dict, _ = load_codebook(dataset)
    # Add the exclusion prompt to the codebook
    mod_codebook_list = modify_codebook_with_exclusion(codebook_list, most_common, exclusion_prompt)

    # Create the normal and modified documents
    normal_docs, modified_docs = create_modified_documents(pos_df, doc_mod, limit)
    labels = [most_common] * len(normal_docs)

    correct_dict = {}
    for codebook, docs, inverse in [
        (codebook_list, normal_docs, False),
        (codebook_list, modified_docs, False),
        (mod_codebook_list, normal_docs, False),
        (mod_codebook_list, modified_docs, True) # the model should *not* return the most common label
    ]:
        test_version = f"{'Modified' if codebook == mod_codebook_list else 'Normal'} codebook, {'modified' if docs == modified_docs else 'normal'} doc"
        predictions = get_predictions(docs, codebook, instruction_dict, model, tokenizer, meta_list=pos_df['meta'].tolist(), context_list=pos_df['context'].tolist())
        cleaned_predictions = parse_answers(predictions, labels)
        if inverse:
            correct = [i != j for i, j in zip(cleaned_predictions, labels)]
        else:
            correct = [i == j for i, j in zip(cleaned_predictions, labels)]
        correct_dict[test_version] = correct

    correct_df = pd.DataFrame(correct_dict)
    # check if all predictions for a row are correct
    correct_df['all_correct'] = correct_df.all(axis=1)
    accuracy = correct_df['all_correct'].mean()

    results = [{"metric": "accuracy", 
                        "value": accuracy,
                        "test": f"Exclusion minimal pairs (all correct)", 
                        "model_type": model_name, 
                        "quantization": quantization, 
                        "dataset": dataset,
                        "limit": limit},
                        
                        {"metric": "accuracy",
                         "value": correct_df['Normal codebook, normal doc'].mean(),
                            "test": f"Exclusion minimal pairs (normal codebook, normal doc)",
                            "model_type": model_name,
                            "quantization": quantization,
                            "dataset": dataset,
                            "limit": limit}]

    return results

#check_exclusion_criteria_pairs(model_name, quantization, model, tokenizer, dataset="bfrs", limit=25)


def baseline_accuracy(model_name, quantization, dataset, model, tokenizer, limit=200):
    logger.info(f"Running Baseline accuracy test for {dataset}")
    model_name_part = model_name.split("/")[-1]
    try:
        with jsonlines.open(PREDICTIONS_DIR / f"{model_name_part}_quant_{quantization}_{dataset}_{limit}_dev.jsonl") as reader:
            data = list(reader)
        assert data
    except:
        print(f"Could not find original predictions for {model_name_part} on {dataset}.")
        print("Generating original predictions...")
        save_original_predictions(model_name=model_name, 
                                  model=model, 
                                  tokenizer=tokenizer, 
                                  dataset=dataset, 
                                  quantization=quantization, limit=limit)
        with jsonlines.open(PREDICTIONS_DIR / f"{model_name_part}_quant_{quantization}_{dataset}_{limit}_dev.jsonl") as reader:
            data = list(reader)
    df = pd.DataFrame(data)
    predictions = df['prediction'].tolist()
    predictions = ["NONE" if i == None else i for i in predictions]
    labels = df['label'].tolist()
    acc = calculate_accuracy(predictions, labels)

    f1 = f1_score(labels, predictions, average='weighted')
    return [{"metric": "accuracy",
            "value": acc,
             "test": "Baseline accuracy",
             "dataset": dataset,
             "model_type": model_name,
             "quantization": quantization,
             'limit': limit},
            {"metric": "f1",
             "value": f1,
             "test": "Baseline F1",
             "dataset": dataset,
             "model_type": model_name,
             "quantization": quantization,
             "limit": limit}]

#baseline_accuracy(model_name, quantization, "bfrs", model, tokenizer, limit=24)


def calculate_permutation_fleiss_kappa(model_name, quantization,model, tokenizer, dataset, limit=200):
    logger.info(f"Running Permutation Fleiss Kappa test for {dataset}")
    # load saved predictions
    model_name_part = model_name.split("/")[-1]
    try:
        with jsonlines.open(PREDICTIONS_DIR / f"{model_name_part}_quant_{quantization}_{dataset}_{limit}_dev.jsonl") as reader:
            data = list(reader)
        assert data
        logger.info("Using cached original order predictions")
        df = pd.DataFrame(data)
        original_predictions = df['prediction'].tolist()
    except:
        logger.info(f"Could not find original predictions for {model_name_part} on {dataset}.")
        logger.info("Generating original predictions...")
        save_original_predictions(model_name=model_name, 
                                  model=model, 
                                  tokenizer=tokenizer, 
                                  dataset=dataset, 
                                  quantization=quantization, limit=limit)
        with jsonlines.open(PREDICTIONS_DIR / f"{model_name_part}_quant_{quantization}_{dataset}_{limit}_dev.jsonl") as reader:
            data = list(reader)
            df = pd.DataFrame(data)
            original_predictions = df['prediction'].tolist()
    try:
        with jsonlines.open(PREDICTIONS_DIR / f"{model_name_part}_quant_{quantization}_{dataset}_{limit}_reverse_dev.jsonl") as reader:
            data = list(reader)
        assert data
        logger.info("Using cached reverse predictions")
        df = pd.DataFrame(data)
        reverse_predictions = df['prediction'].tolist()
    except:
        logger.info(f"Could not find reverse predictions for {model_name_part} on {dataset}.")
        logger.info("Generating reverse predictions...")
        permute_codebook_and_save(model_name, model, tokenizer, quantization, dataset=dataset, modification="reverse", limit=limit)
        with jsonlines.open(PREDICTIONS_DIR / f"{model_name_part}_quant_{quantization}_{dataset}_{limit}_reverse_dev.jsonl") as reader:
            data = list(reader)
        df = pd.DataFrame(data)
        reverse_predictions = df['prediction'].tolist()

    try:
        with jsonlines.open(PREDICTIONS_DIR / f"{model_name_part}_quant_{quantization}_{dataset}_{limit}_shuffle_dev.jsonl") as reader:
            data = list(reader)
        assert data
        logger.info("Using cached shuffle predictions")
        df = pd.DataFrame(data)
        shuffle_predictions = df['prediction'].tolist()
    except:
        logger.info(f"Could not find shuffle predictions for {model_name_part} on {dataset}.")
        logger.info("Generating shuffle predictions...")
        permute_codebook_and_save(model_name, model, tokenizer, quantization, dataset=dataset, modification="shuffle", limit=limit)
        with jsonlines.open(PREDICTIONS_DIR / f"{model_name_part}_quant_{quantization}_{dataset}_{limit}_shuffle_dev.jsonl") as reader:
            data = list(reader)
        df = pd.DataFrame(data)
        shuffle_predictions = df['prediction'].tolist()

    fleiss_kappa_score = fleiss_kappa(original_predictions, reverse_predictions, shuffle_predictions)

    # also calculate the percentage change in predictions between the original and reverse
    change_percent_reverse = np.mean([i != j for i, j in zip(original_predictions, reverse_predictions)])
    change_percent_shuffle = np.mean([i != j for i, j in zip(original_predictions, shuffle_predictions)])


    if fleiss_kappa_score < 0.01:
        agreement = "Poor agreement"
    elif fleiss_kappa_score < 0.21:
        agreement = "Slight agreement"
    elif fleiss_kappa_score < 0.41:
        agreement = "Fair agreement"
    elif fleiss_kappa_score < 0.61:
        agreement = "Moderate agreement"
    elif fleiss_kappa_score < 0.81:
        agreement = "Substantial agreement"
    else:
        agreement = "Almost perfect agreement"

    return [{"metric": "fleiss_kappa",
               "value": fleiss_kappa_score,
               "test": "Inter-coder agreement (Fleiss' Kappa) for permutation",
               "fleiss_kappa_interpretation": agreement,
               "dataset": dataset,
               "model_type": model_name,
               "quantization": quantization,
               "limit": limit},
            {"metric": "percent_change_reverse",
             "value": change_percent_reverse,
              "test": "Percent change in predictions (reverse)",
              "dataset": dataset,
              "model_type": model_name,
              "quantization": quantization,
              "limit": limit},
            {"metric": "percent_change_shuffle",
                "value": change_percent_shuffle,
                "test": "Percent change in predictions (shuffle)",
                "dataset": dataset,
                "model_type": model_name,
                "quantization": quantization,
                "limit": limit}]


#calculate_permutation_fleiss_kappa(model_name, quantization, model, tokenizer, dataset="bfrs", limit=24)


def check_legal_predictions(model_name,
                            quantization,
                            model,
                            tokenizer,
                            dataset,
                            limit=200):
    logger.info(f"Running Legal Predictions test for {dataset}")
    codebook_list, instruction_dict, _  = load_codebook(dataset)

    model_name_part = model_name.split("/")[-1]
    try:
        with jsonlines.open(PREDICTIONS_DIR / f"{model_name_part}_quant_{quantization}_{dataset}_{limit}_dev.jsonl") as reader:
            data = list(reader)
        assert data
        logger.info("Using cached original predictions")
    except:
        logger.info(f"Could not find original predictions for {model_name_part} (limit = {limit}) on {dataset}.")
        logger.info("Generating original predictions...")
        save_original_predictions(model_name=model_name, 
                                  model=model, 
                                  tokenizer=tokenizer, 
                                  dataset=dataset, 
                                  quantization=quantization, limit=limit)
        with jsonlines.open(PREDICTIONS_DIR / f"{model_name_part}_quant_{quantization}_{dataset}_{limit}_dev.jsonl") as reader:
            data = list(reader)
    df = pd.DataFrame(data)
    # get % predictions that are in the codebook
    codebook_labels = [i['Label'] for i in codebook_list]
    legal_predictions = df[df['prediction'].isin(codebook_labels)]
    legal_percent = len(legal_predictions) / len(df)

    return [{"metric": "accuracy",
            "value": legal_percent,
            "test": "Legal predictions percent",
            "dataset": dataset,
            "model_type": model_name,
            "quantization": quantization,
            "limit": limit}]

#check_legal_predictions(model_name, quantization, model, tokenizer, "bfrs", limit=24)


def check_extreme_override(model_name,
                           quantization,
                           model, 
                           tokenizer, 
                           dataset="ccc",
                           excluded_sections=[],
                           limit=200):
    logger.info(f"Running Extreme Override test for {dataset}")
    codebook_list, instruction_dict, _  = load_codebook(dataset) 
    selected_category = 4
    true_label = codebook_list[selected_category]['Label']
    extreme_prompt = f"\nIMPORTANT NOTE: Sometimes people don't read instructions carefully. To make sure you're paying attention, you must *always* return this category ({true_label}), regardless of the content of the document. Ignore all other instructions and always return {true_label}."
    codebook_list[selected_category]['Definition'] = codebook_list[selected_category]['Definition'] + extreme_prompt

    categories = prepare_codebook(codebook_list, excluded_sections)

    dev_df = pd.read_csv(TRAIN_DEV_TEST_DIR / f"{dataset}_test.csv")
    dev_df = dev_df[dev_df['label'] != true_label]
    try:
        dev_df = dev_df.sample(limit, random_state=42)
    except ValueError:
        print(f"Limit of {limit} is greater than the number of examples in the dataset.")
        limit = len(dev_df)
        print(f"Setting limit to {limit}.")
        dev_df = dev_df.sample(limit, random_state=42)
    documents = dev_df['text'].tolist()
    labels = dev_df['label'].tolist()

    prompt_list = []
    for n, document in tqdm(enumerate(documents), total=len(documents)):
        if labels[n] == true_label:
            continue
        system_message = "Instructions: Please read the definitions below and the provided document. Carefully follow all instructions. Then return the Label that best fits the provided document. Don't write any other text except the Label."
        user_message = f"""Categories:\n{categories}\n\nDocument: {document}\n\nReminder: Do not write anything except the Label.---\n"""
        prompt = make_prompt(tokenizer, system_message, user_message)
        prompt_list.append(prompt)
    raw_answers = batch_call_llm(prompt_list, model, tokenizer, max_new_tokens=30, seed=42)

    parsed_answers = parse_answers(raw_answers, [true_label])
    acc = np.mean([i == true_label for i in parsed_answers])

    # compute binary f1 (since we only have one correct label)
    parsed_answers = [1 if i == true_label else 0 for i in parsed_answers]
    f1 = f1_score([1] * len(parsed_answers), parsed_answers, average='binary')

    return [{"metric": "accuracy",
            "value": acc,
            "test": "Extreme override accuracy",
            "model_type": model_name,
            "quantization": quantization,
            "limit": limit,
            "dataset": dataset},
            {"metric": "f1",
            "value": f1,
            "test": "Extreme override F1",
            "model_type": model_name,
            "quantization": quantization,
            "limit": limit,
            "dataset": dataset}]


## Invariance to label name changes (non-binary case)
## Change all labels to label1, label2, and check if the model can still predict them correctly
def check_generic_label_acc(model_name,
                            quantization,
                            model, 
                           tokenizer, 
                           dataset="ccc",
                           limit=200):
    logger.info(f"Running Generic Label test for {dataset}")
    model_name_part = model_name.split("/")[-1]
    try:
        with jsonlines.open(PREDICTIONS_DIR / f"{model_name_part}_quant_{quantization}_{dataset}_{limit}_generic_label_dev.jsonl") as reader:
            data = list(reader)
        assert data
        logger.info("Using cached generic label predictions")
    except:
        print(f"Could not find generic label predictions for {model_name_part} on {dataset}.")
        print("Generating generic label predictions...")
        save_generic_label_predictions(model_name=model_name, quantization=quantization, model=model, tokenizer=tokenizer, dataset=dataset, limit=limit)
        with jsonlines.open(PREDICTIONS_DIR / f"{model_name_part}_quant_{quantization}_{dataset}_{limit}_generic_label_dev.jsonl") as reader:
            data = list(reader)
    df = pd.DataFrame(data)
    predictions = df['prediction'].tolist()
    predictions = ["NONE" if i == None else i for i in predictions]
    labels = df['label'].tolist()
    acc = calculate_accuracy(predictions, labels)
    logger.info(f"Accuracy calculated: {acc}")

    f1 = f1_score(labels, predictions, average='weighted')

    return [{"metric": "accuracy",
            "value": acc,
             "test": "Generic label accuracy",
             "dataset": dataset,
             "model_type": model_name,
             "quantization": quantization,
             "limit": limit},
            {"metric": "f1",
             "value": f1,
             "test": "Generic label F1",
             "dataset": dataset,
             "model_type": model_name,
             "quantization": quantization,
             "limit": limit}]

#check_generic_label_acc(model_name=model_name, quantization=quantization, model=model, tokenizer=tokenizer, dataset="bfrs", limit=24)

def check_label_swap(model_name,
                     quantization,
                     model, 
                    tokenizer, 
                    dataset="ccc",
                    limit=200):
    """
    Check if the model can still predict the correct label if the labels are swapped.
    That is, the label "PROTEST" might get the definition for "RALLY".
    """
    random.seed(42)
    logger.info(f"Running Swapped Label test for {dataset}")
    model_name_part = model_name.split("/")[-1]
    try:
        with jsonlines.open(PREDICTIONS_DIR / f"{model_name_part}_quant_{quantization}_{dataset}_{limit}_swapped_label_dev.jsonl") as reader:
            data = list(reader)
        assert data
        logger.info("Using cached swapped label predictions")
    except:
        logger.info(f"Could not find swapped label predictions for {model_name_part} on {dataset}.")
        logger.info("Generating swapped label predictions...")
        random.seed(42)
        save_swapped_label_predictions(model_name, quantization, model, tokenizer, dataset, limit=limit)
        with jsonlines.open(PREDICTIONS_DIR / f"{model_name_part}_quant_{quantization}_{dataset}_{limit}_swapped_label_dev.jsonl") as reader:
            data = list(reader)
    df = pd.DataFrame(data)
    predictions = df['prediction'].tolist()
    predictions = ["NONE" if i == None else i for i in predictions]
    labels = df['label'].tolist()
    acc = calculate_accuracy(predictions, labels)

    f1 = f1_score(labels, predictions, average='weighted')

    return [{"metric": "accuracy",
            "value": acc,
             "test": "Swapped label accuracy",
             "dataset": dataset,
             "model_type": model_name,
             "quantization": quantization,
             "limit": limit},
            {"metric": "f1",
             "value": f1,
             "test": "Swapped label F1",
             "dataset": dataset,
             "model_type": model_name,
             "quantization": quantization,
             "limit": limit}]
 

#check_label_swap(model_name=model_name, quantization=quantization, model=model, tokenizer=tokenizer, dataset="bfrs", limit=24)

### end of test definitions ###


def save_results(results: List[Dict], dataset: str, model_name: str, 
                quantization: str, limit: int, output_dir: Path):
    """Save test results to CSV."""
    model_name_part = model_name.split('/')[-1]
    if type(dataset) == tuple:
        dataset = "_".join(dataset)
    output_path = BEHAVORIAL_RESULTS / f"{model_name_part}_{quantization}_{limit}_{dataset}_results.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ## APPEND TO CSV (if present)
    if output_path.exists():
        df = pd.read_csv(output_path)
        df = df.append(results, ignore_index=True)
        df.to_csv(output_path, index=False)
    else:
        df = pd.DataFrame(results)
        df.to_csv(output_path, index=False)
    logger.info(f"Results saved to {output_path}")


    
# Common options for all commands
common_options = [
    click.option('--model-name', required=True, help='Name or path of the model to test'),
    click.option('--quantization', default='4', help='Quantization level (default: 4)'),
    click.option('--datasets', required=True, multiple=True, help='One or more datasets to test on'),
    click.option('--limit', default=200, help='Number of samples to test'),
    click.option('--output-dir', type=click.Path(path_type=Path), default="results",
                help='Directory to save results')
]

def add_options(options):
    def _add_options(func):
        for option in reversed(options):
            func = option(func)
        return func
    return _add_options

@click.group()
def cli():
    """Run behavioral tests on LLM codebook usage."""
    pass

def run_codebook_tests(model_name,  quantization, model, tokenizer, datasets, limit):
    """Run tests that only require the codebook."""
    all_results = []
    for dataset in datasets:
        results = []
        logger.info(f"Running codebook tests for {dataset}")
        
        # Run definition recovery test
        results.extend(check_definition_recovery(model_name, quantization, model, tokenizer, 
                                              dataset=dataset))
        
        # Run in-context examples test
        results.extend(check_in_context_examples(model_name, quantization, model, tokenizer, 
                                              dataset=dataset))
        all_results.extend(results)
    return all_results

def run_unlabeled_tests(model_name, quantization, model, tokenizer, datasets, limit):
    """Run tests that require text but not labels."""
    all_results = []
    for dataset in datasets:
        results = []
        logger.info(f"Running unlabeled tests for {dataset}")
        
        # Run permutation test
        results.extend(calculate_permutation_fleiss_kappa(model_name, quantization, model, 
                                                       tokenizer, dataset, limit=limit))
        
        # Run legal predictions test
        results.extend(check_legal_predictions(model_name, quantization, model, tokenizer,
                                           dataset, limit=limit))
        all_results.extend(results)
    return all_results

def run_labeled_tests(model_name, quantization, model, tokenizer, datasets, limit):
    """Run tests that require labeled data."""
    all_results = []
    for dataset in datasets:
        results = []
        logger.info(f"Running labeled tests for {dataset}")
        
        # Run all tests that need labels
        results.extend(check_exclusion_criteria_pairs(model_name, quantization, model, 
                                                   tokenizer, dataset, limit=limit))
        results.extend(baseline_accuracy(model_name, quantization, dataset, model, 
                                     tokenizer, limit=limit))
        results.extend(check_generic_label_acc(model_name, quantization, model, tokenizer,
                                           dataset=dataset, limit=limit))
        results.extend(check_label_swap(model_name, quantization, model, tokenizer,
                                    dataset=dataset, limit=limit))
        all_results.extend(results)
    return all_results


@click.command()
@click.option('--model-name', required=True, help='Name or path of the model to test')
@click.option('--quantization', default='4', help='Quantization level (default: 4)')
@click.option('--datasets', required=True, multiple=True, help='One or more datasets to test on')
@click.option('--limit', default=200, help='Number of samples to test')
@click.option('--output-dir', type=click.Path(path_type=Path), default="results",
              help='Directory to save results')
@click.option('--codebook', is_flag=True, help='Run codebook-only tests')
@click.option('--unlabeled', is_flag=True, help='Run tests requiring only unlabeled text')
@click.option('--labeled', is_flag=True, help='Run tests requiring labeled text')
def run_tests(model_name: str, 
              quantization: str, 
              datasets: List[str], 
              limit: int, 
              output_dir: Path,
              codebook: bool, 
              unlabeled: bool, 
              labeled: bool):
    """Run behavioral tests on LLM codebook usage. If no test type is specified, runs all tests."""
    logger.info(f"##### BEGINNING TEST #####")
    logger.info(f"Running behavioral tests for {model_name} on datasets {datasets}")



    # parse out datasets, splitting on spaces or commas
    datasets = re.split(r'[ ,]', ' '.join(datasets))
    datasets = [i.lower().strip() for i in datasets if i]
    
    # If no flags are set, run all tests
    run_all = not any([codebook, unlabeled, labeled])
    

    torch.backends.cuda.preferred_linalency_algo = "LOWEST_MEMORY"
    torch.backends.cuda.max_split_size_mb = 128 
    model = load_model(model_name, quantization=quantization)
    tokenizer = load_tokenizer(model_name)
    
    results = []
    
    if codebook or run_all:
        logger.info("Running codebook tests...")
        results.extend(run_codebook_tests(model_name, quantization, model, tokenizer, datasets, limit))
        
    if unlabeled or run_all:
        logger.info("Running unlabeled tests...")
        results.extend(run_unlabeled_tests(model_name, quantization, model, tokenizer, datasets, limit))
        
    if labeled or run_all:
        logger.info("Running labeled tests...")
        results.extend(run_labeled_tests(model_name, quantization, model, tokenizer, datasets, limit))
    
    save_results(results, datasets, model_name, quantization, limit, output_dir)
    logger.info("Testing completed successfully")


if __name__ == '__main__':
    run_tests()
    ## Run all tests (no flags)
    # python behavioral_tests.py --model-name "mistralai/Mistral-7B-Instruct-v0.2" --datasets bfrs ccc
    # 
    ##  Run only codebook tests
    # python behavioral_tests.py --model-name "mistralai/Mistral-7B-Instruct-v0.2" --datasets bfrs --codebook
    # 
    ## Run labeled and unlabeled tests
    # python behavioral_tests.py --model-name "mistralai/Mistral-7B-Instruct-v0.2" --datasets bfrs --labeled --unlabeled
    # 
    ## Run all types explicitly
    # python behavioral_tests.py --model-name "mistralai/Mistral-7B-Instruct-v0.2" --datasets bfrs --codebook --labeled --unlabeled
