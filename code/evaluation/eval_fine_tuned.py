from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training, PeftConfig, PeftModel
from datetime import datetime
from typing import Optional, Dict, Any
import click


from codebook_utils import *
from run_zero_shot import *
from fine_tune_codebook import df_to_docs
from paths import FINETUNED_MODELS_DIR, RESULTS_DIR, TRAIN_DEV_TEST_DIR, FINETUNED_RESULTS_DIR

# The Harvard Dataverse doesn't allow "=" in file names. The original Lora models were saved with "=" in the name,
# so we need to convert them to "_"
HARVARD_DATAVERSE = True 

def evaluate_lora_model(
    base_model_name: str,
    lora_model_path: str, 
    eval_dataset_name: str,
    quantization: str = "4",
    split: str = "dev",
    limit_examples: Optional[int] = None,
    seed: int = 42
) -> Dict[str, Any]:
    """Evaluate a fine-tuned LoRA model on a dataset.
    
    Args:
        base_model_name: Name of the base model (e.g. "mistralai/Mistral-7B-Instruct-v0.2")
        lora_model_path: Path to the saved LoRA weights
        eval_dataset_name: Name of dataset to evaluate on
        quantization: Quantization level ("4", "8" or "none")
        split: Dataset split to evaluate on ("dev" or "test")
        limit_examples: Optional limit on number of examples to evaluate
        seed: Random seed
        
    Returns:
        Dict containing evaluation metrics and predictions
    """
    # Load base model and tokenizer
    base_model = load_model(base_model_name, quantization=quantization)
    tokenizer = load_tokenizer(base_model_name)
    #tokenizer.padding_side = "right"
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.unk_token
    
    print("Loading and merging LoRA adapters...")
    # Load config and create PEFT model
    lora_path_full = FINETUNED_MODELS_DIR / lora_model_path
    if HARVARD_DATAVERSE:
        lora_path_full = lora_path_full.with_name(lora_path_full.name.replace("=", "_"))
        print("Using Harvard Dataverse naming convention")
        print(f"Loading LoRA model from {lora_path_full}")
    config = PeftConfig.from_pretrained(lora_path_full)
    print(f"\nLoaded PEFT config: {config}")
    
    # Load adapters
    model = PeftModel.from_pretrained(base_model, lora_path_full)

    #####config = PeftConfig.from_pretrained(lora_path_full)
    #####model = get_peft_model(model, config)
    ##### Load adapters
    #####model = PeftModel.from_pretrained(model, lora_path_full)
    ##### Merge LoRA weights into base model
    #####model = model.merge_and_unload()
    #####model.eval()

    # Load evaluation data
    eval_codebook_list, eval_instruction_dict = parse_new_codebook_format(eval_dataset_name)
    eval_df = pd.read_csv(f"{TRAIN_DEV_TEST_DIR}/{eval_dataset_name}_{split}.csv")
    
    if limit_examples:
        eval_df = eval_df.sample(limit_examples, random_state=seed)
    
    allowed_labels = [i['Label'] for i in eval_codebook_list if 'Label' in i.keys()]
    
    # Format data for evaluation
    eval = df_to_docs(
        eval_df, 
        eval_codebook_list,
        eval_instruction_dict,
        tokenizer=tokenizer
    )
    
    # Generate predictions
    prompt_list = []
    for _, doc in tqdm(eval.iterrows(), total=len(eval)):
        prompt = doc['eval_prompt']
        prompt_list.append(prompt)
    
    raw_answers = batch_call_llm(
            prompt_list, 
            model, 
            tokenizer, 
            constrained_generation=1.0,
        )

    # Parse and evaluate predictions
    parsed_answers = parse_answers(raw_answers, allowed_labels)
    parsed_answers = [i if i else "NA" for i in parsed_answers] 
    correct = [i['label'] for _, i in eval.iterrows()]

    # Calculate metrics
    prec, rec, f1, _ = precision_recall_fscore_support(
        correct, 
        parsed_answers, 
        average='weighted'
    )
    
    cr = classification_report(correct, parsed_answers)
    predicted_labels = Counter(parsed_answers)

    # Save detailed results
    today = datetime.today().strftime('%Y-%m-%d')
    model_type = base_model_name.split("/")[1]
    
    report_path = FINETUNED_RESULTS_DIR / f"classification_report_{eval_dataset_name}_{model_type}_{today}.txt"
    with open(report_path, "w") as f:
        f.write(f"Date: {today}\n")
        f.write(f"Eval dataset: {eval_dataset_name}\n")
        f.write(f"Model type: {model_type}\n")
        f.write(f"Base model: {base_model_name}\n")
        f.write(f"LoRA path: {lora_model_path}\n")
        f.write(f"Split: {split}\n")
        f.write(f"Precision: {prec:.3f}, Recall: {rec:.3f}, F1: {f1:.3f}\n")
        f.write(f"Predicted label distribution: {predicted_labels}\n")
        f.write(f"\nClassification report:\n")
        f.write(cr)

    # Return metrics and predictions
    results = {
        "f1": f1,
        "precision": prec,
        "recall": rec,
        "examples": len(eval_df),
        "limit_examples": limit_examples,
        "model_type": model_type,
        "eval_dataset": eval_dataset_name,
        "predictions": parsed_answers,
        "true_labels": correct,
        "raw_predictions": raw_answers,
        "date": today
    }
    
    return results

@click.command()
@click.option(
    "--base-model-name",
    help="HuggingFace model identifier for base model",
    type=str,
    required=True
)
@click.option(
    "--lora-model-name",
    help="Name of saved LoRA model (e.g. 'lora_model_bfrs_bfrs_Mistral-7B-Instruct-v0.2_8_simple')",
    type=str,
    required=True
)
@click.option(
    "--eval-dataset-name",
    help="Dataset to evaluate on",
    type=str,
    required=True
)
@click.option(
    "--split",
    help="Dataset split to evaluate on",
    type=click.Choice(["dev", "test"]),
    default="dev"
)
@click.option(
    "--quantization",
    help="Quantization level",
    type=click.Choice(["4", "8", "none"]),
    default="4"
)
@click.option(
    "--limit-examples",
    help="Limit number of evaluation examples (for testing)",
    type=int,
    default=None
)
def main(
    base_model_name: str,
    lora_model_name: str,
    eval_dataset_name: str,
    split: str,
    quantization: str,
    limit_examples: Optional[int]
) -> None:
    """Evaluate a fine-tuned LoRA model on a dataset.
    
    Example usage:
    python eval_fine_tuned.py \
        --base-model-name mistralai/Mistral-7B-Instruct-v0.2 \
        --lora-model-name lora_model=Llama-3.1-8B-Instruct_dataset=bfrs_rank=16_modules=all_limit=None \
        --eval-dataset-name bfrs
    """
    lora_path = FINETUNED_MODELS_DIR / lora_model_name
    if HARVARD_DATAVERSE:
        lora_path = lora_path.with_name(lora_path.name.replace("=", "_"))
        print("Using Harvard Dataverse naming convention")
        print(f"Loading LoRA model from {lora_path}")
    
    if not lora_path.exists():
        raise ValueError(f"LoRA model path {lora_path} does not exist")
    
    if limit_examples:
        print(f"Evaluating with {limit_examples} examples")
        
    results = evaluate_lora_model(
        base_model_name=base_model_name,
        lora_model_path=str(lora_model_name),
        eval_dataset_name=eval_dataset_name,
        quantization=quantization,
        split=split,
        limit_examples=limit_examples
    )
    
    # Save results
    if limit_examples:
        results_file = FINETUNED_RESULTS_DIR / f"eval_results_{lora_model_name}_{eval_dataset_name}_{split}_limit{limit_examples}.jsonl"
    else:
        results_file = FINETUNED_RESULTS_DIR / f"eval_results_{lora_model_name}_{eval_dataset_name}_{split}.jsonl"
    with jsonlines.open(results_file, mode='w') as writer:
        writer.write(results)
    
    print(f"Results saved to {results_file}")
    print(f"F1: {results['f1']:.3f}")
    print(f"Precision: {results['precision']:.3f}")
    print(f"Recall: {results['recall']:.3f}")


if __name__ == "__main__":
    main()

# Example usage:
#main(
#    base_model_name="mistralai/Mistral-7B-Instruct-v0.2",
#    lora_model_name="lora_model=Mistral-7B-Instruct-v0.2_dataset=bfrs_rank=64_modules=all_limit=1500",
#    eval_dataset_name="bfrs",
#    split="dev",
#    quantization="4",
#    limit_examples=200
#)


### TEst
#
#def thisworks():
#    # LOADING 
#    print("\nLoading back saved model...")
#    base_model = load_model(base_model_name, quantization=quantization)
#    
#    # Load PEFT model - try explicit config handling
#    lora_path_full = FINETUNED_MODELS_DIR / lora_model_path
#    
#    from peft import PeftConfig, PeftModel
#    config = PeftConfig.from_pretrained(lora_path_full)
#    print(f"\nLoaded PEFT config: {config}")
#    
#    # Load adapters
#    model = PeftModel.from_pretrained(base_model, lora_path_full)
#    
#    print("\nAfter loading - verification prediction:")
#    print(call_llm(test_prompt, model, tokenizer))
#    
#    
#    call_llm([eval.iloc[1]['eval_prompt']], model, tokenizer)
#
#    # Output of original model: 
#    #'RALLY\n\nExplanation: The news story describes a crowd gathering to demonstrate and reinforce their mutual support for a specific political demand (protection and a pathway to citizenship for DACA recipients) and to make their voices heard to a representative (Rep. Eliot Engel). This aligns with the definition of a rally.'
#    # Output of model with (correctly) loaded Lora
#    # 'RALLY'