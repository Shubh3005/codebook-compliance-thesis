import pandas as pd
import torch 
from datasets import Dataset
from trl import SFTTrainer, SFTConfig
from trl.trainer import DataCollatorForCompletionOnlyLM
from sklearn.metrics import precision_recall_fscore_support, classification_report
from tqdm import tqdm
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training, PeftConfig
import jsonlines
import click
import datetime
from collections import Counter
from typing import Optional, List, Dict, Any
import wandb


from codebook_utils import *
from run_zero_shot import *
from paths import FINETUNED_MODELS_DIR, RESULTS_DIR, TRAIN_DEV_TEST_DIR, FINETUNED_RESULTS_DIR

USE_WANDB = True

def df_to_docs(
    df: pd.DataFrame,
    codebook_list: List[Dict],
    instruction_dict: Dict,
    tokenizer: Any,
    excluded_sections: List[str] = ["Positive Example", "Negative Example", "Output Reminder"]
) -> pd.DataFrame:
    """
    Convert dataset to training document format.
    
    Args:
        df: Input dataframe with text, label, meta, and context columns
        codebook_list: List of codebook entries
        instruction_dict: Dictionary of instructions
        model_name: Name of model being fine-tuned
        excluded_sections: Codebook sections to exclude
        
    Returns:
        DataFrame with formatted prompts for training
    """
    documents = df['text'].tolist()
    labels = df['label'].tolist()

    if 'meta' not in excluded_sections:
        meta_list = df['meta'].tolist()
    else:
         # list of None
        meta_list = [None for i in range(len(documents))]
    if 'context' not in excluded_sections:
        context_list = df['context'].tolist()
    else:
        context_list = [None for i in range(len(documents))]

    formatted = []
    for n, document in enumerate(documents):
        answer = labels[n]
        system_message, user_message = make_generic_message(document, 
                                                            codebook_list, 
                                                            instruction_dict,
                                                            excluded_sections=excluded_sections,
                                                            meta=meta_list[n],
                                                            context=context_list[n])

        prompt = make_prompt(tokenizer, system_message, user_message, answer)
        # If an "answer" is not provided, `make_prompt` automatically adds the generation token
        # using the tokenizer's defaults, so no need to add those manually.
        eval_prompt = make_prompt(tokenizer, system_message, user_message)
        formatted.append({"text": prompt,
                          "eval_prompt": eval_prompt,
                          "label": answer})

    df = pd.DataFrame(formatted)
    return df



@click.command()
@click.option(
    "--train_dataset_name",
    help="Dataset(s) to use for training (comma-separated for multiple)",
    type=str,
    required=True
)
@click.option(
    "--model_name",
    help="HuggingFace model identifier",
    type=str,
    required=True
)
@click.option(
    "--limit_examples",
    help="Limit number of training examples (for testing)",
    type=int
)
@click.option(
    "--lora_r",
    help="LoRA rank",
    type=int,
    default=8
)
@click.option(
    "--quantization",
    help="Quantization level ('none, '4' or '8')",
    type=str,
    default="4"
)
@click.option(
    "--target_modules",
    help="Which modules to apply LoRA (simple=q_proj,v_proj, all=all linear layers)",
    type=click.Choice(["simple", "all"]),
    default="simple"
)
def fit_model(
    train_dataset_name: str,
    model_name: str,
    limit_examples: Optional[int] = None,
    lora_r: int = 8,
    target_modules: str = "simple",
    quantization="none"
) -> None:
    """Fine-tune a language model on codebook classification using LoRA.
    
    Example usage:
    python fine_tune_codebook.py \
        --model_name mistralai/Mistral-7B-Instruct-v0.2 \
        --train_dataset_name ccc,manifestos \
    """
    #model_config = get_model_specific_config(model_name)

    model = load_model(model_name, quantization=quantization)
    model_type = model_name.split("/")[1]

    # set up tokenizer
    tokenizer = load_tokenizer(model_name)
    tokenizer.padding_side = "right" 

    if tokenizer.pad_token_id is None:
        #tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token = tokenizer.unk_token
    if tokenizer.pad_token_id is None and 'llama' in model_name.lower():
        # weird, but it's what the example code does
        # https://github.com/meta-llama/llama-recipes/blob/2f72bcec0d0c276e1c7304441a537eec3baf17f6/src/llama_recipes/finetuning.py#L187
        tokenizer.pad_token_id = tokenizer.eos_token_id
        # ... but then it never learns to stop the generation

    if target_modules == "simple":
        target_modules_actual = ["q_proj", "v_proj"]
    elif target_modules == "all":
        target_modules_actual =  ['q_proj','k_proj','v_proj','o_proj','gate_proj','down_proj','up_proj','lm_head']

    if re.search(",", train_dataset_name):
        # Train on multiple datasets
        train_dataset_name_list = train_dataset_name.split(",")
        train_df_list = []
        for i in train_dataset_name_list:
            train_codebook_list, train_instruction_dict = parse_new_codebook_format(i)
            train_df = pd.read_csv(f"{TRAIN_DEV_TEST_DIR}/{i}_train.csv")
            train_df_list.append(df_to_docs(train_df, train_codebook_list, train_instruction_dict, tokenizer=tokenizer))
        train = pd.concat(train_df_list)
    else:
        train_codebook_list, train_instruction_dict = parse_new_codebook_format(train_dataset_name)
        train_df = pd.read_csv(f"{TRAIN_DEV_TEST_DIR}/{train_dataset_name}_train.csv")
        train = df_to_docs(train_df, train_codebook_list, train_instruction_dict, tokenizer=tokenizer)


    if limit_examples:
        print("Caution! Limiting examples to ", limit_examples)
        train = train.sample(limit_examples, random_state=1)


    train_dataset = Dataset.from_pandas(train)

    print(f"Training on {train_dataset.shape[0]} examples")

    lora_config = LoraConfig(
        r=lora_r,
        target_modules=target_modules_actual,
        task_type=TaskType.CAUSAL_LM,
        lora_alpha=lora_r, # use rank = alpha for now
        lora_dropout=0.05,
        bias="none",
    )

    model.gradient_checkpointing_enable()
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # DOESN'T WORK --> response_template = "\n[/INST]"
    # Manually add the token IDs for the response template
    # (didn't work giving the [/INST] token directly)
    # tokenizer(response_template, return_tensors="pt")['input_ids']

    if 'mistral' in model_name.lower():
        print("Using Mistral completion tokens")
        completion_tokens = "[/INST]"
        #completion_tokens = tokenizer("\n[/INST]", return_tensors="pt", add_special_tokens=False)['input_ids'][0][2:]
    elif 'olmo' in model_name.lower():
        print("Using Olmo completion tokens")
        completion_tokens = "<|assistant|>"
    elif 'llama' in model_name.lower():
        print("Using Llama completion tokens")
        completion_tokens = "<|start_header_id|>assistant<|end_header_id|>"

    print(completion_tokens)
    collator = DataCollatorForCompletionOnlyLM(completion_tokens, tokenizer=tokenizer)

    if re.search("manifestos", train_dataset_name):
        per_device_train_batch_size = 1
        gradient_accumulation_steps = 32
    else:
        per_device_train_batch_size = 2
        gradient_accumulation_steps = 16



    config={"train_dataset": train_dataset,
        "model": model,
        "lora_r": lora_r,
        "limit_examples": limit_examples,
        "target_modules": target_modules,
        "per_device_train_batch_size": per_device_train_batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "warmup_steps": 1,
        "learning_rate": 3e-5,
        "num_train_epochs": 1}
    
    lora_save_name = f"lora_model={model_type}_dataset={train_dataset_name}_rank={lora_r}_modules={target_modules}_limit={limit_examples}"
    today = datetime.datetime.today().strftime('%Y-%m-%d-%H')
    run_id = lora_save_name + "_" + today

    if USE_WANDB:
        wandb.init(project="codebook_lora", 
                   config=config,
                   id=run_id)
        report_to = "wandb"
    else:
        report_to = "none"

    training_args = SFTConfig(
            per_device_train_batch_size = config['per_device_train_batch_size'],
            gradient_accumulation_steps = config['gradient_accumulation_steps'],
            warmup_steps = 1,
            learning_rate = config['learning_rate'],
            num_train_epochs = config['num_train_epochs'],
            warmup_ratio = 0.05,
            fp16 = not torch.cuda.is_bf16_supported(),
            bf16 = torch.cuda.is_bf16_supported(),
            logging_steps = 5,
            output_dir = "outputs",
            optim = "paged_adamw_8bit",
            seed = 3408,
            max_seq_length = 16000,
            dataset_text_field = "text",
            report_to=report_to
        )
    
    trainer = SFTTrainer(
        model = model,
        train_dataset = train_dataset,
        tokenizer = tokenizer,
        data_collator=collator,
        args = training_args
    )

    # try to make it deterministic
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    trainer.train()
    wandb.finish()

    # save just the lora weights
    model_dir = f"{FINETUNED_MODELS_DIR}/{lora_save_name}"
    trainer.model.save_pretrained(model_dir)
    print(f"Model saved to {model_dir}")



    ## Now 

## TESTING -- NOT RUN
# This code verifies that the instruction masking works correctly
#
# example = tokenizer(train_dataset[0]["text"], return_tensors="pt")
# example = {"input_ids": example["input_ids"][0], "attention_mask": example["attention_mask"][0]}
# 
# collated = collator([example])
# collated['labels'].numpy().tolist()
# 
# labels = collated["labels"][0].cpu()
# labels = torch.where(labels != -100, labels, tokenizer.pad_token_id)
# 
# decoded_labels = tokenizer.batch_decode(labels)
# decoded_labels


if __name__ == "__main__":
    fit_model()
    
    #fit_model(train_dataset_name="bfrs", 
    #         model_name = "mistralai/Mistral-6B-Instruct-v0.2",
    #         limit_examples=51, 
    #         lora_r=17, 
    #         target_modules="all", 
    #         quantization="5")
    
    #model_name = "mistralai/Mistral-7B-Instruct-v0.2"