import re
import os
import random
from typing import List, Optional, Union
from tqdm import tqdm

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, AutoTokenizer

from paths import CODEBOOK_DIR


def load_model(model_name: str, 
               quantization: str = "4"):
    """
    Load the model with the specified model name and quantization level.

    Handles the case where the GPU does not support bfloat16.

    Parameters
    ----------
    model_name : str
        The Huggingface model name to load, e.g. "mistralai/Mistral-7B-Instruct-v0.2"
    quantization : str
        The quantization level to use. Either "4" or "8".

    Returns
    -------
    model : Huggingface model
    """
    # check if the GPU supports bfloat16
    if not torch.cuda.is_available():
        print("No GPU detected. Using float16 for model computation.")
        compute_type = torch.float16
    if torch.cuda.is_available():
        if torch.cuda.get_device_capability(0)[0] < 8:
            print("This GPU does not support bfloat16. Using float16 instead.")
            compute_type = torch.float16
        else:
            print("Using bfloat16 for model computation.")
            compute_type = torch.bfloat16

    if quantization == "4":
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_type, 
        )
    elif quantization == "8":
        bnb_config = BitsAndBytesConfig(
            load_in_8bit=True,
            bnb_8bit_compute_dtype=compute_type,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            attn_implementation="eager",
            torch_dtype=compute_type,
            trust_remote_code=True,
            device_map="auto",
        ) 
        model.config.use_cache = False
        return model
    
    if 'Phi' in model_name:
        # don't use flash attention for phi models
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            trust_remote_code=True,
            use_flash_attention_2=False  # Add this line
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            attn_implementation="eager",
            trust_remote_code=True
        )
    model.config.use_cache = False
    return model

def load_tokenizer(model_name):
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    #tokenizer.padding_side = 'right'
    return tokenizer



def parse_manifestos(fn: str, 
                     party_info_df: pd.DataFrame):
    """
    Parse the manifestos into a DataFrame with the following columns:
    - party
    - text
    - meta
    - context

    Parameters
    ----------
    fn : str
        The filename of the manifesto to parse.
    party_info_df : DataFrame
        A DataFrame containing the party information, download from the Manifesto Project.
    
    Returns
    -------
    df : DataFrame
        A DataFrame containing the parsed manifesto, with one row per quasi-sentence.
    """
    # get the filename itself, not the dirs
    fn_last = os.path.basename(fn)
    party_id, _ = fn_last.split("_")
    party_info = party_info_df[party_info_df['party'] == int(party_id)].to_dict("records")[0]
    df = pd.read_csv(fn)
    if 'text' not in df.columns:
        df['text'] = df['content']
        del df['content']
    # The "text" field contains a sentence or "quasi-sentence" from the manifesto.
    # We need to go through each and add the previous sentence to a new "context"
    # field. If the previous text is a sentence fragment, we need to keep going back
    # until we find a period.
    df = df.reset_index(drop=True)
    df['meta'] = f"an excerpt from a political party in {party_info['countryname']}."

    df['context'] = ""
    for n, row in df.iterrows():
        if n == 0:
            df.at[n, 'context'] = ""
            continue
        elif n == 1:
            previous_text = df.at[n-1, 'text']
        else:
            # get two previous texts
            previous_text = df.at[n-2, 'text'] + " " + df.at[n-1, 'text']
        df.at[n, 'context'] = previous_text
    return df



def make_prompt_llama3(system_message, user_message, answer=""):
    """
    DEPRECATED: use the transformer tokenizer instead.
    """
    prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>
{system_message}<|eot_id|><|start_header_id|>user<|end_header_id|>

{user_message}<|eot_id|><|start_header_id|>assistant<|end_header_id|>
Answers
-------
{answer}"""
    return prompt


def make_prompt_mistral_llama2(system_message, user_message, answer=""):
    prompt = f"""[INST]
<<SYS>>
{system_message}

<</SYS>>
{user_message}

---------
[/INST]
Label: {answer}"""
    return prompt


def make_prompt_phi3(system_message, user_message, answer=""):
    prompt = f"""<|user|>
{system_message}

----------------

{user_message}

----------------
<|assistant|>
Label: {answer}"""
    return prompt


def make_prompt_openai(system_message, user_message, answer=""):
    prompt = [{"role": "system", "content": system_message},
              {"role": "user", "content": user_message}]
    return prompt


def parse_new_codebook_format(dataset, codebook_dir=CODEBOOK_DIR):
    if dataset == "ccc":
        codebook_file = os.path.join(codebook_dir, "ccc_codebook_new_format.txt")
    elif dataset == "bfrs":
        codebook_file = os.path.join(codebook_dir, "bfrs_codebook_new_format.txt")
    elif dataset == "manifestos":
        codebook_file = os.path.join(codebook_dir, "manifesto_codebook_new_hand.txt")
    else:
        raise ValueError("Invalid dataset. Must be one of 'ccc' or 'bfrs'")
    with open(codebook_file, "r", encoding="utf-8") as f:
        codebook = f.read()

    #print(f"Codebook length: {len(codebook.split(' '))} whitespace words")

    instructions, codebook = codebook.split("### Categories ###")
    instructions = instructions.strip().replace("### Instructions ###", "").strip()
    instructions = instructions.split("\n")
    instruction_dict = {}
    for line in instructions:
        key, value = line.split(":", 1) # only split on the first colon
        if value.strip():
            instruction_dict[key.strip()] = value.strip()

    codebook = codebook.split("\n\n")

    codebook_list = []
    for section in codebook:
        try:
            section_list = section.strip().split("\n")
            section_dict = {"Category": section_list[0].strip()}
            for line in section_list[1:]:
                line = line.strip()
                if line.startswith("--") or not line:
                        continue
                key, value = line.split(":", 1) # only split on the first colon
                if value.strip():
                    section_dict[key.strip()] = value.strip()
        except ValueError:
            print(section)
        codebook_list.append(section_dict)
    codebook_list = [i for i in codebook_list if "Label" in i.keys()]
    return codebook_list, instruction_dict

#codebook_list, instruction_dict = parse_new_codebook_format("ccc_codebook_new_format.txt")

def make_prompt_old(model_type, system_message, user_message, answer=""):
    if model_type == "llama3":
        return make_prompt_llama3(system_message, user_message, answer)
    elif model_type == "mistral" or model_type == "llama2":
        return make_prompt_mistral_llama2(system_message, user_message, answer)
    elif model_type == "phi3":
        return make_prompt_phi3(system_message, user_message, answer)
    elif model_type == "openai":
        return make_prompt_openai(system_message, user_message, answer)
    else:
        raise ValueError("Invalid model type. Must be one of 'llama3', 'mistral", "llama2', 'phi3', or 'openai'")

def make_prompt(tokenizer, system_message, user_message, answer=""):
    if answer:
        prompt = tokenizer.apply_chat_template([{"role": "system", "content": system_message},
                                {"role": "user", "content": user_message},
                                {"role": "assistant", "content": f"{answer}"}],
                                tokenize=False,
                                add_generation_prompt=False)
    else:
        prompt = tokenizer.apply_chat_template([{"role": "system", "content": system_message},
                                {"role": "user", "content": user_message}],
                                tokenize=False,
                                add_generation_prompt=True)
    return prompt

def make_generic_message(document, codebook_list, instruction_dict, 
                         context=None,
                         meta=None,
                         excluded_sections=[],
                         task_order="codebook_first"
                         ):
    """
    Given an input document, codebook, and instruction dictionary, return a system message and user message.

    Parameters
    ----------
    document : str
        The input document to be categorized.
    codebook_list : list
        A list of dictionaries, each containing the category information.
    instruction_dict : dict
        A dictionary containing the instruction information.
    in_context : str
        Not implemented
    excluded_sections : list
        A list of sections to exclude from the output message. Used for ablation studies.
    task_order : str
        Either "document_first" or "codebook". Determines the order of the prompt
    """

    category_list = []
    for section in codebook_list:
        # get the keys that match the included_sections
        sub_section = {k: v for k, v in section.items() if k not in excluded_sections}
        sub_section = '\n'.join([f"{k}: {v}" for k, v in sub_section.items()]).strip()
        category_list.append(sub_section)
    categories = '\n\n'.join(category_list).strip()

    if context:
        context_str = f"\n\nTo provide some context for your coding, here's the previous passage: \"{context}\"."
    else:
        context_str = ""

    if meta:
        meta_str = f"\n\nThe following is {meta}."
    else:
        meta_str = ""

    system_message = f"""Instructions: {instruction_dict['Instruction']}\nTask Type: {instruction_dict['Task']}"""
    if task_order == "codebook_first":
        user_message = f"""Categories:\n{categories}{context_str}{meta_str}\n\nDocument: {document}"""
    elif task_order == "document_first":
        user_message = f"""Document: {document}{context_str}\n\n{meta_str}Instructions: {instruction_dict['Instruction']}\nTask Type: {instruction_dict['Task']}\n\nCategories:\n{categories}"""
    else:
        raise ValueError("Invalid task_order. Must be one of 'document_first' or 'codebook_first'")

    if "Output Reminder" not in excluded_sections:
        user_message = user_message + "\n\n" + instruction_dict['Output Reminder']
    
    return system_message, user_message

#make_generic_message("We support them", codebook_list=codebook_list, 
#                     instruction_dict=instruction_dict, 
#                    context="The troops are important", 
#                    meta="a Canadian manifesto")

def make_generic_message_old(document, codebook, instruction_dict):
    system_message = f"Instructions: {instruction_dict['Instruction']}\n\nCategories:\n{codebook}"
    user_message = f"Document: {document}"
    return system_message, user_message



def call_llm(prompt, model, tokenizer, max_new_tokens=100,
             constrained_generation=1.0, use_custom_terminators=False,
             do_sample=False, temperature=1.0, top_p=1.0, seed=None):
    """
    Call the basic LLM model with the prompt, return the generated text.

    do_sample/temperature/top_p: when do_sample=True, enables sampling instead
    of greedy decoding -- needed for generating diverse synthetic data when the
    same prompt template is called multiple times (otherwise greedy decoding
    returns identical output every call). Default (do_sample=False) preserves
    original deterministic behavior for eval/classification use cases where
    determinism is desired.
    seed: optional per-call seed for reproducible-but-distinct sampling.
    """
    terminators = []
    if use_custom_terminators:
        terminators = [tokenizer.eos_token_id,
                tokenizer.convert_tokens_to_ids("<|eot_id|>"),
                tokenizer.convert_tokens_to_ids("<|end|>")]
    else:
        terminators = [tokenizer.eos_token_id]
    inputs = tokenizer(prompt, return_tensors="pt",
                       return_token_type_ids=False)
    inputs = inputs.to("cuda")
    prompt_length = len(inputs['input_ids'][0])

    if seed is not None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    with torch.amp.autocast('cuda', enabled=True), torch.no_grad():
        if constrained_generation != 1.0:
            outputs = model.generate(**inputs, 
                                 max_new_tokens=max_new_tokens,
                                 pad_token_id=tokenizer.unk_token_id,
                                 eos_token_id=terminators,
                                 encoder_repetition_penalty=constrained_generation)
        elif do_sample:
            outputs = model.generate(**inputs,
                                 max_new_tokens=max_new_tokens,
                                 pad_token_id=tokenizer.unk_token_id,
                                 eos_token_id=terminators,
                                 do_sample=True,
                                 temperature=temperature,
                                 top_p=top_p)
        else:
            outputs = model.generate(**inputs, 
                                 max_new_tokens=max_new_tokens,
                                 pad_token_id=tokenizer.unk_token_id,
                                 eos_token_id=terminators,
                                 do_sample=False)
    trimmed_outputs = [outputs[0][prompt_length:]]
    text = tokenizer.batch_decode(trimmed_outputs, skip_special_tokens=True)[0] 
    return text

def batch_call_llm(prompts: List[str], 
                   model, 
                   tokenizer,
                   batch_size: int = 4,
                   max_new_tokens: int = 100,
                   constrained_generation: float = 1.0,
                   use_custom_terminators: bool = False,
                   show_progress: bool = True,
                   seed: Optional[int] = None) -> List[str]:
    """
    Batched version of LLM calling with memory management and progress tracking.
    Falls back to batch_size=1 permanently after any OOM error.
    
    Args:
        prompts: List of input prompts to process
        model: HuggingFace model
        tokenizer: HuggingFace tokenizer
        batch_size: Initial number of prompts to process simultaneously
        max_new_tokens: Maximum number of tokens to generate
        constrained_generation: Repetition penalty for constrained generation
        use_custom_terminators: Whether to use additional termination tokens
        show_progress: Whether to show progress bar
        seed: Random seed for reproducibility
        
    Returns:
        List of generated texts corresponding to input prompts
    """
    if len(prompts) == 0:
        return []

    # Set random seed if provided 
    if seed is not None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)

    # Set up terminators
    terminators = [tokenizer.eos_token_id]
    if use_custom_terminators:
        terminators.extend([
            tokenizer.convert_tokens_to_ids("<|eot_id|>"),
            tokenizer.convert_tokens_to_ids("<|end|>")
        ])

    # Initialize tokenizer settings
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Pre-allocate results and track processing
    results = [None] * len(prompts)
    processed_indices = set()

    try:
        # Create iterator over batch starting indices
        indices = range(0, len(prompts), batch_size)
        if show_progress:
            indices = tqdm(indices, total=len(prompts)//batch_size + (1 if len(prompts) % batch_size else 0))

        for batch_start in indices:
            if batch_start in processed_indices:
                continue
                
            batch = prompts[batch_start:batch_start + batch_size]
            try:
                # Tokenize batch
                inputs = tokenizer(batch, 
                                 return_tensors="pt",
                                 padding=True,
                                 truncation=True,
                                 return_token_type_ids=False)
                
                # Move to GPU
                inputs = {k: v.to("cuda") for k, v in inputs.items()}
                
                # Store original lengths for trimming
                prompt_lengths = [len(seq) for seq in inputs['input_ids']]
                
                # Generate with memory optimization context
                with torch.amp.autocast('cuda', enabled=True), torch.no_grad():
                    if constrained_generation != 1.0:
                        outputs = model.generate(
                            **inputs,
                            max_new_tokens=max_new_tokens,
                            pad_token_id=tokenizer.unk_token_id,
                            eos_token_id=terminators,
                            encoder_repetition_penalty=constrained_generation
                        )
                    else:
                        outputs = model.generate(
                            **inputs,
                            max_new_tokens=max_new_tokens,
                            pad_token_id=tokenizer.unk_token_id,
                            eos_token_id=terminators,
                            do_sample=False
                        )
                
                # Trim and decode outputs
                for i, output in enumerate(outputs):
                    trimmed = output[prompt_lengths[i]:]
                    text = tokenizer.decode(trimmed, skip_special_tokens=True)
                    results[batch_start + i] = text
                
                # Mark these indices as processed
                processed_indices.update(range(batch_start, batch_start + len(outputs)))
                
                # Explicit cleanup
                del inputs, outputs
                torch.cuda.empty_cache()
                
            except RuntimeError as e:
                if "out of memory" in str(e):
                    # If OOM occurs, clear memory and reprocess remaining prompts with batch_size=1
                    torch.cuda.empty_cache()
                    print(f"\nOOM error with batch_size={batch_size} at index {batch_start}.")
                    print(f"Switching to batch_size=1 for {len(prompts) - len(processed_indices)} remaining prompts...")
                    
                    # Get indices of unprocessed prompts
                    unprocessed = list(set(range(len(prompts))) - processed_indices)
                    
                    # Process remaining prompts individually
                    remaining_iterator = tqdm(unprocessed) if show_progress else unprocessed
                    for idx in remaining_iterator:
                        try:
                            single_result = batch_call_llm(
                                [prompts[idx]], 
                                model, 
                                tokenizer,
                                batch_size=1,
                                max_new_tokens=max_new_tokens,
                                constrained_generation=constrained_generation,
                                use_custom_terminators=use_custom_terminators,
                                show_progress=False,
                            )
                            results[idx] = single_result[0]
                            processed_indices.add(idx)
                        except RuntimeError as e:
                            if "out of memory" in str(e):
                                raise RuntimeError("OOM error even with batch_size=1")
                            raise e
                    
                    break  # Exit main loop since we've handled remaining prompts
                else:
                    raise e

        # Verify all prompts were processed
        if None in results:
            unprocessed = [i for i, r in enumerate(results) if r is None]
            raise ValueError(f"Some prompts were not processed: indices {unprocessed}")
            
        return results
    
    finally:
        # Ensure memory is cleared even if an error occurs
        torch.cuda.empty_cache()

def batch_call_llm_old(prompts: List[str], 
                   model, 
                   tokenizer,
                   batch_size: int = 4,
                   max_new_tokens: int = 100,
                   constrained_generation: float = 1.0,
                   use_custom_terminators: bool = False,
                   show_progress: bool = True,
                   seed: Optional[int] = None) -> List[str]:
    """
    Batched version of LLM calling with memory management and progress tracking.
    Falls back to batch_size=1 permanently after any OOM error.
    
    Args:
        prompts: List of input prompts to process
        model: HuggingFace model
        tokenizer: HuggingFace tokenizer
        batch_size: Initial number of prompts to process simultaneously
        max_new_tokens: Maximum number of tokens to generate
        constrained_generation: Repetition penalty for constrained generation
        use_terminators: Whether to use additional termination tokens
        show_progress: Whether to show progress bar
        seed: Random seed for reproducibility
        
    Returns:
        List of generated texts corresponding to input prompts
    """

    # Set random seed if provided 
    if seed is not None:
        # Set all relevant random seeds
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        # Some models/tokenizers also use generator objects

    # Set up terminators
    terminators = [tokenizer.eos_token_id]
    if use_custom_terminators:
        terminators.extend([
            tokenizer.convert_tokens_to_ids("<|eot_id|>"),
            tokenizer.convert_tokens_to_ids("<|end|>")
        ])

    results = []
    current_batch_size = batch_size
    
    # Create batches
    num_batches = (len(prompts) + current_batch_size - 1) // current_batch_size
    batches = [prompts[i:i + current_batch_size] for i in range(0, len(prompts), current_batch_size)]
    
    # Progress bar if requested
    batch_iterator = tqdm(batches) if show_progress else batches

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'left'

    try:
        for batch in batch_iterator:
            try:
                # Tokenize batch
                inputs = tokenizer(batch, 
                                 return_tensors="pt",
                                 padding=True,
                                 truncation=True,
                                 return_token_type_ids=False)
                
                # Move to GPU
                inputs = {k: v.to("cuda") for k, v in inputs.items()}
                
                # Store original lengths for trimming
                prompt_lengths = [len(seq) for seq in inputs['input_ids']]
                
                # Generate with memory optimization context
                with torch.amp.autocast('cuda', enabled=True), torch.no_grad():
                    if constrained_generation != 1.0:
                        outputs = model.generate(
                            **inputs,
                            max_new_tokens=max_new_tokens,
                            pad_token_id=tokenizer.unk_token_id,
                            eos_token_id=terminators,
                            encoder_repetition_penalty=constrained_generation
                        )
                    else:
                        outputs = model.generate(
                            **inputs,
                            max_new_tokens=max_new_tokens,
                            pad_token_id=tokenizer.unk_token_id,
                            eos_token_id=terminators,
                            do_sample=False
                        )
                
                # Trim and decode outputs
                batch_results = []
                for i, output in enumerate(outputs):
                    trimmed = output[prompt_lengths[i]:]
                    text = tokenizer.decode(trimmed, skip_special_tokens=True)
                    batch_results.append(text)
                
                results.extend(batch_results)
                
                # Explicit cleanup
                del inputs, outputs
                torch.cuda.empty_cache()
                
            except RuntimeError as e:
                if "out of memory" in str(e):
                    # If OOM occurs, clear memory and reprocess all remaining prompts with batch_size=1
                    torch.cuda.empty_cache()
                    print(f"\nOOM error with batch_size={current_batch_size}. "
                          f"Switching to batch_size=1 for all remaining prompts...")

                    # Get remaining prompts but DON'T include the current batch twice
                    remaining_prompts = [p for b in batch_iterator for p in b]  # Just get the unprocessed prompts

                    # Process all remaining prompts with batch_size=1
                    new_prompts = batch + remaining_prompts
                    for prompt in tqdm(new_prompts):  # Process failed batch + remaining
                        try:
                            single_result = batch_call_llm(
                                [prompt], 
                                model, 
                                tokenizer,
                                batch_size=1,
                                max_new_tokens=max_new_tokens,
                                constrained_generation=constrained_generation,
                                use_custom_terminators=use_custom_terminators,
                                show_progress=False,
                            )
                            results.extend(single_result)
                        except RuntimeError as e:
                            if "out of memory" in str(e):
                                raise RuntimeError("OOM error even with batch_size=1")
                            raise e
                    
                    # Break out of the main loop since we've processed all remaining prompts
                    if len(results) != len(prompts):
                        raise ValueError(f"Got {len(results)} results for {len(prompts)} prompts - this indicates a bug in batching!")
                    return results
                else:
                    raise e
        if len(results) != len(prompts):
            raise ValueError(f"Got {len(results)} results for {len(prompts)} prompts - this indicates a bug in batching!")
        return results
    
    finally:
        # Ensure memory is cleared even if an error occurs
        torch.cuda.empty_cache()



def parse_answers(raw_answers, allowed_labels, be_nice=True):
    """
    Given a list of raw answers, parse them into the allowed labels.

    Parameters
    ----------
    raw_answers : list
        A list of raw answers from the model.
    allowed_labels : list
        A list of allowed labels from the codebook
    be_nice : bool
        Whether to clean up the answers a bit before parsing, specifically by
        converting to uppercase and replacing "\_" with "_".

    Returns
    -------
    parsed_answers : list
        A list of parsed answers.
    """
    parsed_answers = []
    # the answer always starts with "Label:". Take anything after that until a \n"
    # UPDATE: actually not true. Instead, regex for the labels, taking the first one
    label_regex = '|'.join([f"{i}" for i in list(set(allowed_labels))])
    for answer in raw_answers:
        if be_nice:
            if answer is not None:
                answer = re.sub(re.escape("\_"), "_", answer)
                answer = answer.upper()
        try:
            p = re.findall(label_regex, answer)[0]
            parsed_answers.append(p)
        except:
            parsed_answers.append(None)
            #print(answer)
    return parsed_answers


def load_codebook(dataset):
    """
    Load the codebook and instruction dictionary for the specified dataset.
    """
    if dataset == "bfrs":
        codebook_list, instruction_dict = parse_new_codebook_format(dataset)
        with open(CODEBOOK_DIR / "bfrs_codebook_original_format.txt", "r", encoding='utf-8') as f:
            old_codebook = f.read()
    elif dataset == "ccc":
        codebook_list, instruction_dict = parse_new_codebook_format(dataset)
        with open(CODEBOOK_DIR / "ccc_codebook_original_format.txt", "r", encoding='utf-8') as f:
            old_codebook = f.read()
    elif dataset == "manifestos":
        codebook_list, instruction_dict = parse_new_codebook_format(dataset)
        with open(CODEBOOK_DIR / "manifesto_codebook_original.txt", "r", encoding='utf-8') as f:
            old_codebook = f.read()
    else:
        raise ValueError("Invalid dataset. Must be one of 'ccc', 'manifestos, or 'bfrs'")
    return codebook_list, instruction_dict, old_codebook

