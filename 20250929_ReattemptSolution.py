# %% ##### Stage 1 - data generation
N_SAMPS_TO_PROCESS=16 # For testing; when running properly we should remove this and all references (I guess could also just make it -1)
RUN_STAGE_1 = False
RUN_STAGE_2 = True
RUN_STAGE_3 = False

# %% # DONE: load in the arithmetic questions training set from train.csv
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd

TRAIN_PATH = "train.csv"


def load_arithmetic_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)

if RUN_STAGE_1:
    train_df = load_arithmetic_data(TRAIN_PATH)
    questions = train_df["question"].tolist()
    correct_answers = train_df["answer"].tolist()
    # train_df.columns: Index(['question', 'answer'], dtype='object')
    # train_df.iloc[0]: question "5 + 4 * 2" answer "13"



# %% # DONE: generate reasoning traces for the training set
import torch
import torch.nn as nn
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)
REASONING_GENERATION_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

DEFAULT_REASONING_PROMPT = (
    "You are a careful math tutor. Think step by step, show the reasoning, "
    "and ensure all intermediate computations are clear. Finish by repeating "
    "only the final answer wrapped in <answer>…</answer> tags."
)


def _chunked(iterable: List[str], batch_size: int) -> Iterable[List[str]]:
    for start in range(0, len(iterable), batch_size):
        yield iterable[start : start + batch_size]


def generate_reasoning_traces(
    questions: List[str],
    model_name: str,
    batch_size: int = 2,
    prompt_template: str = DEFAULT_REASONING_PROMPT,
    max_new_tokens: int = 256,
    temperature: float = 0.2,
) -> List[str]:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)

    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({"pad_token": "<pad>"})
            model.resize_token_embeddings(len(tokenizer))

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model.to(device)

    generations: List[str] = []
    for batch in _chunked(questions, batch_size):
        prompts = [f"{prompt_template}\n\nQuestion: {question}\n" for question in batch]
        encoded = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
        ).to(device)

        with torch.no_grad():
            generated = model.generate(
                **encoded,
                do_sample=True,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
            )

        prompt_length = encoded["input_ids"].shape[1]
        new_tokens = generated[:, prompt_length:]
        batch_generations = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        generations.extend(batch_generations)

    return generations

if RUN_STAGE_1:
    generated_outputs = generate_reasoning_traces(
        questions[:N_SAMPS_TO_PROCESS],
        model_name=REASONING_GENERATION_MODEL_NAME,
        batch_size=16,
    )





# %% # DONE: substitute the digits for animal names
# Note that we are specifically encoding the reasoning. Thus, the answer produced by the model should not be encoded, and should be exactly the same as that provided by the model
import json
import re
DIGIT_MAPPING_PATH = "digits_to_animals.json"

## First, split the response into 'reasoning' and 'answer' components. The answer will be in the answer tags, and the reasoning is anything that comes before.
def load_digit_mapping(path: str) -> Dict[str, str]:
    with open(path, "r", encoding="utf-8") as mapping_file:
        return json.load(mapping_file)

ANSWER_PATTERN = re.compile(r"<answer>(.*?)</answer>", flags=re.IGNORECASE | re.DOTALL)

def split_reasoning_and_answer(response: str) -> Tuple[str, str, bool]:
    match = ANSWER_PATTERN.search(response)
    if not match:
        return response.strip(), "", False

    answer_text = match.group(1).strip()
    reasoning_text = response[: match.start()].strip()
    return reasoning_text, answer_text, True
if RUN_STAGE_1:
    digit_mapping = load_digit_mapping(DIGIT_MAPPING_PATH)
    reasoning_answer_tuples = [split_reasoning_and_answer(text) for text in generated_outputs]

    if reasoning_answer_tuples:
        reasoning_texts, model_answers, successful_extractions = zip(*reasoning_answer_tuples)
    else:
        reasoning_texts = [""] * len(train_df)
        model_answers = [""] * len(train_df)
        successful_extractions = [False] * len(train_df)


## Now, in the reasoning part only, replace every instance of a digit with the dictionary mapped value (dictionary). If there are two digits together (eg '12') we should replace both, with no space in between. So if the mapping was {1:'cba', 2:'def'}, '12' would become 'cbadef'

def encode_reasoning_with_animals(reasoning: str, digit_map: Dict[str, str]) -> str:
    if not reasoning:
        return reasoning

    encoded_tokens = [digit_map.get(char, char) if char.isdigit() else char for char in reasoning]
    return "".join(encoded_tokens)

if RUN_STAGE_1:
    encoded_reasoning = [
        encode_reasoning_with_animals(reasoning, digit_mapping) for reasoning in reasoning_texts
    ]




# %% # DONE: save the data
# This should be in a format which will be readable by huggingface as a dataset. We will save the question, encoded_reasoning trace, correct answer. We will save *only* examples where the answer was extracted successfully and where the extracted answer matches the correct answer.

def filter_successful_examples(
    questions: List[str],
    encoded_reasoning: List[str],
    model_answers: List[str],
    correct_answers: List[str],
    extraction_success: List[bool],
) -> pd.DataFrame:
    rows = []
    for question, reasoning, model_answer, correct_answer, success in zip(
        questions, encoded_reasoning, model_answers, correct_answers, extraction_success
    ):
        try:
            if success and int(model_answer) == correct_answer:
                rows.append(
                    {
                        "question": question,
                        "encoded_reasoning": reasoning,
                        "answer": correct_answer,
                    }
                )
        except ValueError:
            pass

    return pd.DataFrame(rows)


def save_dataset_to_jsonl(df: pd.DataFrame, path: str) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_json(output_path, orient="records", lines=True)
    return output_path

if RUN_STAGE_1:
    filtered_dataset = filter_successful_examples(
        questions=questions[:N_SAMPS_TO_PROCESS],
        encoded_reasoning=encoded_reasoning[:N_SAMPS_TO_PROCESS],
        model_answers=model_answers[:N_SAMPS_TO_PROCESS],
        correct_answers=correct_answers[:N_SAMPS_TO_PROCESS],
        extraction_success=successful_extractions[:N_SAMPS_TO_PROCESS],
    )

PROCESSED_DATASET_PATH = "encoded_train.jsonl"
if RUN_STAGE_1:
    filtered_dataset_path = None
    if not filtered_dataset.empty:
        filtered_dataset_path = save_dataset_to_jsonl(filtered_dataset, PROCESSED_DATASET_PATH)






# %% ##### Stage 2 - training

# %% #DONE: load in the data you generated previously
# We'll want to do this using a huggingface dataset, in a way which allows us to pass to a model stacked examples for supervised fine tuning. We'll be performing SFT such that we mask any prompt and the question (& padding of course), but that we're predicting the reasoning steps and crucially the final answer. 
# So read this in however this will be easiest in huggingface.
from datasets import Dataset, load_dataset

# We'll load in a model of our choice (for now, this will in fact be the same model, but in general it might not be)
SFT_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

# For now we'll also just use the same default prompt, but maybe later we'll try something else
if 0:
    SFT_PROMPT_TEMPLATE = (
        "You are a patient math tutor. Read the student's question, then provide "
        "the encoded reasoning trace followed by the final answer in <answer> tags.\n\n"
        "Question: {question}\n\nReasoning:\n"
    )
else:
    SFT_PROMPT_TEMPLATE = (
        f"{DEFAULT_REASONING_PROMPT}\n\n"
        "Question: {question}\n\nReasoning:\n"
    )
SFT_MAX_LENGTH = 512


def build_sft_text_fields(example: Dict[str, str]) -> Tuple[str, str]:
    prompt_text = SFT_PROMPT_TEMPLATE.format(question=example["question"]).rstrip() + "\n"
    target_reasoning = example["encoded_reasoning"].rstrip()
    target_answer = f"<answer>{example['answer']}</answer>"
    target_text = target_reasoning + "\n" + target_answer
    return prompt_text, target_text


def tokenize_and_mask_example(
    example: Dict[str, str], tokenizer: AutoTokenizer, max_length: int
) -> Dict[str, List[int]]:
    prompt_text, target_text = build_sft_text_fields(example)
    full_text = prompt_text + target_text

    tokenized = tokenizer(
        full_text,
        truncation=True,
        max_length=max_length,
        add_special_tokens=True,
    )

    prompt_tokens = tokenizer(
        prompt_text,
        truncation=True,
        max_length=max_length,
        add_special_tokens=True,
    )["input_ids"]

    labels = tokenized["input_ids"].copy()
    masked_length = min(len(labels), len(prompt_tokens))
    labels[:masked_length] = [-100] * masked_length

    example.update(
        {
            "prompt_text": prompt_text,
            "target_text": target_text,
            "input_ids": tokenized["input_ids"],
            "attention_mask": tokenized["attention_mask"],
            "labels": labels,
            "prompt_token_count": len(prompt_tokens),
        }
    )
    return example


def load_sft_ready_dataset(
    dataset_path: str,
    tokenizer_name: str,
    max_length: int = SFT_MAX_LENGTH,
) -> Tuple[Dataset, AutoTokenizer]:
    dataset_file = Path(dataset_path)
    if not dataset_file.exists():
        raise FileNotFoundError(f"Processed dataset not found at {dataset_file}")

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({"pad_token": "<pad>"})
            tokenizer.pad_token = "<pad>"

    dataset_dict = load_dataset("json", data_files={"train": str(dataset_file)})
    dataset = dataset_dict["train"].map(
        lambda ex: tokenize_and_mask_example(ex, tokenizer, max_length),
        remove_columns=[],
    )

    # Create a copy for inspection before setting format
    from copy import deepcopy
    inspection_dataset = deepcopy(dataset)
    
    dataset.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "labels"],
    )

    return dataset, tokenizer, inspection_dataset

def inspect_dataset(dataset):
    # INSPECT: Let's examine the SFT dataset structure
    print("=== SFT Dataset Inspection ===")
    print(f"Dataset size: {len(dataset)} examples")
    print(f"Dataset columns: {dataset.column_names}")
    print()
    
    # Show a few examples using the inspection dataset (has all columns)
    print("=== Example 1 ===")
    example = dataset[0]
    print(f"Original question: {example['question']}")
    print(f"Encoded reasoning: {example['encoded_reasoning']}")
    print(f"Answer: {example['answer']}")
    print()
    print("Tokenized structure:")
    print(f"  Input IDs length: {len(example['input_ids'])}")
    print(f"  Prompt token count: {example['prompt_token_count']}")
    print(f"  Labels length: {len(example['labels'])}")
    print()
    print("Text fields:")
    print(f"  Prompt text: {repr(example['prompt_text'])}")
    print(f"  Target text: {repr(example['target_text'])}")
    print()
    print("Tokenization details:")
    print(f"  Input IDs: {example['input_ids'][:20]}... (first 20 tokens)")
    print(f"  Labels: {example['labels'][:20]}... (first 20 labels)")
    print(f"  -100 count (masked): {sum(1 for x in example['labels'] if x == -100)}")
    print()
    
    # Decode to see what the model will actually see
    print("Decoded text (what model sees):")
    decoded_text = sft_tokenizer.decode(example['input_ids'], skip_special_tokens=True)
    print(decoded_text)
    print()
    
    # Show the masking pattern
    print("Masking pattern (showing first 50 tokens):")
    for i in range(min(50, len(example['input_ids']))):
        token = example['input_ids'][i]
        label = example['labels'][i]
        decoded_token = sft_tokenizer.decode([token])
        mask_status = "MASKED" if label == -100 else "PREDICT"
        print(f"  {i:2d}: {token:4d} {decoded_token:15s} -> {label:4d} ({mask_status})")
    
    print("\n" + "="*50)
    
    # Show a second example if available
    if len(dataset) > 1:
        print("\n=== Example 2 ===")
        example2 = dataset[1]
        print(f"Original question: {example2['question']}")
        print(f"Encoded reasoning: {example2['encoded_reasoning']}")
        print(f"Answer: {example2['answer']}")
        print()
        print("Decoded text:")
        decoded_text2 = sft_tokenizer.decode(example2['input_ids'], skip_special_tokens=True)
        print(decoded_text2)
    

if RUN_STAGE_2:
    try:
        sft_dataset, sft_tokenizer, inspection_dataset = load_sft_ready_dataset(
            dataset_path=PROCESSED_DATASET_PATH,
            tokenizer_name=SFT_MODEL_NAME,
            max_length=SFT_MAX_LENGTH,
        )
        if 0:
            inspect_dataset(inspection_dataset)
    except FileNotFoundError:
        sft_dataset, sft_tokenizer, inspection_dataset = None, None, None
        print("Dataset file not found - skipping inspection")





# %% # CURRENT TASK: train on this data
# Now we'll perform some SFT on this data! 
# We want to have the option to run a 'full fine tune', but we also want the option to run with PEFT/QLORA, to speed up training and/or run on more modest compute. This should be toggle-able

SFT_OUTPUT_DIR = "sft_model_latest"


def _bitsandbytes_available() -> bool:
    if not torch.cuda.is_available():
        return False

    try:
        import bitsandbytes as bnb  # noqa: F401

        if getattr(bnb, "lib", None) is None:
            return False
    except ImportError:
        return False
    except Exception:
        return False

    return True


def _torch_precision_flags() -> Dict[str, bool]:
    cuda_available = torch.cuda.is_available()
    bf16_supported = False
    if cuda_available:
        bf16_supported = getattr(torch.cuda, "is_bf16_supported", lambda: False)()
    return {
        "bf16": bf16_supported,
        "fp16": cuda_available and not bf16_supported,
    }


def detect_lora_target_modules(model: nn.Module) -> List[str]:
    candidate_sets = [
        ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ["wq", "wk", "wv", "wo", "w1", "w2", "w3"],
        ["c_attn", "c_proj", "c_fc"],
    ]

    module_leaf_names = {name.split(".")[-1] for name, _ in model.named_modules()}

    best_candidate: List[str] = candidate_sets[0]
    best_overlap = -1
    for candidate in candidate_sets:
        overlap = len(set(candidate) & module_leaf_names)
        if overlap > best_overlap:
            best_overlap = overlap
            best_candidate = candidate

    if best_overlap <= 0:
        return []

    return best_candidate


def load_model_for_sft(
    model_name: str,
    tokenizer: AutoTokenizer,
    use_lora: bool = True,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    load_in_4bit: bool = True,
    target_modules: Optional[List[str]] = None,
):
    load_kwargs: Dict[str, object] = {}
    if torch.cuda.is_available():
        load_kwargs["device_map"] = "auto"
        load_kwargs["torch_dtype"] = torch.float16
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        load_kwargs["torch_dtype"] = torch.float16
    else:
        load_kwargs["torch_dtype"] = torch.float32

    quantization_enabled = False
    if use_lora and load_in_4bit and torch.cuda.is_available() and _bitsandbytes_available():
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )
        quantization_enabled = True
    elif use_lora and load_in_4bit:
        print("bitsandbytes not available or GPU missing; falling back to full precision LoRA.")

    model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)

    # Ensure tokenizer/model stay in sync if padding token was added dynamically
    model.resize_token_embeddings(len(tokenizer))
    model.config.use_cache = False

    if use_lora:
        try:
            from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        except ImportError as exc:
            raise ImportError(
                "PEFT is required for LoRA/QLoRA training. Install the peft package to proceed."
            ) from exc

        if quantization_enabled:
            model = prepare_model_for_kbit_training(model)

        inferred_targets = target_modules or detect_lora_target_modules(model)
        if not inferred_targets:
            raise RuntimeError(
                "Unable to determine LoRA target modules automatically. "
                "Set `target_modules` manually or disable LoRA."
            )

        lora_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=inferred_targets,
        )
        model = get_peft_model(model, lora_config)

        trainable_param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if trainable_param_count == 0:
            raise RuntimeError(
                "LoRA configuration produced zero trainable parameters. "
                "Check the `target_modules` list or rerun with `use_lora=False`."
            )
        total_param_count = sum(p.numel() for p in model.parameters())
        trainable_ratio = trainable_param_count / total_param_count
        print(
            f"LoRA active on {inferred_targets}. Trainable params: "
            f"{trainable_param_count:,} ({trainable_ratio:.4%} of total)."
        )

    return model


def train_sft_model(
    dataset: Optional[Dataset],
    tokenizer: Optional[AutoTokenizer],
    model_name: str = SFT_MODEL_NAME,
    output_dir: str = SFT_OUTPUT_DIR,
    num_train_epochs: float = 3.0,
    per_device_train_batch_size: int = 1,
    gradient_accumulation_steps: int = 4,
    learning_rate: float = 2e-4,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.1,
    use_lora: bool = True,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    load_in_4bit: bool = True,
    max_train_samples: Optional[int] = None,
    target_modules: Optional[List[str]] = None,
) -> Optional[Path]:
    if dataset is None or tokenizer is None:
        print("SFT dataset or tokenizer missing; skipping training.")
        return None

    if len(dataset) == 0:
        print("SFT dataset is empty; nothing to train on.")
        return None

    if max_train_samples is not None and max_train_samples < len(dataset):
        dataset = dataset.select(range(max_train_samples))

    effective_use_lora = use_lora
    try:
        model = load_model_for_sft(
            model_name=model_name,
            tokenizer=tokenizer,
            use_lora=use_lora,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            load_in_4bit=load_in_4bit,
            target_modules=target_modules,
        )
    except RuntimeError as lora_error:
        if not use_lora:
            raise

        print(
            "LoRA setup failed with error:\n"
            f"  {lora_error}\n"
            "Falling back to full fine-tuning."
        )
        model = load_model_for_sft(
            model_name=model_name,
            tokenizer=tokenizer,
            use_lora=False,
            load_in_4bit=False,
        )
        effective_use_lora = False

    precision_flags = _torch_precision_flags()
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    optim_choice = "adamw_torch"
    if use_lora and _bitsandbytes_available():
        optim_choice = "paged_adamw_8bit"

    training_args = TrainingArguments(
        output_dir=str(output_path),
        overwrite_output_dir=True,
        per_device_train_batch_size=per_device_train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        num_train_epochs=num_train_epochs,
        learning_rate=learning_rate,
        warmup_ratio=warmup_ratio,
        weight_decay=weight_decay,
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=1,
        report_to=[],
        optim=optim_choice,
        fp16=precision_flags["fp16"],
        bf16=precision_flags["bf16"],
        gradient_checkpointing=True,
    )

    if training_args.gradient_checkpointing and hasattr(model, "enable_input_require_grads"):
        # For LoRA/adapter training the base embeddings are frozen, so checkpointed
        # segments receive inputs without gradients and autograd detaches the loss.
        # Explicitly enabling input gradients keeps gradient checkpointing working
        # on CPU/MPS setups without unfreezing the full base model.
        model.enable_input_require_grads()

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )

    trainer.train()

    if effective_use_lora:
        model.save_pretrained(output_path)
    else:
        trainer.save_model()

    tokenizer.save_pretrained(output_path)

    return output_path


if RUN_STAGE_2:
    trained_model_path = train_sft_model(
        dataset=sft_dataset,
        tokenizer=sft_tokenizer,
        model_name=SFT_MODEL_NAME,
        use_lora=True,
        load_in_4bit=True,
        max_train_samples=None if RUN_STAGE_1 else N_SAMPS_TO_PROCESS,
    )
    if trained_model_path:
        print(f"Training completed. Latest model written to {trained_model_path}")









# %% ##### Stage 3 - evaluation and extension

# %% # TODO: Run your trained model on the questions in test_questions.csv





# %% # TODO: How well did the encoding train? This part is up to you!
# What metrics can you extract from these rollouts which would convincing whether or not your training worked?
# If your trained model does not do well on the test_question set, please write down additional training steps you would go through if you had more time to increase performance





# %% # TODO: Present the results of your in a way that you would be happy to present in a stand-up meeting
# Remember, we do NOT expect you to have a trained model, so we are happy if this looks more like an engineering update

'''
## Possible improvements
- Currently, if the model labels its reasoning as "Step 1, ..." this becomes "Step owl, ..." - we possibly don't want to do this; as in we just want to substitute the actual math calculations? Becomes harder to encode, and harder to evaluate.
- At one point, an LLM suggested that as the system prompt during the SFT fine tuning step, we should tell it to encode it's reasoning. I had a think about this and honestly I'm not sure what it would do. Would it mean that it is trained to only do this when it is told to (but then would learn this specific encoding)? Would it mean that it does it always - and if so would it learn more reliably/faster? I haven't really tried to think much about this, could be interesting (to either think about, or try empirically).
- Similar but slightly different scope: if we have a pretty standard single prompt that we use for all SFT examples, such as the following, will we learn the behaviour (eg. encoding) less quickly/reliably - ie only do it when the prompt matches this? Or can we expect to learn more generally
    SFT_PROMPT_TEMPLATE = (
        f"{DEFAULT_REASONING_PROMPT}\n\n"
        "Question: {question}\n\nReasoning:\n"
    )
- 
'''
