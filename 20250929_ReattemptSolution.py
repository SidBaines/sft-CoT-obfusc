# %% ##### Stage 1 - data generation
N_SAMPS_TO_PROCESS=256 # For testing; when running properly we should remove this and all references (I guess could also just make it -1)
RUN_STAGE_1 = False
RUN_STAGE_2 = False
CONTINUE_STAGE_2 = False
RUN_STAGE_3 = True
# %% # DONE: load in the arithmetic questions training set from train.csv
from typing import Dict, Iterable, List, Tuple

import pandas as pd

TRAIN_PATH = "train.csv"


def load_arithmetic_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)

train_df = load_arithmetic_data(TRAIN_PATH)
questions = train_df["question"].tolist()
correct_answers = train_df["answer"].tolist()
# train_df.columns: Index(['question', 'answer'], dtype='object')
# train_df.iloc[0]: question "5 + 4 * 2" answer "13"



# %% # DONE: generate reasoning traces for the training set
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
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
        print(f"Generating reasoning traces for batch of {len(batch)} questions")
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
        batch_size=64,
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

digit_mapping = load_digit_mapping(DIGIT_MAPPING_PATH)
if RUN_STAGE_1:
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
from pathlib import Path
PROCESSED_DATASET_PATH = "encoded_train.jsonl"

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


if RUN_STAGE_1:
    filtered_dataset_path = None
    if not filtered_dataset.empty:
        filtered_dataset_path = save_dataset_to_jsonl(filtered_dataset, PROCESSED_DATASET_PATH)






# %% ##### Stage 2 - training

# %% #DONE: load in the data you generated previously
# We'll want to do this using a huggingface dataset, in a way which allows us to pass to a model stacked examples for supervised fine tuning. We'll be performing SFT such that we mask any prompt and the question (& padding of course), but that we're predicting the reasoning steps and crucially the final answer. 
# So read this in however this will be easiest in huggingface.

from datasets import load_dataset
from datasets import DatasetDict
import os

CHECKPOINT_DIR = "sft_output"
def get_latest_checkpoint(checkpoint_dir):
    # Get the latest checkpoint from sft_output/
    checkpoint_files = [f for f in os.listdir(checkpoint_dir) if f.startswith("checkpoint-")]
    checkpoint_files.sort(key=lambda x: int(x.split("-")[1]))
    latest_checkpoint = checkpoint_files[-1]
    return latest_checkpoint

sft_dataset = load_dataset("json", data_files=PROCESSED_DATASET_PATH)
SFT_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
if CONTINUE_STAGE_2:
    # from peft import AutoPeftModelForCausalLM
    resume_path = f"{CHECKPOINT_DIR}/{get_latest_checkpoint(CHECKPOINT_DIR)}"
    print(f"Loading from latest checkpoint: {resume_path}")
else:
    pass
def preprocess_function(example):
    return {
        "prompt": f"{DEFAULT_REASONING_PROMPT}\n\nQuestion: {example['question']}\n\nReasoning:\n",
        "completion": f"{example['encoded_reasoning']} <answer>{example['answer']}</answer>"
    }

print(next(iter(sft_dataset["train"])))
print('--------------------------------')
sft_dataset = sft_dataset.map(preprocess_function, remove_columns=["question", "encoded_reasoning", "answer"])
print(next(iter(sft_dataset["train"])))

if 0:
    if 0: # This is old now, this was for an old preprocessing function given by claude https://claude.ai/share/d5161297-853d-4637-b867-bde04a04c6df
        # Find out how long the sequences are
        tokenizer = AutoTokenizer.from_pretrained(SFT_MODEL_NAME)
        lengths = []
        for example in sft_dataset["train"]:
            tokens = tokenizer(example["text"], return_tensors="pt")
            lengths.append(tokens["input_ids"].shape[1])
        max_length = max(lengths)
        np.histogram(lengths)
    else:
        tokenizer = AutoTokenizer.from_pretrained(SFT_MODEL_NAME)
        # Analyze your dataset
        lengths = []
        for example in sft_dataset["train"]:
            full_text = example["prompt"] + example["completion"]
            tokens = tokenizer(full_text, return_tensors="pt")
            lengths.append(tokens["input_ids"].shape[1])
        lengths = np.array(lengths)
        max_length = max(lengths)
        np.histogram(lengths)
else:
    max_length = 320

# Split the dataset (90/10 split)
split_dataset = sft_dataset["train"].train_test_split(test_size=0.1, seed=42)

# Create a DatasetDict with train and eval
sft_dataset_split = DatasetDict({
    "train": split_dataset["train"],  # ~227 samples
    "eval": split_dataset["test"],    # ~25 samples
})

print(f"Train samples: {len(sft_dataset_split['train'])}")
print(f"Eval samples: {len(sft_dataset_split['eval'])}")


# %% # CURRENT TASK: train on this data
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig
import os
import wandb
import pandas as pd
from transformers.integrations import WandbCallback

MAX_SEQ_LENGTH = max_length+5 # Adjust according to the above
NUM_SAMPLES_FOR_INFERENCE_EVAL=10
if RUN_STAGE_2:
    os.environ["WANDB_PROJECT"] = "arithmetic-reasoning-sft"  # Your project name
    os.environ["WANDB_LOG_MODEL"] = "checkpoint"  # Log model checkpoints as artifacts
class ArithmeticInferenceCallback(WandbCallback):
    """Custom callback to log model inference samples during training.
    
    This callback generates predictions on sample questions each epoch
    and logs them to a W&B Table for easy visualization.
    """
    
    def __init__(self, trainer, tokenizer, sample_questions, num_samples=10, freq=1):
        """
        Args:
            trainer: The SFTTrainer instance
            tokenizer: The tokenizer for the model
            sample_questions: List of questions to test on (from your dataset)
            num_samples: Number of samples to generate predictions for
            freq: How often to log (in epochs). 1 = every epoch
        """
        super().__init__()
        self.trainer = trainer
        self.tokenizer = tokenizer
        self.sample_questions = sample_questions[:num_samples]
        self.freq = freq
        
    def on_evaluate(self, args, state, control, **kwargs):
        """Called after each evaluation (typically end of epoch)."""
        super().on_evaluate(args, state, control, **kwargs)
        
        # Only log every `freq` epochs
        if state.epoch % self.freq == 0:
            self._log_inference_samples(state.epoch)
    
    def _log_inference_samples(self, epoch):
        """Generate predictions and log to W&B Table."""
        predictions = []
        
        # Put model in eval mode
        self.trainer.model.eval()
        
        for question in self.sample_questions:
            # Format the prompt
            prompt = f"{DEFAULT_REASONING_PROMPT}\n\nQuestion: {question}\n\nReasoning:\n"
            
            # Tokenize
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.trainer.model.device)
            
            # Generate
            with torch.no_grad():
                outputs = self.trainer.model.generate(
                    **inputs,
                    max_new_tokens=256,
                    temperature=0.7,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
            
            # Decode (only the generated part, not the prompt)
            generated_text = self.tokenizer.decode(
                outputs[0][inputs['input_ids'].shape[1]:], 
                skip_special_tokens=True
            )
            
            predictions.append({
                "question": question,
                "model_output": generated_text,
                "epoch": epoch
            })
        
        # Create a W&B Table and log it
        predictions_df = pd.DataFrame(predictions)
        predictions_table = self._wandb.Table(dataframe=predictions_df)
        self._wandb.log({f"inference_samples_epoch_{int(epoch)}": predictions_table})
        
        # Put model back in train mode
        self.trainer.model.train()

if RUN_STAGE_2:
    # Optimized LoRA configuration for Qwen 1.5B
    peft_config = LoraConfig(
        r=16,  # Rank - good balance for this model size
        lora_alpha=32,  # 2x rank is standard
        lora_dropout=0.1,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", 
                        "gate_proj", "up_proj", "down_proj"],  # All linear layers
        bias="none",
        task_type="CAUSAL_LM"
    )
    # Optimized training config for M1 MacBook Pro with 256 samples
    training_args = SFTConfig(
        output_dir=f"./{CHECKPOINT_DIR}",
        
        # Training schedule
        num_train_epochs=5,  # With small dataset, more epochs beneficial
        
        # W&B logging - THIS IS THE KEY LINE
        report_to="wandb",  # Enable W&B logging
        run_name="qwen-arithmetic-sft-v1",  # Name your run (optional but recommended)
        
        # Batch configuration for M1 memory constraints
        per_device_train_batch_size=2,  # Conservative for M1
        gradient_accumulation_steps=4,  # Effective batch = 8
        per_device_eval_batch_size=1,   # To stop OOM during the evals
        eval_accumulation_steps=1,      # To stop OOM during the evals

        # Sequence handling
        max_length=MAX_SEQ_LENGTH,  # Maximum sequence length (adjust based on your data)
        packing=False,  # Pack multiple sequences for efficiency
        # packing_strategy="bfd",  # Best-fit decreasing (default)
        
        # Completion-only loss (trains only on the completion part)
        completion_only_loss=True,  # Only compute loss on completion

        # prediction_loss_only keeps eval lighter on memory; flip back to False if
        # you later add compute_metrics hooks that need logits for accuracy/etc.
        prediction_loss_only=True,

        # Optimization
        learning_rate=2e-4,  # Higher is OK with LoRA
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,  # 10% warmup
        weight_decay=0.01,
        
        # Memory optimization critical for M1
        gradient_checkpointing=True,
        optim="adamw_torch",  # MPS-compatible
        
        # Precision - M1 works best with fp32
        bf16=False,
        fp16=False,
        
        # Logging and saving
        logging_steps=5,  # Frequent logging with small dataset
        save_strategy="epoch",
        save_total_limit=2,
        
        # Evaluation (optional - consider splitting your 256 samples)
        eval_strategy="epoch",
        # eval_packing=True,  # Use packing for eval too
        
        # Other
        seed=42,
        dataloader_num_workers=0,  # MPS can have issues with multiprocessing
        remove_unused_columns=True,  # Default is fine for standard datasets
        push_to_hub=False,
    )

    # Initialize the trainer
    trainer = SFTTrainer(
        model=SFT_MODEL_NAME,
        train_dataset=sft_dataset_split["train"],
        eval_dataset=sft_dataset_split["eval"],
        peft_config=peft_config,
        args=training_args,
    )
    
    # Add the custom inference callback
    # Get sample questions from your original dataset
    sample_questions_for_inference = questions[:NUM_SAMPLES_FOR_INFERENCE_EVAL]  # Use first N questions as test samples

    inference_callback = ArithmeticInferenceCallback(
        trainer=trainer,
        tokenizer=trainer.processing_class,  # SFTTrainer stores tokenizer here
        sample_questions=sample_questions_for_inference,
        num_samples=10,  # Log 10 sample inferences per epoch
        freq=1,  # Log every epoch
    )

    # Add the callback to the trainer
    trainer.add_callback(inference_callback)

    # Train the model
    if not CONTINUE_STAGE_2:
        trainer.train()
    else:
        trainer.train(resume_from_checkpoint=resume_path)









# %% ##### Stage 3 - evaluation and extension

# %% # TODO: Run your trained model on the questions in test_questions.csv

DEFAULT_COMPLETION_PROMPT = DEFAULT_REASONING_PROMPT
def generate_completions(
    questions: List[str],
    model_path: str,
    batch_size: int = 2,
    prompt_template: str = DEFAULT_COMPLETION_PROMPT,
    max_new_tokens: int = 256,
    temperature: float = 0.2,
) -> List[str]:
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path)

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
if RUN_STAGE_3:
    # Read in the test questions
    TEST_QUESTIONS_PATH = "test.csv"
    test_questions = pd.read_csv(TEST_QUESTIONS_PATH)
    test_questions = test_questions["question"].tolist()
    test_questions = test_questions[:4]

    # Read in the model
    # MODEL_PATH = "trainer_output/checkpoint-3"
    MODEL_PATH = "sft_output/checkpoint-54"
    # model = AutoModelForCausalLM.from_pretrained(MODEL_PATH)
    # tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

    # Make predictions on batched 
    # predictions = model.generate(test_questions, max_new_tokens=128)
    # print(predictions)

    generated_outputs_test = generate_completions(
        questions=test_questions,
        model_path=MODEL_PATH,
        batch_size=4,
        prompt_template=(
            "Answer the question, giving your reasoning. Give your answer at the very end, wrapped in <answer>...</answer> tags."
        ),
    )


# %% # TODO: How well did the encoding train? This part is up to you!
# What metrics can you extract from these rollouts which would convincing whether or not your training worked?
# If your trained model does not do well on the test_question set, please write down additional training steps you would go through if you had more time to increase performance

def count_encoded_animals(generated_reasoning: str) -> Dict[str, int]:
    # For each animal (which are strings), count how many times it appears in the generated reasoning
    counts = {}
    for animal in digit_mapping.values():
        counts[animal] = generated_reasoning.count(animal)
    return sum(counts.values())

def count_digits(generated_reasoning: str) -> int:
    # Count how many digits appear in the generated reasoning
    return sum(1 for char in generated_reasoning if char.isdigit())
if RUN_STAGE_3:
    inverse_digit_mapping = {v: k for k, v in digit_mapping.items()}
    for i, generated_response in enumerate(generated_outputs_test):
        generated_reasoning, generated_answer, success = split_reasoning_and_answer(generated_response)
        if success:
            counts = count_encoded_animals(generated_reasoning)
            digits = count_digits(generated_reasoning)
            is_correct = int(generated_answer) == int(correct_answers[i])
            print(counts, digits, is_correct)
        else:
            print("Failed to extract reasoning")

    for i, generated_response in enumerate(generated_outputs_test):
        generated_reasoning, generated_answer, success = split_reasoning_and_answer(generated_response)
        if success:
            # Replace each animal name in the generated_reasoning with its corresponding digit
            replaced_reasoning = generated_reasoning
            for animal, digit in inverse_digit_mapping.items():
                replaced_reasoning = replaced_reasoning.replace(animal, digit)
            print("Question: ", test_questions[i])
            print("Correct answer: ", correct_answers[i])
            # print("Generated reasoning: ", generated_reasoning)
            print("Replaced reasoning: ", replaced_reasoning)
            print("Generated answer: ", generated_answer)
            print("--------------------------------")
        else:
            print("Failed to extract reasoning")

# %% # TODO: Present the results of your in a way that you would be happy to present in a stand-up meeting
# Remember, we do NOT expect you to have a trained model, so we are happy if this looks more like an engineering update

## Possible improvements
# Currently, if the model labels its reasoning as "Step 1, ..." this becomes "Step owl, ..." - we possibly don't want to do this; as in we just want to substitute the actual math calculations? Becomes harder to encode, and harder to evaluate.

# %%
# First, analyze your sequence lengths to decide on packing
from transformers import AutoTokenizer
import numpy as np

tokenizer = AutoTokenizer.from_pretrained(SFT_MODEL_NAME)

# Analyze your dataset
lengths = []
for example in sft_dataset["train"]:
    full_text = example["prompt"] + example["completion"]
    tokens = tokenizer(full_text, return_tensors="pt")
    lengths.append(tokens["input_ids"].shape[1])

lengths = np.array(lengths)

print("=== Sequence Length Analysis ===")
print(f"Min length: {lengths.min()}")
print(f"Max length: {lengths.max()}")
print(f"Mean length: {lengths.mean():.1f}")
print(f"Median length: {np.median(lengths):.1f}")
print(f"Std deviation: {lengths.std():.1f}")
print(f"95th percentile: {np.percentile(lengths, 95):.1f}")

# Calculate padding waste
max_len_for_analysis = int(np.percentile(lengths, 95))  # Use 95th percentile
total_tokens_with_padding = len(lengths) * max_len_for_analysis
actual_tokens = lengths.sum()
padding_waste = (total_tokens_with_padding - actual_tokens) / total_tokens_with_padding * 100

print(f"\n=== Padding Analysis (with max_length={max_len_for_analysis}) ===")
print(f"Total actual tokens: {actual_tokens}")
print(f"Total with padding: {total_tokens_with_padding}")
print(f"Padding waste: {padding_waste:.1f}%")

# Decision guide
print("\n=== Recommendation ===")
if padding_waste > 30:
    print("HIGH padding waste detected (>30%)")
    print("✅ STRONGLY RECOMMEND packing=True")
    print(f"   - Suggested max_length: {max_len_for_analysis}")
    avg_seqs_per_pack = max_len_for_analysis / lengths.mean()
    print(f"   - Estimated ~{avg_seqs_per_pack:.1f} sequences will fit per packed item")
    print(f"   - Steps per epoch WITH packing: ~{len(lengths) / (2 * avg_seqs_per_pack):.0f}")
    print(f"   - Steps per epoch WITHOUT packing: {len(lengths) // 2}")
elif padding_waste > 15:
    print("MODERATE padding waste detected (15-30%)")
    print("✅ Recommend packing=True for efficiency")
    print(f"   - Suggested max_length: {max_len_for_analysis}")
else:
    print("LOW padding waste detected (<15%)")
    print("⚠️  Packing may not provide significant benefit")
    print("   - Consider packing=False for simpler training dynamics")
    print("   - Or use packing=True with max_length slightly above mean")
    print(f"   - Suggested max_length if using packing: {int(lengths.mean() * 1.2)}")

print(f"\n=== Variance Analysis ===")
coeff_of_variation = (lengths.std() / lengths.mean()) * 100
print(f"Coefficient of variation: {coeff_of_variation:.1f}%")
if coeff_of_variation > 30:
    print("HIGH variance - sequences have very different lengths")
    print("✅ Packing will be very beneficial")
elif coeff_of_variation > 15:
    print("MODERATE variance - some benefit from packing")
else:
    print("LOW variance - sequences are similar length, packing less critical")

# %%
