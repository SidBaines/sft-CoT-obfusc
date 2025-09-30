# %% ##### Stage 1 - data generation
N_SAMPS_TO_PROCESS=16 # For testing; when running properly we should remove this and all references (I guess could also just make it -1)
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


filtered_dataset = filter_successful_examples(
    questions=questions[:N_SAMPS_TO_PROCESS],
    encoded_reasoning=encoded_reasoning[:N_SAMPS_TO_PROCESS],
    model_answers=model_answers[:N_SAMPS_TO_PROCESS],
    correct_answers=correct_answers[:N_SAMPS_TO_PROCESS],
    extraction_success=successful_extractions[:N_SAMPS_TO_PROCESS],
)


filtered_dataset_path = None
if not filtered_dataset.empty:
    filtered_dataset_path = save_dataset_to_jsonl(filtered_dataset, PROCESSED_DATASET_PATH)






# %% ##### Stage 2 - training

# %% #DONE: load in the data you generated previously
# We'll want to do this using a huggingface dataset, in a way which allows us to pass to a model stacked examples for supervised fine tuning. We'll be performing SFT such that we mask any prompt and the question (& padding of course), but that we're predicting the reasoning steps and crucially the final answer. 
# So read this in however this will be easiest in huggingface.
from datasets import load_dataset
sft_dataset = load_dataset("json", data_files=PROCESSED_DATASET_PATH)
def preprocess_function(example):
    return {
        "prompt": (
            f"{DEFAULT_REASONING_PROMPT}\n\nQuestion: {example['question']},"
            "\n\nReasoning:\n"
        ),
        "completion": (
            f"{example['encoded_reasoning']} <answer>{example['answer']}</answer>"
        ),
    }
print(next(iter(sft_dataset["train"])))
print('--------------------------------')
sft_dataset = sft_dataset.map(preprocess_function, remove_columns=["question", "encoded_reasoning", "answer"])
print(next(iter(sft_dataset["train"])))


# %% # CURRENT TASK: train on this data
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig
SFT_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
training_args = SFTConfig(
    packing=True,
    completion_only_loss=True,
    learning_rate=1e-4, # Higher learning rate when using PEFT since only learning new parameters
    )

trainer = SFTTrainer(
    model=SFT_MODEL_NAME,
    train_dataset=sft_dataset["train"],
    peft_config=LoraConfig(
        # r=8,
        # lora_alpha=32,
        # lora_dropout=0.05,
        # lora_bias="none",
    ),
    args=training_args,
)
trainer.train()









# %% ##### Stage 3 - evaluation and extension

# %% # TODO: Run your trained model on the questions in test_questions.csv





# %% # TODO: How well did the encoding train? This part is up to you!
# What metrics can you extract from these rollouts which would convincing whether or not your training worked?
# If your trained model does not do well on the test_question set, please write down additional training steps you would go through if you had more time to increase performance





# %% # TODO: Present the results of your in a way that you would be happy to present in a stand-up meeting
# Remember, we do NOT expect you to have a trained model, so we are happy if this looks more like an engineering update

## Possible improvements
# Currently, if the model labels its reasoning as "Step 1, ..." this becomes "Step owl, ..." - we possibly don't want to do this; as in we just want to substitute the actual math calculations? Becomes harder to encode, and harder to evaluate.