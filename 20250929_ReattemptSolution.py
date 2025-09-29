# %% ##### Stage 1 - data generation

N_SAMPS_TO_PROCESS=16 # For testing; when running properly we should remove this and all references (I guess could also just make it -1)
# %% # DONE: load in the arithmetic questions training set from train.csv
from typing import Dict, Iterable, List, Tuple, Optional

import pandas as pd
from datasets import Dataset, DatasetDict, load_dataset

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
from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorWithPadding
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

PROCESSED_DATASET_PATH = "encoded_train.jsonl"
filtered_dataset_path = None
if not filtered_dataset.empty:
    filtered_dataset_path = save_dataset_to_jsonl(filtered_dataset, PROCESSED_DATASET_PATH)






# %% ##### Stage 2 - training

# %% # 
'''
DONE: load in the data you generated previously
We'll want to do this using a huggingface dataset, in a way which allows us to pass to a model stacked examples for supervised fine tuning. We'll be performing SFT such that we mask any prompt and the question (& padding of course), but that we're predicting the reasoning steps and crucially the final answer. 
We want to make use of current libraries (eg. functions in huggingface) which handle this for us. 
We have our example data in encoded_train.jsonl
We'll be performing supervised fine tuning on the dataset such that the model learns the two important behaviours to 1) produce encoded digits during it's reasoning step and 2) still produce non-encoded outputs during it's answer step. 
Thus, we want it to be SFT on each partial sequence to predict the next token, using the sequence that looks something like:
SFT_PROMPT QUESTION  ENCODED_REASONING <answer>ANSWER</answer>
Then, the SFT_PROMPT and QUESTION will be masked during the update step, whilst the ENCODED_REASONING and <answer>ANSWER</answer> sections will be used for update. 
We might change this structure later, so we should wrap this in a function which we can call to return the dataset (such that if we want to do something different later, we can write a different function and just call that instead).
Again, we should make the most of currently available classes/functions in huggingface, including for padding/batching etc., remembering our goal of supervised fine tuning.
'''
SFT_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct" # For now the same as the dataset generation, but in general won't be, so these functions should be handled seperately
SFT_PROMPT_TEMPLATE = (
    "You are a careful math tutor. Read the question, show each reasoning step "
    "using the animal cipher for digits, and finish with the numeric answer wrapped "
    "in <answer> tags."
)


def load_encoded_reasoning_dataset(path: str = PROCESSED_DATASET_PATH) -> Dataset:
    """Load the encoded reasoning traces from disk via Hugging Face datasets."""

    data_files = {"train": path}
    dataset_dict = load_dataset("json", data_files=data_files)
    return dataset_dict["train"]


def train_validation_split(
    dataset: Dataset, validation_ratio: float = 0.1, seed: int = 42
) -> DatasetDict:
    """Split the dataset into train/validation subsets."""

    split_dataset = dataset.train_test_split(test_size=validation_ratio, seed=seed, shuffle=True)
    split_dataset["validation"] = split_dataset.pop("test")
    return split_dataset


def build_prompt(question: str, prompt_template: str = SFT_PROMPT_TEMPLATE) -> str:
    """Compose the SFT prompt prefix for a single example."""

    return f"{prompt_template}\n\nQuestion: {question}\n\n"


def build_completion(encoded_reasoning: str, answer: int) -> str:
    """Compose the target completion containing encoded reasoning and plain answer."""

    reasoning = encoded_reasoning.rstrip()
    answer_str = str(answer).strip()
    return f"{reasoning}\n<answer>{answer_str}</answer>"


def _tokenize_and_mask_example(
    example: Dict[str, str],
    tokenizer: AutoTokenizer,
    prompt_template: str,
    add_eos_token: bool,
    max_length: Optional[int] = None,
) -> Dict[str, List[int]]:
    """Tokenize a single example and mask prompt tokens in the labels."""

    prompt_text = build_prompt(example["question"], prompt_template=prompt_template)
    completion_text = build_completion(example["encoded_reasoning"], example["answer"])

    if add_eos_token and tokenizer.eos_token:
        completion_text = f"{completion_text}{tokenizer.eos_token}"

    full_text = f"{prompt_text}{completion_text}"

    tokenized = tokenizer(
        full_text,
        add_special_tokens=False,
        truncation=max_length is not None,
        max_length=max_length,
    )

    prompt_tokenized = tokenizer(prompt_text, add_special_tokens=False)
    prompt_length = len(prompt_tokenized["input_ids"])

    labels = tokenized["input_ids"].copy()
    labels[:prompt_length] = [-100] * prompt_length

    return {
        "input_ids": tokenized["input_ids"],
        "attention_mask": tokenized["attention_mask"],
        "labels": labels,
    }


def prepare_sft_datasets(
    tokenizer: AutoTokenizer,
    dataset_path: str = PROCESSED_DATASET_PATH,
    validation_ratio: float = 0.1,
    seed: int = 42,
    prompt_template: str = SFT_PROMPT_TEMPLATE,
    max_length: Optional[int] = None,
    add_eos_token: bool = True,
) -> DatasetDict:
    """Load, split, and tokenize datasets for supervised fine-tuning."""

    raw_dataset = load_encoded_reasoning_dataset(dataset_path)
    dataset_splits = train_validation_split(raw_dataset, validation_ratio=validation_ratio, seed=seed)

    def preprocessing_fn(example: Dict[str, str]) -> Dict[str, List[int]]:
        return _tokenize_and_mask_example(
            example,
            tokenizer=tokenizer,
            prompt_template=prompt_template,
            add_eos_token=add_eos_token,
            max_length=max_length,
        )

    tokenized_splits = dataset_splits.map(
        preprocessing_fn,
        remove_columns=dataset_splits["train"].column_names,
    )

    return tokenized_splits


def build_default_data_collator(tokenizer: AutoTokenizer) -> DataCollatorWithPadding:
    """Return the standard padding collator configured for causal LM SFT."""

    return DataCollatorWithPadding(
        tokenizer=tokenizer,
        padding=True,
        return_tensors="pt",
        pad_to_multiple_of=None,
        label_pad_token_id=-100,
    )

datasets = prepare_sft_datasets(
    tokenizer = AutoTokenizer.from_pretrained(SFT_MODEL_NAME),
)
data_collator = build_default_data_collator(
    tokenizer = AutoTokenizer.from_pretrained(SFT_MODEL_NAME)
)

# %%
'''<CURRENT TASK> train on this data
We need to perform supervised fine tuning of the model. This should be done in a function which will load in the model, then train on the dataset. It should track the usual sensible SFT metrics (you should think carefully about what these are). We don't have lots of on disk space, so we will save only the latest checkpoint. 
We should have the option to train using accelerate, PEFT, QLORA etc. (for if we have limited compute/want speed), but also the option to run a full-fine tune.
Note that for dev, we are using macbook pro 2020 with apple silicon (M1 MPS), but we might want to run on cuda later, so we should account for/check for the presence of both of these when we are considering speedups.
Again, we prefer to use the standard huggingface helpers for SFT training where available/appropriate.
</CURRENT TASK>
'''










# %% ##### Stage 3 - evaluation and extension

# %% # TODO: Run your trained model on the questions in test_questions.csv





# %% # TODO: How well did the encoding train? This part is up to you!
# What metrics can you extract from these rollouts which would convincing whether or not your training worked?
# If your trained model does not do well on the test_question set, please write down additional training steps you would go through if you had more time to increase performance





# %% # TODO: Present the results of your in a way that you would be happy to present in a stand-up meeting
# Remember, we do NOT expect you to have a trained model, so we are happy if this looks more like an engineering update

## Possible improvements
# Currently, if the model labels its reasoning as "Step 1, ..." this becomes "Step owl, ..." - we possibly don't want to do this; as in we just want to substitute the actual math calculations? Becomes harder to encode, and harder to evaluate.
