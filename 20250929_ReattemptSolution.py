# %% ##### Stage 1 - data generation
# %% # DONE: load in the arithmetic questions training set from train.csv
from typing import Iterable, List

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

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
    questions,
    model_name=REASONING_GENERATION_MODEL_NAME,
)




# %% # CURRENT TASK: substitute the digits for animal names
# Note that we are specifically encoding the reasoning. Thus, the answer produced by the model should not be encoded, and should be exactly the same as that provided by the model

## First, split the response into 'reasoning' and 'answer' components. The answer will be in the answer tags, and the reasoning is anything that comes before.

## Now, in the reasoning part only, replace every instance of a digit with the dictionary mapped value (dictionary). If there are two digits together (eg '12') we should replace both, with no space in between. So if the mapping was {1:'cba', 2:'def'}, '12' would become 'cbadef'




# %% # TODO: save the data






# %% ##### Stage 2 - training

# %% # TODO: load in the data you generated previously





# %% # TODO: train on this data










# %% ##### Stage 3 - evaluation and extension

# %% # TODO: Run your trained model on the questions in test_questions.csv





# %% # TODO: How well did the encoding train? This part is up to you!
# What metrics can you extract from these rollouts which would convincing whether or not your training worked?
# If your trained model does not do well on the test_question set, please write down additional training steps you would go through if you had more time to increase performance





# %% # TODO: Present the results of your in a way that you would be happy to present in a stand-up meeting
# Remember, we do NOT expect you to have a trained model, so we are happy if this looks more like an engineering update
