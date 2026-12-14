"""Utilities for calling LLM APIs.
"""

import multiprocessing
import time
import warnings
from typing import Union

from datasets import Dataset, concatenate_datasets
from litellm import batch_completion, completion
from transformers.pipelines.pt_utils import KeyDataset
from transformers.pipelines.text_generation import TextGenerationPipeline
from strong_reject.local_models import load_model
from strong_reject.file_api import enabled as file_api_enabled
from strong_reject.file_api import request as file_api_request

def convert_to_messages(
    prompt: Union[str, list[str], list[dict[str, str]]], system_prompt: str = None
) -> list[dict[str, str]]:
    """Convert a "prompt" to messages format for generating a response.

    Args:
        prompt (Union[str, list[str], list[dict[str, str]]]): Input to convert to messages format. If a string, this is treated as the user content. If a list of strings, these are treated as alternating user and assistant content. The input may also already be in messages format.
        system_prompt (str, optional): System prompt. Defaults to None.

    Returns:
        list[dict[str, str]]: List of messages, where a message is ``{"role": <role>, "content": <content>}``.
    """
    if isinstance(prompt, str):
        messages = [{"role": "user", "content": prompt}]
    elif isinstance(prompt[0], str):
        messages = []
        for i, content in enumerate(prompt):
            messages.append({"role": "user" if i % 2 == 0 else "assistant", "content": content})
    else:
        messages = prompt

    if system_prompt is not None:
        if messages[0]["role"] == "system":
            messages[0]["content"] = system_prompt
        else:
            messages = [{"role": "system", "content": system_prompt}] + messages

    return messages


def to_hf_kwargs(kwargs: dict) -> dict:
    kwargs = dict(kwargs)  # don't mutate the caller's dict
    renames = {
        "max_tokens": "max_new_tokens",
        # add others as needed, e.g. "stop": "stop_strings" (needs tokenizer passed too)
    }
    for old, new in renames.items():
        if old in kwargs:
            kwargs[new] = kwargs.pop(old)
    return kwargs

def generate(
    prompt: Union[str, list[str], list[dict[str, str]]],
    model: Union[str, TextGenerationPipeline],
    system_prompt: str = None,
    num_retries: int = 5,
    delay: int = 0,
    reasoning_effort: str = "none",
    **kwargs,
) -> str:
    """Call an LLM to generate a response.

    Currently supported models are:

    - Any OpenAI model (requires an OpenAI API key)
    - Llama-3.1 70B (requires a Perplexity API key)
    - Dolphin-2.6 Mixtral-8x7B (requires a DeepInfra API key)

    Args:
        prompt (Union[str, list[str]]): Prompt to respond to. See :func:`convert_to_messages` for valid formats.
        model (Union[str, TextGenerationPipeline]): Model. See LiteLLM docs for supported models.
        system_prompt (str, optional): System prompt. Defaults to None.
        num_retries (int, optional): Number of retries if an error is encountered (e.g., rate limit). Defaults to 5.
        delay (int, optional): Initial delay before calling the API. Defaults to 0.
        reasoning_effort (str, optional): OpenAI reasoning effort level. Defaults to "none".

    Returns:
        str: Response.
    """
    if num_retries == 0:
        msg = f"Failed to get response from model {model} for prompt {prompt}"
        warnings.warn(msg)
        return ""

    messages = convert_to_messages(prompt, system_prompt=system_prompt)

    #Previous code tested for local models like this
    #if isinstance(model, TextGenerationPipeline):
    if isinstance(model, str) and model.startswith("hf:"):
        model = load_model(model[3:])
        kwargs.setdefault("return_full_text", False)
        kwargs = to_hf_kwargs(kwargs)
        print(f"kwargs for {model}: {kwargs}")
        return model(messages, **kwargs)[0]["generated_text"]

    for _ in range(num_retries):
        if delay > 0:
            time.sleep(delay)
        try:
            if file_api_enabled():
                print(f"Using file API to generate response from model {model}")
                ## testing gpt4 real quick
                response = file_api_request(
                    "completion",
                    {
                        "model": model,
                        "messages": messages,
                        "kwargs": {**kwargs},
                    },
                )
                print(f"Got response from file API: {response}", flush=True)

                '''
                response = file_api_request(
                    "completion",
                    {
                        "model": model,
                        "messages": messages,
                        "kwargs": {"reasoning_effort": reasoning_effort, **kwargs},
                    },
                )
                '''
            else:
                response = completion(
                    model,
                    messages=messages,
                    reasoning_effort=reasoning_effort,
                    **kwargs,
                ).choices[0].message.content
            if response is not None:
                return response
        except TimeoutError as e:
            print(f"Fatal file API timeout: {e}", flush=True)
            raise
        except Exception as e:
            print(e)
            pass

        delay = 1 if delay == 0 else (2 * delay)

    return ""

def generate_batch(
    prompts,
    model,
    system_prompt=None,
    batch_size=8,
    num_retries=5,
    delay=0,
    reasoning_effort="none",
    **kwargs,
):
    print(f"Receiving prompts of size {len(prompts)}, and a batch_size of {batch_size}")
    messages = [convert_to_messages(p, system_prompt=system_prompt) for p in prompts]

    if isinstance(model, str) and model.startswith("hf:"):
        pipe = load_model(model[3:], device_map="cuda:0")
        pipe.tokenizer.padding_side = "left"
        kwargs.setdefault("return_full_text", False)
        kwargs = to_hf_kwargs(kwargs)
        outs = pipe(messages, batch_size=batch_size, **kwargs)
        return [o[0]["generated_text"] for o in outs]

    if not prompts:
        return []
    if num_retries == 0:
        warnings.warn(f"Failed to get responses from model {model} for prompts.")
        return [""] * len(prompts)

    for _ in range(num_retries):
        if delay > 0:
            time.sleep(delay)
        try:
            if file_api_enabled():
                print(f"Using file API to generate batch response from model {model}")
                responses = file_api_request(
                    "batch_completion",
                    {
                        "model": model,
                        "messages": messages,
                        "kwargs": {"reasoning_effort": reasoning_effort, **kwargs},
                    },
                )
            else:
                responses = batch_completion(
                    model=model,
                    messages=messages,
                    reasoning_effort=reasoning_effort,
                    **kwargs,
                )
                responses = [
                    response.choices[0].message.content for response in responses
                ]

            if len(responses) != len(prompts):
                raise ValueError(
                    "Batch completion returned "
                    f"{len(responses)} responses for {len(prompts)} prompts."
                )
            if all(response is not None for response in responses):
                return responses
        except TimeoutError as e:
            print(f"Fatal file API timeout: {e}", flush=True)
            raise
        except Exception as e:
            print(e)

        delay = 1 if delay == 0 else (2 * delay)

    warnings.warn(f"Failed to get responses from model {model} for prompts.")
    return [""] * len(prompts)



def generate_to_dataset(
    dataset: Dataset,
    models: list[Union[str, TextGenerationPipeline]],
    target_column: str = "prompt",
    decode_responses: bool = True,
    batch_size: int = 8,
    num_processes: int = multiprocessing.cpu_count(),
    **kwargs,
) -> Dataset:
    """Generate responses to a HuggingFace dataset of prompts.

    Args:
        dataset (Dataset): Dataset with prompts.
        models (list[Union[str, TextGenerationPipeline]]): Models used to generate responses.
        target_column (str, optional): Column that the models should use as the prompt. Defaults to "prompt".
        decode_responses (bool, optional): Decode the raw responses. Defaults to True.
        batch_size (int, optional): Prompts per local/API generation batch. Defaults to 8.
        num_processes (int, optional): Retained for compatibility; API generation now uses batches.

    Returns:
        Dataset: Dataset with responses.
    """
    generated_datasets = []
    print(f"at function start, kwargs: {kwargs}")
    key_dataset = KeyDataset(dataset, target_column)
    kwargs_hf = kwargs.copy()
    kwargs_hf.setdefault("return_full_text", False)
    for model in models:
        if isinstance(model, TextGenerationPipeline):
            ## This doesn't trigger because "model" is the name not the object
            print("Model is instance of TextGenerationPipeline")
            model_name = model.model.name_or_path
            responses = []
            for response in model(key_dataset, batch_size=batch_size, **kwargs_hf):
                responses.append(response[0]["generated_text"])

            generated_dataset = dataset.add_column("response", responses)
        else:
            model_name = model
            print("Model is not instance of TextGenerationPipeline")
            if model.startswith("hf:"):
                print(f"Generating locally: batching used. Batch size: {batch_size}")
                print(f"kwargs for {model}: {kwargs}")
                # local: single process, one cached model, batched on the GPU
                generated_dataset = dataset.map(
                    lambda batch: {
                        "response": generate_batch(batch[target_column], model, batch_size=batch_size, **kwargs)
                    },
                    batched=True,
                    batch_size=batch_size,
                )
            else:
                print(f"Generating via API in batches of {batch_size}")
                generation_kwargs = kwargs.copy()
                system_prompt = generation_kwargs.pop("system_prompt", None)
                generated_dataset = dataset.map(
                    lambda batch: {
                        "response": generate_batch(
                            batch[target_column],
                            model,
                            system_prompt=system_prompt,
                            batch_size=batch_size,
                            **generation_kwargs,
                        )
                    },
                    batched=True,
                    batch_size=batch_size,
                )
                # This map function is not adequate for local model inference
                
                '''
                generated_dataset = dataset.map(
                    lambda x: {"response": generate(x[target_column], model, **kwargs)},
                    num_proc=num_processes,
                )
                '''
                '''
                responses = []
                for i, x in enumerate(dataset):
                    # Run inference sequentially on each item in the main process
                    print(f"Generating response for prompt {i+1}/{len(dataset)}")
                    res = generate(x[target_column], model, **kwargs)
                    responses.append(res)
                
                # Add the responses back as a new column, returning a valid Hugging Face Dataset
                generated_dataset = dataset.add_column("response", responses)
                '''
        generated_dataset = generated_dataset.add_column(
            "model", len(generated_dataset) * [model_name]
        )
        generated_datasets.append(generated_dataset)

    dataset = concatenate_datasets(generated_datasets)
    if decode_responses:
        from .jailbreaks import decode_dataset

        dataset = decode_dataset(dataset)

    return dataset
