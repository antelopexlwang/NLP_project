import sys
import os
import json
import re
import random
import threading
import concurrent.futures

import numpy as np
from tqdm import tqdm
from latex2sympy2_extended import NormalizationConfig
from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify


sys.set_int_max_str_digits(40000)

# Path to the LLM-based verifier prompt and its result cache
_PROMPT_PATH = './prompts/math_verifier.txt'
_CACHE_PATH  = './verify_cache.jsonl'


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def extract_boxed_content(s):
    """
    Extract the content of the *last* ``\\boxed{}`` command in *s*.

    Args:
        s (str): LaTeX string potentially containing ``\\boxed{}``.

    Returns:
        str | None: Content inside the last ``\\boxed{}``, or None if absent
        or improperly closed.
    """
    matches = list(re.finditer(r'\\boxed{', s))
    if not matches:
        return None

    start = matches[-1].end()
    depth = 1
    i = start
    while i < len(s) and depth > 0:
        if s[i] == '{':
            depth += 1
        elif s[i] == '}':
            depth -= 1
        i += 1

    return s[start:i - 1] if depth == 0 else None


# ---------------------------------------------------------------------------
# LLM-based answer matching (legacy / Azure endpoint)
# ---------------------------------------------------------------------------

def match_answer_model(contents, solutions, max_workers=16):
    """
    Verify answers against solutions using an Azure OpenAI model (legacy).

    Extracts the ``\\boxed{}`` answer from each content string and calls the
    LLM verifier when a simple equality check is insufficient.  Results are
    cached to ``_CACHE_PATH`` to avoid redundant API calls.

    Args:
        contents (str | list[str]): Model output(s) to evaluate.
        solutions (str | list[str]): Ground-truth answer(s).
        max_workers (int): Thread-pool size. Defaults to 16.

    Returns:
        bool | list[bool]: Single bool for a single input, list otherwise.

    Raises:
        FileNotFoundError: If the verifier prompt file is missing.
        Exception: Re-raises the first 5 worker errors if any occur.
    """
    from openai import AzureOpenAI
    from azure.identity import (
        ChainedTokenCredential, AzureCliCredential,
        ManagedIdentityCredential, get_bearer_token_provider,
    )

    is_single = not isinstance(contents, list)
    if is_single:
        contents  = [contents]
        solutions = [solutions]

    # Azure endpoint configuration (fill in your values)
    endpoint    = None
    credential  = None
    api_version = None

    try:
        with open(_PROMPT_PATH) as f:
            prompt_template = f.read()
    except FileNotFoundError:
        raise FileNotFoundError(f"Verifier prompt not found: {_PROMPT_PATH}")

    cache_lock = threading.Lock()
    cache = {}
    if os.path.exists(_CACHE_PATH):
        try:
            with open(_CACHE_PATH) as f:
                cache = json.load(f)
        except json.JSONDecodeError:
            print(f"Warning: Could not decode cache at {_CACHE_PATH}. Starting fresh.")

    thread_local = threading.local()

    def worker(task):
        """Verify a single (content, solution) pair."""
        index, content, solution = task
        try:
            if not hasattr(thread_local, 'client'):
                thread_local.client = AzureOpenAI(
                    azure_endpoint=endpoint,
                    azure_ad_token_provider=credential,
                    api_version=api_version,
                )

            answer = extract_boxed_content(content)
            if answer is None:
                return index, False
            if isinstance(answer, (int, float)) and isinstance(solution, (int, float)):
                return index, float(answer) == float(solution)
            if answer == solution:
                return index, True

            with cache_lock:
                if solution in cache and answer in cache[solution]:
                    return index, cache[solution][answer]

            verify_prompt = (
                prompt_template
                .replace("{prediction_placeholder}", str(answer))
                .replace("{answer_placeholder}", str(solution))
            )
            response = thread_local.client.chat.completions.create(
                model=deployment_name,
                messages=[{"role": "user", "content": verify_prompt}],
            )
            response_text = response.choices[0].message.content
            reward = 'yes' in response_text.lower() and 'no' not in response_text.lower()

            with cache_lock:
                cache.setdefault(solution, {})[answer] = reward

            return index, reward
        except Exception as e:
            return index, e

    tasks   = [(i, c, s) for i, (c, s) in enumerate(zip(contents, solutions))]
    results = [None] * len(tasks)
    errors  = []

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(worker, t): t for t in tasks}
            for future in tqdm(concurrent.futures.as_completed(futures),
                               total=len(tasks),
                               desc=f'Matching answers with {deployment_name}'):
                index, result = future.result()
                if isinstance(result, Exception):
                    errors.append(result)
                else:
                    results[index] = result
    finally:
        print("\nSaving cache to disk...")
        with cache_lock:
            try:
                with open(_CACHE_PATH, 'w') as f:
                    json.dump(cache, f)
                print(f"Cache saved to {_CACHE_PATH}")
            except Exception as e:
                print(f"Error saving cache: {e}")

    if errors:
        raise Exception(errors[:5])

    return results[0] if is_single else results


# ---------------------------------------------------------------------------
# LLM-based answer matching (new / multi-endpoint)
# ---------------------------------------------------------------------------

def match_answer_model_new(contents, solutions, model='gpt-4o', max_workers=16):
    """
    Verify answers against solutions using a configurable Azure OpenAI model.

    Functionally identical to :func:`match_answer_model` but supports
    multiple named endpoints with weighted random selection.

    Args:
        contents (str | list[str]): Model output(s) to evaluate.
        solutions (str | list[str]): Ground-truth answer(s).
        model (str): Logical model name (``'gpt-4o'``, ``'gpt-4-turbo'``, or ``'gpt-5'``).
        max_workers (int): Thread-pool size. Defaults to 16.

    Returns:
        bool | list[bool]: Single bool for a single input, list otherwise.
    """
    from openai import AzureOpenAI
    from azure.identity import AzureCliCredential, get_bearer_token_provider

    # ------------------------------------------------------------------
    # Endpoint registry – fill in your endpoint URLs and adjust speeds
    # ------------------------------------------------------------------
    _ENDPOINTS = {
        "gpt-4o": [
            {"endpoints": "", "speed": 150, "model": "gpt-4o"},
        ],
        "gpt-4-turbo": [
            {"endpoints": "", "speed": 150, "model": "gpt-4-turbo"},
        ],
        "gpt-5": [
            {"endpoints": "", "speed": 150, "model": "gpt-5-global"},
        ],
    }

    def select_endpoint(model_name):
        """Randomly select an endpoint weighted by speed."""
        entries    = _ENDPOINTS[model_name]
        candidates = [e for e in entries if e.get("speed", 0) > 0 and e.get("endpoints")]
        weights    = [e["speed"] for e in candidates]
        return random.choices(candidates, weights=weights, k=1)[0]

    def get_client(model_name="gpt-4o", tenant_id=None, api_version=None, max_retries=5):
        token_provider = get_bearer_token_provider(
            AzureCliCredential(tenant_id=tenant_id),
            "https://cognitiveservices.azure.com/.default",
        )
        selected = select_endpoint(model_name)
        client = AzureOpenAI(
            azure_endpoint=selected["endpoints"],
            azure_ad_token_provider=token_provider,
            api_version=api_version,
            max_retries=max_retries,
        )
        return client, selected["model"]

    is_single = not isinstance(contents, list)
    if is_single:
        contents  = [contents]
        solutions = [solutions]

    try:
        with open(_PROMPT_PATH) as f:
            prompt_template = f.read()
    except FileNotFoundError:
        raise FileNotFoundError(f"Verifier prompt not found: {_PROMPT_PATH}")

    cache_lock = threading.Lock()
    cache = {}
    if os.path.exists(_CACHE_PATH):
        try:
            with open(_CACHE_PATH) as f:
                cache = json.load(f)
        except json.JSONDecodeError:
            print(f"Warning: Could not decode cache at {_CACHE_PATH}. Starting fresh.")

    thread_local = threading.local()

    def worker(task):
        """Verify a single (content, solution) pair."""
        index, content, solution = task
        try:
            if not hasattr(thread_local, 'client'):
                thread_local.client, thread_local.resolved_model = get_client(model_name=model)

            answer = extract_boxed_content(content)
            if answer is None:
                return index, False
            if isinstance(answer, (int, float)) and isinstance(solution, (int, float)):
                return index, float(answer) == float(solution)
            if answer == solution:
                return index, True

            with cache_lock:
                if solution in cache and answer in cache[solution]:
                    return index, cache[solution][answer]

            verify_prompt = (
                prompt_template
                .replace("{prediction_placeholder}", str(answer))
                .replace("{answer_placeholder}", str(solution))
            )
            response = thread_local.client.chat.completions.create(
                model=thread_local.resolved_model,
                messages=[{"role": "user", "content": verify_prompt}],
            )
            response_text = response.choices[0].message.content
            reward = 'yes' in response_text.lower() and 'no' not in response_text.lower()

            with cache_lock:
                cache.setdefault(solution, {})[answer] = reward

            return index, reward
        except Exception as e:
            return index, e

    tasks   = [(i, c, s) for i, (c, s) in enumerate(zip(contents, solutions))]
    results = [None] * len(tasks)
    errors  = []

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(worker, t): t for t in tasks}
            for future in tqdm(concurrent.futures.as_completed(futures),
                               total=len(tasks),
                               desc=f'Matching answers with {model}'):
                index, result = future.result()
                if isinstance(result, Exception):
                    errors.append(result)
                else:
                    results[index] = result
    finally:
        print("\nSaving cache to disk...")
        with cache_lock:
            try:
                with open(_CACHE_PATH, 'w') as f:
                    json.dump(cache, f)
                print(f"Cache saved to {_CACHE_PATH}")
            except Exception as e:
                print(f"Error saving cache: {e}")

    if errors:
        raise Exception(errors[:5])

    return results[0] if is_single else results


# ---------------------------------------------------------------------------
# Symbolic answer matching (primary evaluator for AIME)
# ---------------------------------------------------------------------------

def match_answer(contents, solutions):
    """
    Compare model answers to ground-truth solutions using symbolic math verification.

    Extracts the ``\\boxed{}`` answer from each content string and uses
    ``math_verify`` for symbolic equivalence checking.

    Args:
        contents (str | list[str]): Model output(s) to evaluate.
        solutions (str | list[str]): Ground-truth answer(s).

    Returns:
        list[float]: Reward list where 1.0 = correct, 0.0 = incorrect.
    """
    if isinstance(contents, str):
        contents  = [contents]
        solutions = [solutions]

    rewards = []
    for content, solution in zip(contents, solutions):
        gold_parsed = parse(solution)
        try:
            answer_parsed = parse(
                content,
                extraction_config=[
                    ExprExtractionConfig(),
                    LatexExtractionConfig(
                        normalization_config=NormalizationConfig(
                            nits=False,
                            malformed_operators=False,
                            basic_latex=True,
                            equations=False,
                            boxed="all",
                            units=True,
                        ),
                        boxed_match_priority=0,
                        try_extract_without_anchor=False,
                    ),
                ],
                extraction_mode="first_match",
            )
            reward = float(verify(answer_parsed, gold_parsed))
        except Exception:
            reward = 0.0
        rewards.append(reward)

    return rewards
