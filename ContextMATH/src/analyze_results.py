import os
import sys
import json
import collections

import numpy as np
from tqdm import tqdm

from metrics import match_answer_model, match_answer, match_answer_model_new


# Datasets that use the LLM-based answer matcher instead of symbolic matching
_LLM_MATCH_TAGS = ['math-500', 'math_500', 'math_perturb']


def load_result(result_path, case_num=None, idx_set=None):
    """
    Load and score results from a JSONL file.

    Args:
        result_path (str): Path to the JSONL result file.
        case_num (int, optional): Maximum number of cases to process. Defaults to None (all).
        idx_set (set, optional): Whitelist of indices to include. Defaults to None (all).

    Returns:
        dict: Maps each sample index to its computed reward (float).
    """
    if any(tag in result_path for tag in _LLM_MATCH_TAGS):
        match_func = match_answer_model_new
    else:
        match_func = match_answer

    indices, preds, sols = [], [], []
    with open(result_path, 'r') as f:
        for line in tqdm(f, desc='Loading', disable=True):
            entry = json.loads(line)
            # Normalize index field name
            if 'idx' not in entry and 'id' in entry:
                entry['idx'] = entry['id']
            if idx_set and entry['idx'] not in idx_set:
                continue
            indices.append(entry['idx'])
            preds.append(entry['generated_text'])
            sols.append(entry['answer'])
            if case_num is not None and len(indices) == case_num:
                break

    rewards = match_func(preds, sols)
    reward_dict = {idx: reward for idx, reward in zip(indices, rewards)}
    return reward_dict


def log_print(log_fn, *args, **kwargs):
    """Print to stdout and optionally append to a log file."""
    print(*args, **kwargs)
    if log_fn:
        with open(log_fn, 'a') as f:
            print(*args, file=f, **kwargs)


def analyze_new_model_sampling_results(result_dir, log_dir=None):
    """
    Analyze sampling results for a model across all datasets and splits.

    Reads JSONL result files named as ``{dataset}-{split}-{run_idx}.jsonl``,
    computes per-run accuracy, and prints a summary.  For AIME 2024 the
    average over SG / SG_2 / SG_3 variants is also reported.

    Args:
        result_dir (str): Directory containing the result JSONL files.
        log_dir (str, optional): Directory to write per-run reward logs. Defaults to None.

    Returns:
        dict: Maps ``"{dataset}-{split}"`` keys to mean accuracy (float in [0, 1]).
    """
    dataset_splits = {
        'aime2024': ['ori', 'SG', 'SG_2', 'SG_3', 'CS'],
        'aime2025': ['ori', 'SG', 'CS'],
        'math-500': ['ori', 'SG'],
    }

    # Collect the subset of MATH-500 IDs that have SG variants
    math_sg_ids = set()
    with open('./data/MATH-500/SG.jsonl') as f:
        for line in f:
            math_sg_ids.add(json.loads(line)['id'])

    results = {}
    for dataset, splits in dataset_splits.items():
        print('=' * 40, f'Analyzing {dataset}', '=' * 40)
        for split in splits:
            run_rewards = []
            for run_idx in tqdm(range(16), desc=f'{dataset}-{split}'):
                result_path = os.path.join(result_dir, f'{dataset}-{split}-{run_idx}.jsonl')
                if not os.path.exists(result_path):
                    print(f'  Missing: {dataset}-{split}-{run_idx}')
                    continue

                # For math-500 ori, restrict to the IDs that also appear in SG
                idx_set = math_sg_ids if (dataset == 'math-500' and split == 'ori') else None
                reward_dict = load_result(result_path=result_path, idx_set=idx_set)
                run_rewards.append(np.mean(list(reward_dict.values())))

                if log_dir:
                    log_path = os.path.join(log_dir, f'{dataset}-{split}-{run_idx}.jsonl')
                    if not os.path.exists(log_path):
                        with open(log_path, 'w') as f:
                            json.dump(
                                [{'id': k, 'reward': v} for k, v in reward_dict.items()],
                                f, indent=4, ensure_ascii=False,
                            )

            if run_rewards:
                results[f'{dataset}-{split}'] = np.mean(run_rewards)

    # Compute the average SG score across the three AIME 2024 SG variants
    try:
        results['aime2024-SG_avg'] = np.mean([
            results['aime2024-SG'],
            results['aime2024-SG_2'],
            results['aime2024-SG_3'],
        ])
    except KeyError:
        pass

    for key in sorted(results):
        print(f'{key}: {results[key] * 100:.2f}')

    return results


if __name__ == '__main__':
    result_dir = sys.argv[1]
    analyze_new_model_sampling_results(result_dir, log_dir=None)
