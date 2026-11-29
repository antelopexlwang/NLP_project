import os
import sys
import json
import argparse

import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


def parse_args():
    parser = argparse.ArgumentParser(description="Run vLLM batch inference on a ContextMATH dataset split.")
    parser.add_argument("--model_path", type=str, required=True, help="Local path to the model.")
    parser.add_argument("--data_path", type=str, required=True, help="Path to the input JSONL file.")
    parser.add_argument("--output_path", type=str, required=True, help="Path for the output JSONL file.")
    parser.add_argument("--question_field", type=str, default='question', help="Field name for the question.")
    parser.add_argument("--answer_field", type=str, default='answer', help="Field name for the ground-truth answer.")
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    parser.add_argument("--n", type=int, default=1, help="Number of independent samples per prompt.")
    parser.add_argument("--gpu_num", type=int, default=1, help="Number of GPUs (tensor parallel size).")
    parser.add_argument("--case_num", type=int, default=-1, help="Max samples to process (-1 = all).")
    parser.add_argument("--max_model_len", type=int, default=32768)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--override", action='store_true', help="Overwrite existing output file.")
    parser.add_argument("--force_thinking", action='store_true',
                        help="Append chain-of-thought instruction to each prompt.")
    parser.add_argument("--generation_config_path", type=str, default=None,
                        help="Path to a JSON generation config. Defaults to <model_path>/best_generation_config.json.")
    return parser.parse_args()


def load_data(data_path, case_num):
    """Load samples from a JSONL file, optionally capping at *case_num* entries."""
    data = []
    with open(data_path, 'r') as f:
        for line in f:
            data.append(json.loads(line))
            if case_num != -1 and len(data) >= case_num:
                break
    return data


def build_prompts(data, args, tokenizer, generation_config):
    """
    Convert raw question strings into model-ready prompt strings.

    Applies any ``input_format`` template from the generation config, optionally
    appends a chain-of-thought instruction, and wraps each prompt with the
    tokenizer's chat template.

    Args:
        data (list[dict]): Loaded dataset samples.
        args (argparse.Namespace): Parsed CLI arguments.
        tokenizer: HuggingFace tokenizer for the target model.
        generation_config (dict): Generation config dict (may contain ``input_format``).

    Returns:
        list[str]: Fully formatted prompt strings ready for vLLM.
    """
    raw_prompts = [x[args.question_field] for x in data] * args.n

    if 'input_format' in generation_config:
        prompts = [generation_config['input_format'].replace('{question}', p.strip()) for p in raw_prompts]
        generation_config.pop('input_format', None)
    else:
        prompts = [p.strip() for p in raw_prompts]
        if args.force_thinking:
            prompts = [p + ' Please reason step by step, and put your final answer within \\boxed{}.' for p in prompts]

    # Qwen3 models do not support the `enable_thinking` kwarg
    is_qwen3 = os.path.basename(args.model_path).startswith('Qwen3')
    chat_template_kwargs = {} if is_qwen3 else {"enable_thinking": True}

    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            **chat_template_kwargs,
        )
        for prompt in prompts
    ]
    return prompts


if __name__ == "__main__":
    args = parse_args()

    # Skip if output already exists and override is not requested
    if os.path.exists(args.output_path) and not args.override:
        print(f'Output file already exists: {args.output_path}')
        sys.exit(0)

    output_dir = os.path.dirname(args.output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    data = load_data(args.data_path, args.case_num)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)

    # Load generation config
    config_path = (
        args.generation_config_path
        if args.generation_config_path
        else os.path.join(args.model_path, 'best_generation_config.json')
    )
    if not os.path.exists(config_path):
        raise ValueError(f'Generation config not found: {config_path}')
    with open(config_path) as f:
        generation_config = json.load(f)
    assert 'temperature' in generation_config, "Generation config must contain 'temperature'."
    generation_config.pop('do_sample', None)

    prompts = build_prompts(data, args, tokenizer, generation_config)

    llm = LLM(
        model=args.model_path,
        tensor_parallel_size=args.gpu_num,
        dtype='bfloat16',
        gpu_memory_utilization=args.gpu_memory_utilization,
        trust_remote_code=True,
        max_model_len=args.max_model_len,
        swap_space=4,
        seed=args.seed,
    )
    sampling_params = SamplingParams(n=1, max_tokens=args.max_model_len, **generation_config)
    outputs = llm.generate(prompts, sampling_params)

    with open(args.output_path, 'w', encoding='utf-8') as f:
        for case_idx, (case, output) in enumerate(zip(data, outputs)):
            # When n > 1, gather all samples for this case from the interleaved output list
            if args.n > 1:
                generated_text = [outputs[case_idx + i * len(data)].outputs[0].text for i in range(args.n)]
            else:
                generated_text = outputs[case_idx].outputs[0].text

            f.write(json.dumps({
                'idx': case['id'],
                'prompt': output.prompt,
                'generated_text': generated_text,
                'answer': case[args.answer_field],
            }, ensure_ascii=False) + '\n')
