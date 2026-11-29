#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# sampling_new_model.sh
#
# Run vLLM batch inference for a new model across all ContextMATH splits.
#
# Usage:
#   bash scripts/sampling_new_model.sh \
#       <name> <model_path> [max_model_len] [devices] \
#       [generation_config_path] [max_run_idx] [output_dir]
#
# Arguments:
#   name                  Subdirectory name under <output_dir> for results.
#   model_path            Local path to the model checkpoint.
#   max_model_len         Maximum context length (default: 32768).
#   devices               Comma-separated CUDA device IDs (default: 0).
#   generation_config_path  Path to a JSON generation config (optional).
#   max_run_idx           Last run index, inclusive (default: 15 → 16 runs).
#   output_dir            Root output directory (default: ./output/sampling_results).
# ---------------------------------------------------------------------------

name=$1
model_path=$2
max_model_len=${3:-32768}
devices=${4:-0}
generation_config_path=$5
max_run_idx=${6:-15}
output_dir=${7:-"./output/sampling_results"}

# Derive tensor-parallel size from the number of comma-separated device IDs
gpu_num=$(IFS=',' read -ra arr <<< "$devices"; echo "${#arr[@]}")

# Build optional generation-config argument
if [ -n "$generation_config_path" ]; then
    gen_config_arg="--generation_config_path ${generation_config_path}"
else
    gen_config_arg=""
fi

for ((run_idx=0; run_idx<=max_run_idx; run_idx++)); do

    # ------------------------------------------------------------------
    # Original (unmodified) problems – uncomment to evaluate on Ori split
    # ------------------------------------------------------------------
    # for dataset in "AIME 2024" "AIME 2025" "MATH-500"; do
    #     CUDA_VISIBLE_DEVICES=$devices python3 src/vllm_inference.py \
    #         --model_path          ${model_path} \
    #         --data_path           data/${dataset}/data.jsonl \
    #         --output_path         ${output_dir}/${name}/${dataset}-ori-${run_idx}.jsonl \
    #         --gpu_num             $gpu_num \
    #         --n                   1 \
    #         --max_model_len       $max_model_len \
    #         --seed                $run_idx \
    #         --force_thinking \
    #         $gen_config_arg
    # done

    # ------------------------------------------------------------------
    # Scenario Grounding (SG) split
    # ------------------------------------------------------------------
    for dataset in "AIME 2024" "AIME 2025" "MATH-500"; do
        CUDA_VISIBLE_DEVICES=$devices python3 src/vllm_inference.py \
            --model_path          ${model_path} \
            --data_path           data/${dataset}/SG.jsonl \
            --output_path         ${output_dir}/${name}/${dataset}-SG-${run_idx}.jsonl \
            --gpu_num             $gpu_num \
            --n                   1 \
            --max_model_len       $max_model_len \
            --seed                $run_idx \
            --force_thinking \
            $gen_config_arg
    done

    # ------------------------------------------------------------------
    # Complexity Scaling (CS) split
    # ------------------------------------------------------------------
    for dataset in "AIME 2024" "AIME 2025"; do
        CUDA_VISIBLE_DEVICES=$devices python3 src/vllm_inference.py \
            --model_path          ${model_path} \
            --data_path           data/${dataset}/CS.jsonl \
            --output_path         ${output_dir}/${name}/${dataset}-CS-${run_idx}.jsonl \
            --gpu_num             $gpu_num \
            --n                   1 \
            --max_model_len       $max_model_len \
            --seed                $run_idx \
            --force_thinking \
            $gen_config_arg
    done

    # ------------------------------------------------------------------
    # AIME 2024 additional SG variants (SG_2 and SG_3)
    # ------------------------------------------------------------------
    for version in 2 3; do
        CUDA_VISIBLE_DEVICES=$devices python3 src/vllm_inference.py \
            --model_path          ${model_path} \
            --data_path           "data/AIME 2024/SG_${version}.jsonl" \
            --output_path         "${output_dir}/${name}/AIME 2024-SG_${version}-${run_idx}.jsonl" \
            --gpu_num             $gpu_num \
            --n                   1 \
            --max_model_len       $max_model_len \
            --seed                $run_idx \
            --force_thinking \
            $gen_config_arg
    done

done
