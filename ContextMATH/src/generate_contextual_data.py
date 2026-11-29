import os
import sys
import json
import re
import functools
from multiprocessing import Pool

from azure.identity import (
    AzureCliCredential,
    ManagedIdentityCredential,
    ChainedTokenCredential,
    DefaultAzureCredential,
    get_bearer_token_provider,
)
from dotenv import load_dotenv
from openai import AzureOpenAI
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEPLOYMENT_NAME = 'o1-mini_2024-09-12'
PROCESS_NUM = 2

# Toggle between SG and CS generation by (un)commenting the lines below.
GENERATE_PROMPT_PATH = './prompts/gen_SG.txt'
VERIFY_PROMPT_PATH   = './prompts/verify_SG.txt'
REVISE_PROMPT_PATH   = './prompts/revise_SG.txt'

# GENERATE_PROMPT_PATH = './prompts/gen_CS.txt'
# VERIFY_PROMPT_PATH   = './prompts/verify_CS.txt'
# REVISE_PROMPT_PATH   = './prompts/revise_CS.txt'

# Module-level client shared within each worker process
_process_client = None


# ---------------------------------------------------------------------------
# Client initialisation
# ---------------------------------------------------------------------------

def initialize_client():
    """Create and return an AzureOpenAI client. Configure credentials here."""
    client = None  # Replace with your actual client initialisation
    return client


def _init_worker():
    """Pool initialiser: create one client per worker process."""
    global _process_client
    print("Initializing client for a new worker process...")
    _process_client = initialize_client()


# ---------------------------------------------------------------------------
# Model call
# ---------------------------------------------------------------------------

def call_model(client, messages, json_object=False):
    """
    Send *messages* to the deployment and return the response text.

    Args:
        client: AzureOpenAI client instance.
        messages (list[dict]): Chat messages in OpenAI format.
        json_object (bool): Request JSON-mode output when True.

    Returns:
        str: The model's response text.
    """
    kwargs = {"model": DEPLOYMENT_NAME, "messages": messages}
    if json_object:
        kwargs["response_format"] = {"type": "json_object"}
    response = client.chat.completions.create(**kwargs)
    return response.choices[0].message.content


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

def parse_steps(input_text):
    """
    Extract the three structured sections from an SG generation response.

    The expected format contains ``[Step 1]``, ``[Step 2]``, and
    ``[Step 3] Question:`` sections.

    Args:
        input_text (str): Raw model response text.

    Returns:
        tuple:
            - step1_list (list[str]): Concept-mapping bullet points.
            - step2_list (list[str]): Relationship-mapping bullet points.
            - step3_question (str): The generated contextual question.
            On parse failure all three values are empty / empty string.
    """
    def extract_bullets(text):
        lines = text.strip().split('\n')
        return [re.sub(r"^\d+\.\s*", "", line).strip() for line in lines if line.strip()]

    step1_match = re.search(r"\[*Step 1\]*(.*?)(?=\[*Step 2\]*|\Z)", input_text, re.DOTALL)
    step2_match = re.search(r"\[*Step 2\]*(.*?)(?=\[*Step 3\]*|\Z)", input_text, re.DOTALL)
    step3_match = re.search(r"\[*Step 3\]*\s*Question:(.*)", input_text, re.DOTALL)

    try:
        step1_list     = extract_bullets(step1_match.group(1)) if step1_match else []
        step2_list     = extract_bullets(step2_match.group(1)) if step2_match else []
        step3_question = step3_match.group(1).strip() if step3_match else ""
    except Exception as e:
        print(f"Error parsing steps: {e}\n{input_text}")
        step1_list, step2_list, step3_question = [], [], ""

    return step1_list, step2_list, step3_question


def parse_verification(text):
    """
    Extract the pass/fail verdict from a verification response.

    Args:
        text (str): Verification response containing
            ``[Overall Assessment] - Pass`` or ``[Overall Assessment] - Fail``.

    Returns:
        bool | None: True for Pass, False for Fail, None if not found.
    """
    match = re.search(r"\[Overall Assessment\]\s*-\s*(Pass|Fail)", text, re.IGNORECASE)
    if not match:
        return None
    verdict = match.group(1).strip().lower()
    return True if verdict == "pass" else False


# ---------------------------------------------------------------------------
# Generation / verification / revision pipeline
# ---------------------------------------------------------------------------

def generation_step(client, line, generate_index, messages, is_SG=True):
    """
    Run one generation attempt and store the result in *line*.

    Retries up to 3 times until a parsable response is obtained.  The raw
    response and instruction are always stored for debugging.

    Args:
        client: AzureOpenAI client.
        line (dict): Current sample dict (modified in-place).
        generate_index (int): Index of this generation attempt (0 = initial, 1 = revision, …).
        messages (list[dict]): Chat messages to send.
        is_SG (bool): True for Scenario Grounding, False for Complexity Scaling.

    Returns:
        dict: Updated *line* dict.
    """
    if f'gen{generate_index}' in line:
        return line  # Already generated; skip

    for _ in range(3):
        response_text = call_model(client, messages=messages)
        response_text = response_text.replace("**", "")

        if is_SG:
            step1_list, step2_list, step3_question = parse_steps(response_text)
            if step1_list and step2_list and step3_question:
                line[f'gen{generate_index}'] = {
                    "concept_mapping": step1_list,
                    "relationship_mapping": step2_list,
                    "question": step3_question,
                }
                break
            else:
                print("Not parsable:", response_text)
        else:
            if "Enhanced Contextual Math Problem:" in response_text:
                line[f'gen{generate_index}'] = {
                    'question': response_text.split("Enhanced Contextual Math Problem:")[-1].strip()
                }
                break

    # Always store the raw output and instruction for debugging
    line[f'gen_instruction{generate_index}'] = messages if len(messages) > 1 else messages[0]['content']
    line[f'gen{generate_index}_raw'] = response_text
    line[f'verified{generate_index}'] = False
    return line


def verify_revise(client, line, verify_prompt, revise_prompt, is_SG=True):
    """
    Verify the generated problem and revise it once if verification fails.

    Runs up to ``max_verify_steps`` (2) rounds of verify → revise.  On the
    final round no further revision is attempted.

    Args:
        client: AzureOpenAI client.
        line (dict): Sample dict containing at least ``gen0``.
        verify_prompt (str): Verification prompt template.
        revise_prompt (str): Revision prompt template.
        is_SG (bool): True for SG, False for CS.

    Returns:
        dict: Updated *line* with ``final_verified`` and ``final_*`` fields.
    """
    assert 'gen0' in line, "Line must contain 'gen0' before verification."

    if 'final_verified' in line:
        return line  # Already processed

    max_verify_steps = 2
    for step in range(max_verify_steps):
        # --- Verification ---
        if f'verify{step}' in line:
            verification_text = line[f'verify{step}']
        else:
            if is_SG:
                verify_input = (
                    verify_prompt
                    .replace("{original_problem_placeholder}", line['question'])
                    .replace("{concept_mappings_list_placeholder}", json.dumps(line[f'gen{step}']['concept_mapping']))
                    .replace("{relationship_mappings_list_placeholder}", json.dumps(line[f'gen{step}']['relationship_mapping']))
                    .replace("{real_world_problem_text_placeholder}", line[f'gen{step}']['question'])
                )
            else:
                verify_input = (
                    verify_prompt
                    .replace("{original_problem_placeholder}", line['question'])
                    .replace("{real_world_problem_text_placeholder}", line[f'gen{step}']['question'])
                )
            verification_text = call_model(client, messages=[{"role": "user", "content": verify_input}])
            verification_text = verification_text.replace("**", "")
            line[f'verify_instruction{step}'] = verify_input
            line[f'verify{step}'] = verification_text

        passed = parse_verification(verification_text)
        line[f'verified{step}'] = passed

        if passed:
            line['final_verified'] = True
            for k, v in line[f'gen{step}'].items():
                line[f'final_{k}'] = v
            return line

        if step == max_verify_steps - 1:
            # Last step: mark as failed without further revision
            line['final_verified'] = False
            return line

        # --- Revision (only between steps) ---
        if f'gen{step + 1}' not in line:
            revise_input = revise_prompt.replace("{feedback_placeholder}", verification_text)
            revision_messages = [
                {"role": "user",      "content": line['gen_instruction0']},
                {"role": "assistant", "content": line[f'gen{step}_raw']},
                {"role": "user",      "content": revise_input},
            ]
            line = generation_step(client, line, step + 1, revision_messages, is_SG=is_SG)

    return line


def worker_func(line, generate_prompt, verify_prompt, revise_prompt):
    """
    Process a single sample through the full generate → verify → revise pipeline.

    Retries the entire pipeline up to 3 times on unexpected exceptions.

    Args:
        line (dict): Input sample with at least ``question`` and ``id`` keys.
        generate_prompt (str): Generation prompt template.
        verify_prompt (str): Verification prompt template.
        revise_prompt (str): Revision prompt template.

    Returns:
        dict | None: Processed sample, or None if all retries failed.
    """
    global _process_client
    for _ in range(3):
        try:
            generate_input = generate_prompt.replace("{original_problem_placeholder}", line['question'])
            line = generation_step(
                _process_client, line, generate_index=0,
                messages=[{"role": "user", "content": generate_input}],
            )
            line = verify_revise(_process_client, line, verify_prompt, revise_prompt)
            return line
        except Exception:
            continue
    return None


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main(input_path, output_path, mode='real_world', case_num=None):
    """
    Run the contextual data generation pipeline on *input_path*.

    Loads samples, skips already-processed ones (resume support), and writes
    results incrementally to *output_path*.

    Args:
        input_path (str): Path to the source JSONL file.
        output_path (str): Path for the output JSONL file.
            May contain ``{model}`` which is replaced with ``DEPLOYMENT_NAME``.
        mode (str): Generation mode. Currently only ``'real_world'`` is supported.
        case_num (int, optional): Maximum number of samples to process.

    Raises:
        ValueError: If input samples are missing required ``id`` / ``question`` keys.
        NotImplementedError: If an unsupported *mode* is specified.
    """
    # Load input data, stripping solution fields to avoid leakage
    data = []
    with open(input_path, 'r') as f:
        for line in f:
            entry = json.loads(line)
            for key in list(entry.keys()):
                if 'solution' in key:
                    del entry[key]
            data.append(entry)
            if case_num is not None and len(data) >= case_num:
                break

    if any('id' not in x or 'question' not in x for x in data):
        raise ValueError("Each input sample must contain 'id' and 'question' keys.")

    output_path = output_path.format(model=DEPLOYMENT_NAME)
    os.makedirs(os.path.dirname(output_path), exist_ok=True) if os.path.dirname(output_path) else None

    # Resume: skip samples that were already written to the output file
    finished_ids = set()
    if os.path.exists(output_path):
        with open(output_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    finished_ids.add(json.loads(line)['id'])

    data = [x for x in data if x['id'] not in finished_ids]

    if mode != 'real_world':
        raise NotImplementedError(f"Unsupported mode: '{mode}'.")

    # Load prompt templates
    with open(GENERATE_PROMPT_PATH) as f:
        generate_prompt = f.read()
    with open(VERIFY_PROMPT_PATH) as f:
        verify_prompt = f.read()
    with open(REVISE_PROMPT_PATH) as f:
        revise_prompt = f.read()

    worker = functools.partial(
        worker_func,
        generate_prompt=generate_prompt,
        verify_prompt=verify_prompt,
        revise_prompt=revise_prompt,
    )

    with open(output_path, 'a') as fOut, Pool(processes=PROCESS_NUM, initializer=_init_worker) as pool:
        for result in tqdm(
            pool.imap(worker, data),
            total=len(data),
            desc=f'Calling {DEPLOYMENT_NAME}',
        ):
            if result is not None:
                fOut.write(json.dumps(result, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    input_path  = sys.argv[1]
    output_path = sys.argv[2]
    main(input_path=input_path, output_path=output_path, mode='real_world')
