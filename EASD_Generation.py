"""Run Entropy-Aware Speculative Decoding (EASD) on a JSONL dataset.

This script intentionally contains only the EASD inference path. It requires
the repository's modified Transformers implementation, whose `generate` method
accepts `chosen_entropy` and returns EASD diagnostic fields.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Iterable

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate answers with Entropy-Aware Speculative Decoding."
    )
    parser.add_argument(
        "--target-model",
        required=True,
        help="Target model path or Hugging Face ID.",
    )
    parser.add_argument(
        "--draft-model",
        required=True,
        help="Draft model path or Hugging Face ID.",
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        required=True,
        help="Input JSONL file.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        required=True,
        help="Output JSONL file.",
    )
    parser.add_argument(
        "--chosen-entropy",
        type=float,
        required=True,
        help="EASD entropy threshold.",
    )
    parser.add_argument(
        "--question-key",
        default="question",
        help="Question field in each input object.",
    )
    parser.add_argument(
        "--answer-key",
        default="answer",
        help="Gold-answer field in each input object.",
    )
    parser.add_argument(
        "--task-type",
        choices=("math", "multiple_choice"),
        default="math",
        help="Prompt format to use.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=4096,
    )
    parser.add_argument(
        "--assistant-confidence-threshold",
        type=float,
        default=0.4,
    )
    parser.add_argument(
        "--target-device-map",
        default="auto",
        help="Transformers device_map for the target model (default: auto).",
    )
    parser.add_argument(
        "--draft-device-map",
        default="auto",
        help="Transformers device_map for the draft model (default: auto).",
    )
    parser.add_argument(
        "--dtype",
        choices=("bfloat16", "float16", "float32"),
        default="bfloat16",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip rows already written to the output file.",
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue

            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number} of {path}"
                ) from exc

            if not isinstance(item, dict):
                raise ValueError(
                    f"Line {line_number} of {path} is not a JSON object"
                )

            records.append(item)

    return records


def count_completed(path: Path) -> int:
    if not path.exists():
        return 0

    with path.open("r", encoding="utf-8") as handle:
        completed = 0

        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue

            try:
                json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Cannot resume: invalid JSON on line "
                    f"{line_number} of {path}"
                ) from exc

            completed += 1

    return completed


def build_prompt(tokenizer: Any, question: str, task_type: str) -> str:
    if task_type == "math":
        instruction = "Please reason step-by-step and put your final answer within \\boxed{}."
    else:
        instruction = "Please reason step-by-step and put your choice letter without any other text with \\boxed{} in the end."

    messages = [
        {
            "role": "user",
            "content": question + instruction,
        }
    ]

    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def entropy_bits(logits: torch.Tensor) -> torch.Tensor:
    """Calculate Shannon entropy in bits over the final vocabulary dimension."""
    log_probs = F.log_softmax(logits.float(), dim=-1)
    probs = log_probs.exp()

    return -(probs * log_probs).sum(dim=-1) / torch.log(
        torch.tensor(2.0, device=logits.device)
    )


def to_jsonable(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()

    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]

    if isinstance(value, dict):
        return {
            key: to_jsonable(item)
            for key, item in value.items()
        }

    return value


def get_diagnostic(outputs: Any, *names: str) -> Any:
    for name in names:
        if hasattr(outputs, name):
            return to_jsonable(getattr(outputs, name))

    return None


def generation_device(model: AutoModelForCausalLM) -> torch.device:
    """Return the device holding the target model's input embeddings."""
    return model.get_input_embeddings().weight.device


def generate_records(
    records: Iterable[dict[str, Any]],
    output_path: Path,
    target_model: AutoModelForCausalLM,
    draft_model: AutoModelForCausalLM,
    tokenizer: Any,
    args: argparse.Namespace,
    start_index: int,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    mode = "a" if args.resume else "w"
    input_device = generation_device(target_model)

    with output_path.open(mode, encoding="utf-8") as output_file:
        for index, record in enumerate(records):
            if index < start_index:
                continue

            if args.question_key not in record:
                raise KeyError(
                    f"Record {index} has no "
                    f"{args.question_key!r} field"
                )

            question = str(record[args.question_key])
            prompt = build_prompt(
                tokenizer,
                question,
                args.task_type,
            )
            inputs = tokenizer.encode(
                prompt,
                return_tensors="pt",
            ).to(input_device)

            draft_model.generation_config.assistant_confidence_threshold = (
                args.assistant_confidence_threshold
            )

            outputs = target_model.generate(
                inputs,
                assistant_model=draft_model,
                do_sample=False,
                max_new_tokens=args.max_new_tokens,
                output_scores=True,
                return_dict_in_generate=True,
                chosen_entropy=args.chosen_entropy,
            )

            answer = tokenizer.decode(
                outputs[0][0][inputs.shape[-1]:]
            )

            token_entropies = [
                float(
                    entropy_bits(step_logits)
                    .reshape(-1)[0]
                    .cpu()
                )
                for step_logits in outputs.scores
            ]

            result = {
                "index": index,
                "input": question,
                "output": record.get(args.answer_key),
                "answer": answer,
                "entropy": token_entropies,
                "chosen_entropy": args.chosen_entropy,
                "candidate_list": get_diagnostic(
                    outputs,
                    "candidate_list",
                    "caandidate_list",
                ),
                "valid_result": get_diagnostic(
                    outputs,
                    "valid_result",
                ),
                "matches": get_diagnostic(
                    outputs,
                    "matches",
                ),
                "punish_list": get_diagnostic(
                    outputs,
                    "whole_punish_list",
                    "punish_list",
                ),
            }

            output_file.write(
                json.dumps(result, ensure_ascii=False) + "\n"
            )
            output_file.flush()

            print(f"[{index + 1}] generated", flush=True)


def main() -> None:
    args = parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError(
            "EASD reproduction requires at least one CUDA GPU"
        )

    dtype = getattr(torch, args.dtype)
    records = read_jsonl(args.data_path)

    completed = (
        count_completed(args.output_path)
        if args.resume
        else 0
    )

    if completed > len(records):
        raise ValueError(
            "Output contains more rows than the input dataset"
        )

    tokenizer = AutoTokenizer.from_pretrained(
        args.target_model
    )
    draft_tokenizer = AutoTokenizer.from_pretrained(
        args.draft_model
    )

    if (
        tokenizer.get_vocab() != draft_tokenizer.get_vocab()
        or tokenizer.all_special_ids
        != draft_tokenizer.all_special_ids
    ):
        raise ValueError(
            "Target and draft tokenizers must have identical "
            "vocabularies for EASD."
        )

    target_model = AutoModelForCausalLM.from_pretrained(
        args.target_model,
        device_map=args.target_device_map,
        torch_dtype=dtype,
    )
    draft_model = AutoModelForCausalLM.from_pretrained(
        args.draft_model,
        device_map=args.draft_device_map,
        torch_dtype=dtype,
    )

    started_at = time.perf_counter()

    generate_records(
        records,
        args.output_path,
        target_model,
        draft_model,
        tokenizer,
        args,
        completed,
    )

    elapsed = time.perf_counter() - started_at

    print(
        f"Finished {len(records) - completed} records "
        f"in {elapsed:.2f} seconds."
    )


if __name__ == "__main__":
    main()