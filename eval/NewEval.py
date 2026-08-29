"""Evaluate EASD generation outputs.

The evaluator supports the two output formats used by this repository:

1. one answer per example in ``answer``;
2. multiple answers per example in ``answers`` or ``generations``.

Input files may use either JSON or JSONL serialization. Accuracy is computed
with the answer extraction and grading utilities used by the EASD experiments.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from utils.grader import check_is_correct
from utils.parser import extract_answer


SUPPORTED_SUFFIXES = {".json", ".jsonl"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate EASD output files.")
    parser.add_argument(
        "data_path",
        type=Path,
        help="One .json or .jsonl result file.",
    )
    parser.add_argument(
        "--output-key",
        default="output",
        help="Field containing the gold answer (default: output).",
    )
    parser.add_argument(
        "--summary-path",
        type=Path,
        default=None,
        help="Optional JSON path for the complete evaluation summary.",
    )
    return parser.parse_args()


def load_records(path: Path) -> list[dict[str, Any]]:
    """Load a JSON array or a JSONL file."""
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Empty result file: {path}")

    if text.startswith("["):
        records = json.loads(text)
    else:
        records = []
        for line_number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number} of {path}"
                ) from exc

    if not isinstance(records, list) or not all(
        isinstance(record, dict) for record in records
    ):
        raise ValueError(f"Expected a list of JSON objects in {path}")
    if not records:
        raise ValueError(f"No records found in {path}")
    return records


def extract_answer_candidates(record: dict[str, Any]) -> list[str]:
    """Return generated answer strings from any supported output schema."""
    answers = record.get("answers")
    if isinstance(answers, list):
        return ["" if answer is None else str(answer) for answer in answers]

    generations = record.get("generations")
    if isinstance(generations, list):
        candidates: list[str] = []
        for generation in generations:
            if isinstance(generation, dict):
                answer = generation.get("answer")
                if answer is None:
                    completion = generation.get("completion_output")
                    if isinstance(completion, dict):
                        answer = completion.get("text")
                candidates.append("" if answer is None else str(answer))
            else:
                candidates.append("" if generation is None else str(generation))
        return candidates

    if record.get("answer") is not None:
        return [str(record["answer"])]
    return []


def grade_answer(raw_answer: str, gold_answer: Any) -> bool:
    # All released EASD reasoning outputs use the same boxed-answer format.
    predicted = extract_answer(raw_answer, "olympia")
    return bool(check_is_correct(predicted, gold_answer))


def evaluate_single_answer(
    records: list[dict[str, Any]], output_key: str
) -> dict[str, Any]:
    correct_indices: list[int] = []
    missing_predictions: list[int] = []
    evaluated = 0

    for index, record in enumerate(records):
        if record.get(output_key) is None:
            continue
        evaluated += 1
        candidates = extract_answer_candidates(record)
        if not candidates:
            missing_predictions.append(index)
            continue
        if grade_answer(candidates[0], record[output_key]):
            correct_indices.append(index)

    if evaluated == 0:
        raise ValueError(f"No records contain the gold-answer field {output_key!r}")

    correct = len(correct_indices)
    return {
        "mode": "single_answer",
        "correct": correct,
        "total": evaluated,
        "accuracy": correct / evaluated,
        "missing": len(missing_predictions),
        "correct_indices": correct_indices,
        "missing_indices": missing_predictions,
    }


def evaluate_answers_by_index(
    records: list[dict[str, Any]], output_key: str
) -> dict[str, Any]:
    max_candidates = max(len(extract_answer_candidates(record)) for record in records)
    if max_candidates <= 1:
        raise ValueError("No multi-answer records were found")

    per_index: list[dict[str, Any]] = []
    for candidate_index in range(max_candidates):
        correct_indices: list[int] = []
        missing_indices: list[int] = []
        evaluated = 0

        for row_index, record in enumerate(records):
            if record.get(output_key) is None:
                continue
            evaluated += 1
            candidates = extract_answer_candidates(record)
            if candidate_index >= len(candidates):
                missing_indices.append(row_index)
                continue
            if grade_answer(candidates[candidate_index], record[output_key]):
                correct_indices.append(row_index)

        correct = len(correct_indices)
        per_index.append(
            {
                "index": candidate_index,
                "correct": correct,
                "total": evaluated,
                "accuracy": correct / evaluated if evaluated else 0.0,
                "missing": len(missing_indices),
                "correct_indices": correct_indices,
                "missing_indices": missing_indices,
            }
        )

    return {
        "mode": "answers_by_index",
        "num_answer_slots": max_candidates,
        "per_index": per_index,
    }


def evaluate_file(path: Path, output_key: str) -> dict[str, Any]:
    records = load_records(path)
    is_multi_answer = any(
        len(extract_answer_candidates(record)) > 1 for record in records
    )
    metrics = (
        evaluate_answers_by_index(records, output_key)
        if is_multi_answer
        else evaluate_single_answer(records, output_key)
    )
    return {
        "source_file": str(path),
        "num_records": len(records),
        **metrics,
    }


def validate_result_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Result file not found: {path}")
    if path.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise ValueError("The result file must use a .json or .jsonl extension")


def print_summary(summary: dict[str, Any]) -> None:
    print(f"\n{summary['source_file']}")
    if summary["mode"] == "single_answer":
        print(
            f"accuracy: {summary['accuracy'] * 100:.2f}% "
            f"({summary['correct']}/{summary['total']}), "
            f"missing: {summary['missing']}"
        )
        return

    for result in summary["per_index"]:
        print(
            f"answer[{result['index']}]: {result['accuracy'] * 100:.2f}% "
            f"({result['correct']}/{result['total']}), "
            f"missing: {result['missing']}"
        )


def main() -> None:
    args = parse_args()
    validate_result_file(args.data_path)
    summary = evaluate_file(args.data_path, args.output_key)
    print_summary(summary)

    if args.summary_path is not None:
        args.summary_path.parent.mkdir(parents=True, exist_ok=True)
        args.summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"\nsummary saved to: {args.summary_path}")


if __name__ == "__main__":
    main()
