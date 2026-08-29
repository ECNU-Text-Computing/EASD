# Entropy-Aware Token Rejection for Improving Speculative Decoding

## Overview

Speculative decoding uses a lightweight draft model to propose tokens and a stronger target model to verify them. Standard speculative decoding is designed primarily for acceleration and normally treats target-verified tokens as reliable. EASD identifies a specific failure mode called **uncertain agreement**: the draft and target models are both uncertain, but their top candidate sets strongly overlap.

When uncertain agreement is detected, EASD rejects the aligned token and resamples from the target distribution. This lightweight, training-free change can prevent an early low-confidence token from propagating into an incorrect reasoning trajectory.

## Environment

The paper experiments were conducted on 8 NVIDIA A800 GPUs. We recommend Python 3.10 or 3.11 and a CUDA-compatible PyTorch installation.

```bash
conda create -n easd python=3.10 -y
conda activate easd
pip install -r requirements.txt
```

## Data format

Generation input uses JSON Lines, with one JSON object per line:

```json
{"question": "What is 2 + 2?", "answer": "4"}
```

Use `--question-key problem` for datasets such as MATH500 whose question field is named `problem`. The gold-answer field is retained in the generation output for subsequent evaluation.

## Run EASD

The following example reproduces deterministic EASD generation using a Qwen2.5-7B draft model and a Qwen2.5-32B target model:

```bash
CUDA\_VISIBLE\_DEVICES=0,1,2 python EASD\_Generation.py \\
  --target-model /path/to/Qwen2.5-32B-Instruct \\
  --draft-model /path/to/Qwen2.5-7B-Instruct \\
  --data-path /path/to/test.jsonl \\
  --output-path output/easd\_result.jsonl \\
  --chosen-entropy 2.0 \\
  --question-key question \\
  --answer-key answer \\
  --task-type math \\
  --target-device-map auto \\
  --draft-device-map auto
```

Add `--resume` to continue an interrupted run. For multiple-choice benchmarks such as GPQA-Diamond, use `--task-type multiple\_choice`.

## Evaluate outputs

Evaluate one generated result file:

```bash
python NewEval.py output/easd\_result.jsonl
```

`NewEval.py` evaluates one JSON or JSONL file at a time. The evaluator supports the repository's single-answer `answer` format and multi-answer `answers`/`generations` formats. All released reasoning outputs use the same boxed-answer extraction logic, so no dataset-specific argument is required. For multi-answer files, the evaluator reports accuracy separately for each generation index, matching the evaluation behavior used in the experiments.

Each standard evaluation reports the number correct, total evaluated examples, accuracy, missing predictions, and correct-example indices.

