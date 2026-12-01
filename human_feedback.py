"""
Human-in-the-Loop Feedback & Dataset Merger.

Allows the AI to learn directly from human interactions, corrections,
and personality preferences:
1. Interactive mode: Record a human prompt + preferred/corrected AI response
   into `data/human_feedback.jsonl`.
2. Merge mode (`--merge`): Combines `data/train_dataset.jsonl` and
   `data/human_feedback.jsonl` into `data/merged_train.jsonl`, giving human
   feedback extra weight so the model adapts to human style & corrections.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List

from config import (
    AI_PERSONALITY_PROMPT,
    HUMAN_FEEDBACK_PATH,
    MERGED_DATASET_PATH,
    TRAIN_DATASET_PATH,
)


def save_human_feedback(
    prompt: str,
    preferred_response: str,
    category: str = "human_feedback",
    path: Path = HUMAN_FEEDBACK_PATH,
) -> None:
    """Save a human-approved or human-corrected example in ShareGPT format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "category": category,
        "conversations": [
            {"from": "system", "value": AI_PERSONALITY_PROMPT},
            {"from": "human", "value": prompt.strip()},
            {"from": "gpt", "value": preferred_response.strip()},
        ],
    }
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> List[Dict]:
    if not path.exists():
        return []
    rows: List[Dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def merge_datasets(
    human_weight: int = 3,
    train_path: Path = TRAIN_DATASET_PATH,
    feedback_path: Path = HUMAN_FEEDBACK_PATH,
    output_path: Path = MERGED_DATASET_PATH,
) -> int:
    """
    Merge synthetic dataset and human feedback dataset into `merged_train.jsonl`.
    Human feedback rows are repeated `human_weight` times so the model
    prioritizes human-taught personality and corrections during fine-tuning.
    """
    synthetic_rows = _read_jsonl(train_path)
    human_rows = _read_jsonl(feedback_path)

    merged = list(synthetic_rows)
    for _ in range(max(1, human_weight)):
        merged.extend(human_rows)

    random.shuffle(merged)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for row in merged:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        f"Merged {len(synthetic_rows)} synthetic + {len(human_rows)}x{human_weight} "
        f"human feedback = {len(merged)} total samples -> {output_path}"
    )
    return len(merged)


def interactive_loop() -> None:
    """Simple CLI to teach the AI new responses or personality examples."""
    print("=== Human-in-the-Loop Feedback Collector ===")
    print("Type 'quit' as the prompt to exit.\n")
    while True:
        prompt = input("Human prompt: ").strip()
        if prompt.lower() in {"quit", "exit", "q"}:
            break
        if not prompt:
            continue
        print("Enter the ideal/corrected AI response (end with an empty line):")
        lines: List[str] = []
        while True:
            line = input()
            if line == "":
                break
            lines.append(line)
        response = "\n".join(lines).strip()
        if not response:
            print("Skipped (empty response).\n")
            continue
        save_human_feedback(prompt, response)
        print(f"Saved to {HUMAN_FEEDBACK_PATH}!\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Human feedback collector & dataset merger")
    parser.add_argument("--merge", action="store_true", help="Merge train + human feedback datasets")
    parser.add_argument("--human-weight", type=int, default=3, help="Oversampling factor for human feedback")
    args = parser.parse_args()

    if args.merge:
        merge_datasets(human_weight=args.human_weight)
    else:
        interactive_loop()


if __name__ == "__main__":
    main()
