"""
Synthetic Dataset Generator powered by SmartDatasetRevolver.

Generates a balanced Coding (75%) + General Knowledge/History (25%) dataset
with The Judge verifying code completeness and formatting, and automatic
model discovery fallback if any curated models fail.

Usage:
    python generate_dataset.py --test-chambers
    python generate_dataset.py --count 200 --concurrency 4
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import random
from pathlib import Path
from typing import Dict, List, Set, Tuple

from config import (
    AI_PERSONALITY_PROMPT,
    CODING_TOPICS,
    DATA_DIR,
    EMOTION_PSYCHOLOGY_TOPICS,
    GENERAL_TOPICS,
    TRAIN_DATASET_PATH,
    load_env_file,
)
from custom_revolver import SmartDatasetRevolver, collect_env_api_keys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("generate_dataset")


def load_existing_prompts(path: Path) -> Set[str]:
    """Load already-generated human prompts to allow safe resume without duplicates."""
    seen: Set[str] = set()
    if not path.exists():
        return seen
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                for msg in row.get("conversations", []):
                    if msg.get("from") == "human":
                        seen.add(msg.get("value", "").strip())
            except json.JSONDecodeError:
                continue
    return seen


def append_sample(path: Path, prompt: str, answer: str, category: str) -> None:
    """Append a single ShareGPT-formatted training sample to JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "category": category,
        "conversations": [
            {"from": "system", "value": AI_PERSONALITY_PROMPT},
            {"from": "human", "value": prompt},
            {"from": "gpt", "value": answer},
        ],
    }
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


async def brainstorm_prompts(
    rev: SmartDatasetRevolver,
    topic: str,
    category: str,
    batch_size: int = 5,
) -> List[Tuple[str, str]]:
    """Ask the teacher ensemble to generate diverse, realistic user prompts."""
    if category == "coding":
        instruction = (
            f"Generate {batch_size} diverse, realistic, practical user coding questions or "
            f"debugging tasks about: '{topic}'. "
            "Mix difficulty levels (beginner, intermediate, advanced). "
            "Return ONLY a JSON array of strings, no markdown fences, no extra text."
        )
    elif category == "psychology":
        instruction = (
            f"Generate {batch_size} realistic, emotionally relatable user messages about: '{topic}'. "
            "Write them like real humans talking to a trusted AI friend (e.g., feeling burnt out, overthinking, "
            "struggling with motivation, or curious about human psychology). "
            "Return ONLY a JSON array of strings, no markdown fences, no extra text."
        )
    else:
        instruction = (
            f"Generate {batch_size} diverse, engaging user questions about: '{topic}'. "
            "Include historical context, 'why/how' questions, and clear factual queries. "
            "Return ONLY a JSON array of strings, no markdown fences, no extra text."
        )

    raw = await rev.ask(instruction)
    if not raw:
        return []

    cleaned = raw.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        cleaned = "\n".join(
            line for line in lines if not line.strip().startswith("```")
        ).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, list):
            return [
                (str(item).strip(), category)
                for item in parsed
                if isinstance(item, str) and len(item.strip()) > 12
            ]
    except json.JSONDecodeError:
        # Fallback: extract non-empty lines if JSON parsing fails
        prompts = []
        for line in cleaned.splitlines():
            line = line.strip().lstrip("0123456789.-) ").strip('"').strip("'")
            if len(line) > 15:
                prompts.append((line, category))
        return prompts[:batch_size]

    return []


async def generate_answer(
    rev: SmartDatasetRevolver,
    sem: asyncio.Semaphore,
    prompt: str,
    category: str,
) -> Tuple[str, str, str] | None:
    """Generate a Judge-verified answer for one prompt."""
    async with sem:
        try:
            answer = await rev.ask(prompt)
            if not answer or len(answer.strip()) < 30:
                return None
            return (prompt, answer.strip(), category)
        except Exception as exc:
            log.warning("Generation failed for prompt '%s...': %s", prompt[:40], exc)
            return None


async def run_pipeline(args: argparse.Namespace) -> None:
    load_env_file()
    api_keys = collect_env_api_keys()
    if not api_keys:
        log.error(
            "No API keys found! Copy .env.example to .env and add at least one key "
            "(GROQ_API_KEY, GEMINI_API_KEY, OPENROUTER_API_KEY, etc.)."
        )
        return

    async with SmartDatasetRevolver(timeout=35.0, race_mode="hedged") as rev:
        registered = await rev.setup_providers(api_keys)
        log.info("Registered providers & chambers: %s", registered)

        if args.test_chambers:
            log.info("Running chamber test query...")
            reply = await rev.ask("Write a 3-line Python function to check if a number is prime.")
            print("\n--- Test Reply ---\n" + str(reply) + "\n------------------")
            await rev.ensure_healthy_chambers()
            print("Chamber status:", json.dumps(rev.get_status(), indent=2))
            return

        DATA_DIR.mkdir(parents=True, exist_ok=True)
        seen_prompts = load_existing_prompts(TRAIN_DATASET_PATH)
        log.info("Existing samples in %s: %d", TRAIN_DATASET_PATH.name, len(seen_prompts))

        target_total = args.count
        if args.psychology_only:
            coding_target = 0
            general_target = 0
            psych_target = target_total
        else:
            coding_target = int(target_total * args.coding_ratio)
            psych_target = int(target_total * args.psychology_ratio)
            general_target = max(0, target_total - coding_target - psych_target)

        # Step 1: Collect diverse prompts
        prompt_pool: List[Tuple[str, str]] = []
        batch_size = 5

        log.info(
            "Brainstorming ~%d coding, ~%d general/history, ~%d psychology prompts...",
            coding_target,
            general_target,
            psych_target,
        )

        while len([p for p in prompt_pool if p[1] == "coding"]) < coding_target:
            topic = random.choice(CODING_TOPICS)
            batch = await brainstorm_prompts(rev, topic, "coding", batch_size=batch_size)
            for p, cat in batch:
                if p not in seen_prompts:
                    seen_prompts.add(p)
                    prompt_pool.append((p, cat))
            await rev.ensure_healthy_chambers()

        while len([p for p in prompt_pool if p[1] == "general"]) < general_target:
            topic = random.choice(GENERAL_TOPICS)
            batch = await brainstorm_prompts(rev, topic, "general", batch_size=batch_size)
            for p, cat in batch:
                if p not in seen_prompts:
                    seen_prompts.add(p)
                    prompt_pool.append((p, cat))
            await rev.ensure_healthy_chambers()

        while len([p for p in prompt_pool if p[1] == "psychology"]) < psych_target:
            topic = random.choice(EMOTION_PSYCHOLOGY_TOPICS)
            batch = await brainstorm_prompts(rev, topic, "psychology", batch_size=batch_size)
            for p, cat in batch:
                if p not in seen_prompts:
                    seen_prompts.add(p)
                    prompt_pool.append((p, cat))
            await rev.ensure_healthy_chambers()

        random.shuffle(prompt_pool)
        prompt_pool = prompt_pool[:target_total]
        log.info("Collected %d unique prompts. Generating answers...", len(prompt_pool))

        # Step 2: Generate answers concurrently in chunks so we can monitor chamber health
        sem = asyncio.Semaphore(args.concurrency)
        saved_count = 0
        chunk_size = max(args.concurrency * 2, 10)

        for i in range(0, len(prompt_pool), chunk_size):
            chunk = prompt_pool[i : i + chunk_size]
            tasks = [
                generate_answer(rev, sem, prompt, cat)
                for prompt, cat in chunk
            ]
            results = await asyncio.gather(*tasks)
            for item in results:
                if item is not None:
                    prompt, answer, cat = item
                    append_sample(TRAIN_DATASET_PATH, prompt, answer, cat)
                    saved_count += 1

            await rev.ensure_healthy_chambers()
            metrics = rev.get_metrics()
            log.info(
                "Progress: %d/%d saved | Hedge efficiency: %s%%",
                saved_count,
                len(prompt_pool),
                metrics.get("hedge_efficiency_pct", 0),
            )

        log.info("Done! Saved %d new samples to %s", saved_count, TRAIN_DATASET_PATH)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic dataset using Custom Revolver")
    parser.add_argument("--count", type=int, default=100, help="Number of new samples to generate")
    parser.add_argument("--coding-ratio", type=float, default=0.60, help="Fraction of coding samples (0.0-1.0)")
    parser.add_argument("--psychology-ratio", type=float, default=0.20, help="Fraction of emotion/psychology samples")
    parser.add_argument("--psychology-only", action="store_true", help="Generate only emotion & human psychology samples")
    parser.add_argument("--concurrency", type=int, default=4, help="Max concurrent requests")
    parser.add_argument("--test-chambers", action="store_true", help="Test API keys & chambers and exit")
    args = parser.parse_args()
    asyncio.run(run_pipeline(args))


if __name__ == "__main__":
    main()
