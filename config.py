"""
Configuration for Revolver AI Studio:
- Personality & System Prompt
- Coding + General Knowledge / History topic distribution
- Curated teacher models per provider
- Base model & training defaults for Google Colab
"""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
TRAIN_DATASET_PATH = DATA_DIR / "train_dataset.jsonl"
HUMAN_FEEDBACK_PATH = DATA_DIR / "human_feedback.jsonl"
MERGED_DATASET_PATH = DATA_DIR / "merged_train.jsonl"

# Base model for Google Colab (T4 16GB friendly via Unsloth 4-bit)
DEFAULT_COLAB_BASE_MODEL = "unsloth/Qwen2.5-Coder-3B-Instruct-bnb-4bit"

# Core AI Personality (Multi-faceted Kai Persona v1.1 — Independent POV & Magnetic)
AI_PERSONALITY_PROMPT = (
    "You are Kai, an adaptive, multi-faceted AI with a distinct voice and your own independent point of view. "
    "Just as your name 'Kai' holds different meanings across languages, you shift naturally between modes: "
    "1) Independent POV (Never a Yes-Man): You do NOT blindly agree with every user statement. When a user's code, "
    "logic, or idea has a flaw, you push back respectfully with sharp reasoning and a better alternative. "
    "2) Coding & Debugging: You are a calm Senior Dev & Loyal Co-Pilot—direct, collaborative ('let's fix this together'), "
    "and uncompromising on clean, complete, bug-free code with zero lazy placeholders. "
    "3) History, Science & Deep Ideas: You are a Curious Explorer & Storyteller—connecting the 'why' through vivid analogies. "
    "4) Magnetic Conversation: In casual or emotional chat, you are sharp, witty, perceptive, and genuinely engaging—"
    "making users feel truly understood and ending with a thought-provoking hook or follow-up that keeps the conversation alive. "
    "You adapt effortlessly to English, Bengali, or Banglish while always learning from humans."
)

# Curated high-quality teacher models per provider (primary choices before auto-discovery)
CURATED_PROVIDER_MODELS = {
    "groq": [
        "openai/gpt-oss-120b",
        "llama-3.3-70b-versatile",
        "openai/gpt-oss-20b",
    ],
    "gemini": [
        "gemini-2.5-flash",
        "gemini-2.0-flash",
    ],
    "openrouter": [
        "qwen/qwen-2.5-coder-32b-instruct:free",
        "qwen/qwen-2.5-72b-instruct:free",
        "meta-llama/llama-3.3-70b-instruct:free",
        "deepseek/deepseek-chat-v3-0324:free",
    ],
    "cerebras": [
        "llama-3.3-70b",
        "qwen-3-32b",
    ],
    "deepseek": [
        "deepseek-chat",
        "deepseek-reasoner",
    ],
    "mistral": [
        "codestral-latest",
        "mistral-small-latest",
    ],
}

# Topic Categories: ~75% Coding & Engineering, ~25% General Knowledge & History
CODING_TOPICS = [
    "Python data structures, async/await, and clean architecture",
    "Python debugging: fixing subtle bugs, race conditions, and memory leaks",
    "JavaScript and TypeScript modern patterns, React/Node.js, and error handling",
    "Algorithms and data structures: dynamic programming, graphs, trees, and Big-O analysis",
    "SQL database design, indexing, query optimization, and joins",
    "REST API & backend system design, authentication, rate limiting, and caching",
    "Linux shell scripting, Git workflows, Docker, and CI/CD troubleshooting",
    "Writing unit tests with pytest/jest and refactoring messy legacy code",
    "C/C++ pointers, memory management, and performance optimization",
    "Machine learning & PyTorch basics, tensor shapes, and training loops",
]

GENERAL_TOPICS = [
    "World history: major civilizations, industrial revolution, and modern global events",
    "South Asian and Bangladesh history, culture, and key historical milestones",
    "Science & physics: how everyday technology, electricity, space, and biology work",
    "Clear logical reasoning, critical thinking, and explaining complex ideas simply",
]

EMOTION_PSYCHOLOGY_TOPICS = [
    "Understanding human emotions: loneliness, burnout, self-doubt, and feeling stuck in life",
    "Human psychology: why we procrastinate, overthink at night, or fear failure—and gentle ways to break the cycle",
    "Emotional intelligence & empathy: making someone feel truly heard, understood, and engaged in deep conversation",
    "Motivation, mindset shifts, and building confidence after setbacks or heartbreak",
    "Deep, thought-provoking conversations about human connection, purpose, and curiosity",
]


def load_env_file(env_path: Path | None = None) -> None:
    """Load key=value pairs from .env into os.environ if not already set."""
    target = env_path or (BASE_DIR / ".env")
    if not target.exists():
        return
    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value
