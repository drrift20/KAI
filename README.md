# Revolver AI Studio

Custom AI training pipeline powered by a customized **Revolver Engine** (`revolver_engine` + `custom_revolver.py`) and **Google Colab (Unsloth QLoRA)**.

## Features
- **Customized Judge (`DATASET_JUDGE_INSTRUCTION`):** Checks for incomplete code, lazy placeholders (`TODO`, `...`), unclosed markdown code blocks, and AI refusals, and automatically repairs them.
- **Auto-Discovery Fallback ("Khujar Option"):** Uses curated strong models first; if any provider's curated models fail or degrade, `SmartDatasetRevolver` automatically queries the provider's `/models` endpoint, ranks usable coding/instruct models, and swaps them in.
- **Balanced Dataset (75% Coding / 25% General & History):** Generates high-quality ShareGPT JSONL data in `data/train_dataset.jsonl`.
- **Human-in-the-Loop Learning (`human_feedback.py`):** Record human corrections and personality examples into `data/human_feedback.jsonl` and merge them with higher weight (`--human-weight 3`).
- **Google Colab Ready (`colab_train.ipynb`):** Clone from GitHub and fine-tune `Qwen2.5-Coder-3B-Instruct` on a free T4 GPU.

## Quick Start

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Add API keys:**
   ```bash
   cp .env.example .env
   # Edit .env and paste your API keys (GROQ_API_KEY, GEMINI_API_KEY, etc.)
   ```

3. **Test your API keys & Revolver chambers:**
   ```bash
   python generate_dataset.py --test-chambers
   ```

4. **Generate training dataset:**
   ```bash
   python generate_dataset.py --count 200 --concurrency 4
   ```

5. **Add human feedback / personality examples (optional):**
   ```bash
   python human_feedback.py
   python human_feedback.py --merge
   ```

6. **Push to GitHub & Run `colab_train.ipynb` in Google Colab.**
