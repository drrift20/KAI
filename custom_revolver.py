"""
Customized Revolver Engine for Synthetic Dataset Generation & AI Training.

Customizations over stock revolver_engine:
1. Dataset-Quality Judge: Repairs lazy code placeholders, unclosed markdown code
   fences, AI refusals, and truncated responses — while allowing normal code syntax
   like pipes (`|`) that the stock chat judge forbids.
2. Auto-Discovery Fallback ("khujar option"): Registers curated coding & general
   models first; if any provider's curated models fail or drop in health, it
   automatically queries the provider's /models endpoint, filters for strong chat/code
   models, and swaps in working chambers on the fly.
"""

from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional, Tuple

from config import AI_PERSONALITY_PROMPT, CURATED_PROVIDER_MODELS
from revolver_engine import AsyncRevolver

log = logging.getLogger("custom_revolver")

# Markers that indicate a low-quality or broken training sample
DATASET_CORRUPTION_MARKERS: Tuple[str, ...] = (
    "all ai chambers are currently busy",
    "as an ai language model",
    "i'm sorry, but i cannot",
    "i cannot fulfill",
    "system prompt",
    "[truncated]",
    "response truncated",
    "# todo: implement",
    "// todo: implement",
    "# your code here",
    "// your code here",
    "... rest of the code",
    "... existing code ...",
)

# Custom Judge instruction tailored for high-quality coding & general knowledge datasets
DATASET_JUDGE_INSTRUCTION = (
    "A training-dataset draft failed a quality check ({reason}). "
    "Rewrite it into a complete, accurate, high-quality assistant response. "
    "If the response includes code, ensure every code block is properly closed with ``` "
    "and contains full, runnable logic with NO lazy placeholders like TODO or '...'. "
    "Keep the tone friendly, clear, and helpful. "
    "Output ONLY the corrected response, with no meta-commentary."
)

# Substrings for non-chat models to skip during auto-discovery
_NON_CHAT_MODEL_KEYWORDS = (
    "whisper",
    "tts",
    "orpheus",
    "embed",
    "embedding",
    "moderation",
    "dall-e",
    "imagen",
    "guard",
    "audio",
    "realtime",
    "transcribe",
)

# Preferred keywords when ranking auto-discovered fallback models
_PREFERRED_MODEL_KEYWORDS = (
    "gpt-oss-120b",
    "coder",
    "deepseek",
    "qwen",
    "llama-3.3",
    "llama-3.1",
    "llama3",
    "gemini-2.5",
    "gemini-2.0",
    "gpt-4o",
    "mistral",
    "70b",
    "32b",
    "72b",
    "instruct",
)


def _is_usable_chat_model(model_id: str) -> bool:
    lower = model_id.lower()
    return not any(bad in lower for bad in _NON_CHAT_MODEL_KEYWORDS)


def _rank_discovered_models(
    models: List[str], limit: int = 4, provider: str = ""
) -> List[str]:
    """Filter out non-chat models and prioritize strong coding/instruct models."""
    usable = [m for m in models if _is_usable_chat_model(m)]
    if provider == "openrouter":
        free_only = [m for m in usable if ":free" in m.lower()]
        if free_only:
            usable = free_only

    def score(model_id: str) -> int:
        lower = model_id.lower()
        return sum(1 for kw in _PREFERRED_MODEL_KEYWORDS if kw in lower)

    usable.sort(key=score, reverse=True)
    return usable[:limit]


class SmartDatasetRevolver(AsyncRevolver):
    """
    Customized AsyncRevolver with:
    - Code-aware corruption detection (unclosed code fences, lazy placeholders)
    - Provider API key tracking & automatic live model discovery fallback
    """

    def __init__(
        self,
        system_prompt: str = AI_PERSONALITY_PROMPT,
        timeout: float = 30.0,
        race_mode: str = "hedged",
        judge_max_attempts: int = 2,
    ):
        super().__init__(
            system_prompt=system_prompt,
            timeout=timeout,
            judge_max_attempts=judge_max_attempts,
            judge_instruction=DATASET_JUDGE_INSTRUCTION,
            corruption_markers=DATASET_CORRUPTION_MARKERS,
            race_mode=race_mode,
            persist_state=False,
        )
        self._provider_keys: Dict[str, str] = {}
        self._discovered_providers: set[str] = set()

    @staticmethod
    def _has_unclosed_code_fence(text: str) -> bool:
        return text.count("```") % 2 != 0

    def _is_draft_corrupted(self, text: str) -> Optional[str]:
        """Check for dataset corruption markers or unclosed markdown code blocks."""
        if not text or len(text.strip()) < 25:
            return "response too short or empty"
        lower = text.lower()
        for marker in self.corruption_markers:
            if marker in lower:
                return f"matched marker '{marker}'"
        if self._has_unclosed_code_fence(text):
            return "unclosed markdown code block (odd number of ```)"
        return None

    async def setup_providers(self, api_keys: Dict[str, str]) -> Dict[str, List[str]]:
        """
        Register curated models for every supplied provider API key.
        If a provider has no curated list, auto-discovers models immediately.
        """
        registered: Dict[str, List[str]] = {}
        for provider, key in api_keys.items():
            clean_key = (key or "").strip()
            if not clean_key:
                continue
            self._provider_keys[provider] = clean_key
            curated = CURATED_PROVIDER_MODELS.get(provider)
            if curated:
                names = self.add_provider(provider, api_key=clean_key, models=curated)
                registered[provider] = names
            else:
                names = await self.aadd_provider(
                    provider, api_key=clean_key, discover_models=True, max_chambers=4
                )
                self._discovered_providers.add(provider)
                registered[provider] = names
        return registered

    async def fallback_discover_provider(self, provider: str) -> List[str]:
        """
        Live-search /models for a provider when its curated models are failing
        and register fresh working chambers.
        """
        api_key = self._provider_keys.get(provider)
        if not api_key:
            return []

        _, _, m_url, _, _ = self._resolve_provider_config(provider, None, None, None)
        if not m_url:
            return []

        log.warning("Curated models struggling for '%s' — searching live /models...", provider)
        discovered = await self.adiscover_models(m_url, api_key)
        ranked = _rank_discovered_models(discovered, limit=4, provider=provider)
        if not ranked:
            log.warning("No usable fallback models discovered for '%s'.", provider)
            return []

        existing_models = {
            c.get("model") for c in self._chambers if c.get("provider") == provider
        }
        new_models = [m for m in ranked if m not in existing_models]
        if not new_models:
            return []

        added = self.add_provider(provider, api_key=api_key, models=new_models)
        self._discovered_providers.add(provider)
        log.info("Auto-discovered & added fallback models for %s: %s", provider, new_models)
        return added

    async def ensure_healthy_chambers(self, min_health: int = 40) -> None:
        """
        Inspect all registered providers; if every chamber for a provider has
        dropped below `min_health` or is cooling/pruned, trigger auto-discovery.
        """
        statuses = self.get_status()
        for provider in list(self._provider_keys.keys()):
            if provider in self._discovered_providers:
                continue
            provider_chambers = [
                c for c in statuses if c.get("provider") == provider
            ]
            if not provider_chambers or all(
                c.get("health", 100) < min_health or c.get("status") != "healthy"
                for c in provider_chambers
            ):
                await self.fallback_discover_provider(provider)


def collect_env_api_keys() -> Dict[str, str]:
    """Read supported provider API keys from environment variables."""
    mapping = {
        "groq": "GROQ_API_KEY",
        "gemini": "GEMINI_API_KEY",
        "openrouter": "OPENROUTER_API_KEY",
        "cerebras": "CEREBRAS_API_KEY",
        "deepseek": "DEEPSEEK_API_KEY",
        "mistral": "MISTRAL_API_KEY",
    }
    keys: Dict[str, str] = {}
    for provider, env_var in mapping.items():
        val = os.getenv(env_var, "").strip()
        if val:
            keys[provider] = val
    return keys
