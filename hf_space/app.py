"""
24/7 FastAPI Inference Server for Kai (GGUF Q4_K_M on Hugging Face Spaces).
Automatically downloads `drift200/kai-3b-gguf` from Hugging Face Hub and
supports hot-reloading via POST /reload when v2/v3 is uploaded.
"""

from __future__ import annotations

import os
import threading
from typing import List, Literal

from fastapi import FastAPI, HTTPException
from huggingface_hub import hf_hub_download
from llama_cpp import Llama
from pydantic import BaseModel, Field

HF_REPO_ID = os.getenv("HF_REPO_ID", "drift200/kai-3b-gguf")
HF_FILENAME = os.getenv("HF_FILENAME", "Qwen2.5-Coder-3B-Instruct.Q4_K_M.gguf")
N_CTX = int(os.getenv("N_CTX", "2048"))
N_THREADS = int(os.getenv("N_THREADS", "2"))

KAI_SYSTEM_PROMPT = (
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

app = FastAPI(title="Kai Inference API", version="1.1.0")
_model_lock = threading.Lock()
_llm: Llama | None = None


def load_kai_model(force_download: bool = False) -> Llama:
    global _llm
    model_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=HF_FILENAME,
        force_download=force_download,
    )
    _llm = Llama(
        model_path=model_path,
        n_ctx=N_CTX,
        n_threads=N_THREADS,
        chat_format="chatml",
        verbose=False,
    )
    return _llm


@app.on_event("startup")
def startup_event() -> None:
    load_kai_model(force_download=False)


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=8000)
    history: List[HistoryMessage] = Field(default_factory=list)
    max_tokens: int = Field(default=512, ge=32, le=1536)
    temperature: float = Field(default=0.7, ge=0.0, le=1.5)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok" if _llm is not None else "loading",
        "repo": HF_REPO_ID,
        "file": HF_FILENAME,
    }


@app.post("/chat")
def chat(req: ChatRequest) -> dict:
    if _llm is None:
        raise HTTPException(status_code=503, detail="Kai model is still loading")

    messages = [{"role": "system", "content": KAI_SYSTEM_PROMPT}]
    for item in req.history[-12:]:
        messages.append({"role": item.role, "content": item.content})
    messages.append({"role": "user", "content": req.message})

    with _model_lock:
        result = _llm.create_chat_completion(
            messages=messages,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
        )

    reply = result["choices"][0]["message"]["content"].strip()
    return {"reply": reply}


@app.post("/reload")
def reload_model() -> dict:
    """Re-download the latest GGUF from Hugging Face Hub and hot-reload in memory."""
    with _model_lock:
        load_kai_model(force_download=True)
    return {"status": "reloaded", "repo": HF_REPO_ID, "file": HF_FILENAME}
