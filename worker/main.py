"""Aurora visual-memory compute-only worker, with Experiment 020 neural language.

No inter-service authentication or database access. The public Supabase Edge
Function owns storage and sends an already-selected compact visual memory for
inference. The Railway worker cannot read, write, or delete the database.
"""
import random
import threading
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .aurora_engine import AuroraEngine

app = FastAPI(title="Aurora Visual Memory Research Worker", docs_url=None,
              redoc_url=None, openapi_url=None)
app.state.engine = None
app.state.lock = threading.Lock()


def engine():
    if app.state.engine is None:
        with app.state.lock:
            if app.state.engine is None:
                app.state.engine = AuroraEngine()
    return app.state.engine


class MemoryCode(BaseModel):
    latent_b64: str = Field(min_length=4096, max_length=4096)
    shape: list[int] = Field(min_length=2, max_length=2)
    codec: Literal["float16"]


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    memory: MemoryCode


class ChatTurn(BaseModel):
    role: Literal["user", "aurora"]
    body: str = Field(min_length=0, max_length=500)


class DialogueQuestion(Question):
    context: list[ChatTurn] = Field(default_factory=list, max_length=8)


@app.get("/api/health")
def health():
    e = engine()
    e.refresh_dialogue_if_available()
    return {"status": "running", "model": e.language.model_id if e.language else "experiment-017",
            "model_loaded": bool(e.sha256), "sha256": e.sha256,
            "mode": "synthetic visual-memory research", "general_chat": False,
            "database_access": False, "shared_token_required": False,
            "language_checkpoint_loaded": e.language is not None,
            "language_checkpoint_sha256": e.language.checkpoint_sha256 if e.language else None,
            "language_load_error": e.language_error,
            "dialogue_model_loaded": e.dialogue is not None,
            "dialogue_model": "experiment-022" if e.dialogue else None,
            "dialogue_checkpoint_sha256": e.dialogue.checkpoint_sha256 if e.dialogue else None}


@app.get("/api/status")
def status():
    e = engine()
    e.refresh_dialogue_if_available()
    return {"model": e.version, "sha256": e.sha256, "language_checkpoint_loaded": bool(e.language),
            "dialogue_checkpoint_loaded":bool(e.dialogue),
            "supported_questions": e.questions(),
            "memory_mode": "Supabase Edge Function owns persistent visual memories",
            "limits": "Restricted synthetic environment; no open-ended chat"}


@app.post("/api/experience")
def experience():
    e = engine()
    seed = random.SystemRandom().randrange(1000000, 2000000000)
    with app.state.lock:
        visual_code, _, summaries = e.new_episode(seed)
    return {"seed": seed, "sha256": e.sha256,
            "encoded": e.encode_memory(visual_code), "summaries": summaries,
            "steps": len(summaries), "memory_bytes": int(visual_code.nbytes),
            "message": "Synthetic visual experience generated for Supabase storage."}


def _respond(request: Question):
    e = engine()
    memory = request.memory
    if memory.shape != [16, 96]:
        raise HTTPException(422, "Only 16 x 96 Experiment 017 memories are accepted")
    try:
        code = e.decode_memory(memory.model_dump())
    except (ValueError, KeyError, TypeError) as exc:
        raise HTTPException(422, "Invalid visual memory payload") from exc
    with app.state.lock:
        result = e.answer(code, request.question)
    return {"model": "experiment020" if e.language else "experiment017", **result}


@app.post("/api/ask")
def ask(request: Question):
    return _respond(request)


@app.post("/api/chat")
def chat(request: DialogueQuestion):
    e=engine()
    code=e.decode_memory(request.memory.model_dump())
    with app.state.lock:
        return e.chat_answer(code,request.question,[t.model_dump() for t in request.context])


@app.post("/api/frame")
def frame(request: dict):
    return {"analyzed": False,
            "answer": "I received a shared frame, but my current visual model was trained on synthetic panels and cannot understand ordinary webcam frames reliably."}
