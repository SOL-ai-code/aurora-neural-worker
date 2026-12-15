"""Aurora visual-memory compute-only worker, with Experiment 020 neural language.

No inter-service authentication or database access. The public Supabase Edge
Function owns storage and sends an already-selected compact visual memory for
inference. The Railway worker cannot read, write, or delete the database.
"""
import random
import threading
from typing import Literal

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import HTMLResponse
from pathlib import Path
from pydantic import BaseModel, Field

from .aurora_engine import AuroraEngine
from .world_observation import observe_original_object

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


class VisualCode025(BaseModel):
    latent_b64: str = Field(min_length=4096, max_length=4096)
    shape: list[int] = Field(min_length=2, max_length=2)
    codec: Literal["float16"]
    basis: Literal["aurora-025c-visual-lessons"]


class WorldObjectQuestion(BaseModel):
    object_id: str = Field(min_length=36, max_length=36)
    question: str = Field(min_length=1, max_length=350)


class ImageLessonQuestion(BaseModel):
    image_b64: str = Field(min_length=8, max_length=2_750_000)
    question: str = Field(min_length=1, max_length=350)


class ImageRecallQuestion(BaseModel):
    visual_memory: VisualCode025
    question: str = Field(min_length=1, max_length=350)


class DialogueQuestion(Question):
    context: list[ChatTurn] = Field(default_factory=list, max_length=8)
    visual_memory: VisualCode025 | None = None
    visual_focus: bool = False



@app.get("/world",response_class=HTMLResponse)
def original_aurora_world():
    """Read-only viewer for Aurora's original Supabase bedroom; no second agent."""
    doc=Path(__file__).resolve().parent/"static"/"aurora_room.html"
    return HTMLResponse(doc.read_text(encoding="utf-8"),
                        headers={"Cache-Control":"no-store","X-Content-Type-Options":"nosniff"})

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
            "dialogue_checkpoint_sha256": e.dialogue.checkpoint_sha256 if e.dialogue else None,
            "vision_025c_loaded": e.vision025 is not None,
            "vision_025c_sha256": e.vision025.checkpoint_sha256 if e.vision025 else None,
            "vision_025c_error": e.vision025_error,
            "visual_feature_bases": ["aurora-017-synthetic-events",
                                     "aurora-025c-visual-lessons"],
            "visual_memory_mixing_allowed": False}


@app.get("/api/status")
def status():
    e = engine()
    e.refresh_dialogue_if_available()
    return {"model": e.version, "sha256": e.sha256, "language_checkpoint_loaded": bool(e.language),
            "dialogue_checkpoint_loaded":bool(e.dialogue),
            "vision_025c_loaded": bool(e.vision025),
            "vision_025c_sha256": e.vision025.checkpoint_sha256 if e.vision025 else None,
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
        if request.visual_focus:
            if request.visual_memory is None:
                return {"model":"aurora-025c", "supported":False,
                        "answer":"I have not observed an image in this conversation yet."}
            try:
                return e.recall_visual(request.visual_memory.model_dump(),request.question)
            except ValueError as exc:
                raise HTTPException(422,str(exc)) from exc
        return e.chat_answer(code,request.question,[t.model_dump() for t in request.context])


@app.post("/api/world/observe")
def original_world_observe(request: WorldObjectQuestion):
    """Render a real saved original-room block into 025-C imagery, without DB writes."""
    e=engine()
    try:
        with app.state.lock:
            return observe_original_object(e,request.object_id,request.question)
    except ValueError as exc:
        raise HTTPException(422,str(exc)) from exc
    except Exception:
        raise HTTPException(503,"Original room is temporarily unavailable")


@app.post("/api/visual/observe")
def visual_observe(request: ImageLessonQuestion):
    e=engine()
    try:
        with app.state.lock:
            return e.observe_visual(request.image_b64,request.question)
    except ValueError as exc:
        raise HTTPException(422,str(exc)) from exc


@app.post("/api/visual/recall")
def visual_recall(request: ImageRecallQuestion):
    e=engine()
    try:
        with app.state.lock:
            return e.recall_visual(request.visual_memory.model_dump(),request.question)
    except ValueError as exc:
        raise HTTPException(422,str(exc)) from exc


@app.post("/api/frame")
def frame(request: dict):
    return {"analyzed": False,
            "answer": "I received a shared frame, but my current visual model was trained on synthetic panels and cannot understand ordinary webcam frames reliably."}


@app.get("/api/world/self-view")
def world_self_view():
    """Read-only provisional egocentric sensor, not learned recognition."""
    from .self_vision import capture_room_state, self_view
    try:
        return self_view(capture_room_state())
    except (ValueError, OSError, TimeoutError):
        raise HTTPException(503, "Original room self-view unavailable")

@app.get("/api/world/self-learning-experiment")
def self_learning_experiment():
    """Runs a repeatable laboratory episode; never changes original world."""
    from .self_model_026 import run_experiment
    try:
        return run_experiment()
    except (ValueError, OSError, TimeoutError):
        raise HTTPException(503, "Original body sensor unavailable")


@app.get("/world3d", response_class=HTMLResponse)
def aurora_three_dimensional_world():
    """Single-Aurora original-world 3D renderer; viewer actions remain local."""
    file = Path(__file__).resolve().parent / "static" / "world3d.html"
    return HTMLResponse(file.read_text(encoding="utf-8"),
                        headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})

@app.get("/world3d/app.js")
def aurora_three_dimensional_world_script():
    file = Path(__file__).resolve().parent / "static" / "world3d.js"
    return Response(file.read_text(encoding="utf-8"),
                    media_type="application/javascript",
                    headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})


@app.get("/world3d/avatar.js")
def aurora_three_dimensional_avatar_rig():
    """Serve Aurora's single neutral articulated 3D body/facial/finger rig."""
    file = Path(__file__).resolve().parent / "static" / "aurora_avatar_rig.js"
    return Response(file.read_text(encoding="utf-8"),
                    media_type="application/javascript",
                    headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})


@app.get("/world3d/fidelity.js")
def aurora_world_real_time_fidelity():
    """Physical THREE meshes and procedural PBR textures, not flat illustrations."""
    file = Path(__file__).resolve().parent / "static" / "world_fidelity_028.js"
    return Response(file.read_text(encoding="utf-8"),
                    media_type="application/javascript",
                    headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})


@app.get("/world3d/eyes.js")
def aurora_three_dimensional_eye_sensor():
    """Capture the actual rendered world as seen by Aurora's own 3D avatar."""
    file = Path(__file__).resolve().parent / "static" / "aurora_eye_sensor_028.js"
    return Response(file.read_text(encoding="utf-8"),
                    media_type="application/javascript",
                    headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})


@app.get("/world3d/aurora-v029.glb")
def aurora_true_skinned_character():
    """Actual binary glTF asset: smooth skinned meshes, bones and facial morphs.
    Pure deterministic character asset generation; no database mutations.
    """
    from .aurora_glb_029 import get_aurora_glb
    return Response(get_aurora_glb(), media_type="model/gltf-binary",
                    headers={"Cache-Control":"no-store",
                             "X-Content-Type-Options":"nosniff"})


@app.get("/world3d/avatar-info")
def aurora_gltf_build_diagnostics():
    """Build and inspect real GLB without exposing the original neural data."""
    import json
    import struct
    from .aurora_glb_029 import get_aurora_glb
    data=get_aurora_glb()
    magic, version, length=struct.unpack_from("<4sII",data)
    json_size=struct.unpack_from("<I",data,12)[0]
    gl=json.loads(data[20:20+json_size])
    return {"ready": magic==b"glTF" and version==2 and length==len(data),
            "bytes":len(data),"meshes":len(gl.get("meshes",[])),
            "bones":len(gl["skins"][0]["joints"]),
            "blendshape_names":gl["meshes"][0].get("extras",{}).get("targetNames",[]),
            "skins":len(gl.get("skins",[])),
            "materials":len(gl.get("materials",[])),
            "source":"Aurora original, skinned 3D body asset; no second AI"}


@app.get("/world3d/pose033.mjs")
def aurora_original_neural_body_pose_033():
    """Read-only mapping of original Aurora's motor bearings into the world."""
    path = Path(__file__).resolve().parent / "static" / "aurora_body_pose_033.mjs"
    return Response(path.read_text(encoding="utf-8"), media_type="application/javascript",
                    headers={"Cache-Control":"no-store", "X-Content-Type-Options":"nosniff"})


@app.get("/world3d/model.js")
def aurora_skinned_model_controller():
    """GLB loader for Aurora's original 3D bedroom."""
    file = Path(__file__).resolve().parent / "static" / "aurora_gltf_controller_029.js"
    return Response(file.read_text(encoding="utf-8"), media_type="application/javascript",
                    headers={"Cache-Control":"no-store", "X-Content-Type-Options":"nosniff"})


@app.get("/world3d/spectator.js")
def aurora_read_only_embodiment():
    """Read-only viewer connector; original Aurora's motor system owns movement."""
    file = Path(__file__).resolve().parent / "static" / "aurora_spectator_030.js"
    return Response(file.read_text(encoding="utf-8"),
                    media_type="application/javascript",
                    headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})
