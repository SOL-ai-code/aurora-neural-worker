"""Experiment 031: SERVER-SIDE physical Aurora eye capture.

A sensor process belonging to the SAME original Aurora, not an AI clone.
Uses the deployed original Three.js 3D bedroom and original recorded body
motor pose. No user browser or viewer controls, and never changes any
motor/brain/physics records.

All image data is provisional sensory evidence, not validated object
recognition and not a claimed subjective experience.
"""
from __future__ import annotations

import base64
import hashlib
import io
import math
import urllib.request
import json
import os
import threading
import time
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException
from PIL import Image, ImageOps
from playwright.sync_api import sync_playwright

RUN = "bd873088-c812-4392-9098-ba608f3a338a"
VIEWER = "https://aurora-neural-worker-production.up.railway.app/world3d?visual_lab=030"
BODY = "https://ouoqxwbuitqonshvryfp.supabase.co/functions/v1/aurora-body-sense-v1"
LIMIT_BYTES = 240_000
CAPTURE_INTERVAL_SEC = 100
app = FastAPI(title="Aurora 031 Original Eye Sensor", docs_url=None,
              openapi_url=None, redoc_url=None)
lock = threading.Lock()
cached = None
cached_mono = 0.0
failures = 0


def _capture(target_id: str | None = None, expected_pose: dict | None = None) -> dict:
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True,
            args=["--no-sandbox", "--disable-gpu-sandbox", "--enable-webgl",
                  "--use-gl=angle", "--use-angle=swiftshader",
                  "--disable-web-security"])
        try:
            page = browser.new_page(viewport={"width": 1080, "height": 850},
                                    device_scale_factor=1)
            errors = []
            page.on("pageerror", lambda err: errors.append(str(err)))
            page.goto(VIEWER, wait_until="domcontentloaded", timeout=60000)
            page.wait_for_function(
                """() => {
                   const lab=window.__aurora_visual_lab_030;
                   const body=document.getElementById('autonomyStatus');
                   const objects=document.getElementById('count');
                   return lab && lab.runId==='bd873088-c812-4392-9098-ba608f3a338a'
                     && lab.source==='original_aurora_v2_world'
                     && lab.list().length>=18
                     && body?.textContent?.startsWith('Original Aurora')
                     && objects?.textContent?.includes('saved objects represented in 3D');
                }""", timeout=60000)
            page.wait_for_function(
                "() => document.getElementById('modelStatus')?.textContent?.includes('skinned GLB body active')",
                timeout=60000)
            frame = page.evaluate(
                "() => window.__aurora_visual_lab_030.captureEye()")
            if target_id is not None:
                if expected_pose is None:
                    raise RuntimeError("Motor-linked view missing original pose")
                # Wait for the original spectator's mesh interpolation to
                # physically reach the authority's x/y and yaw values.
                ex=float(expected_pose["x"])*.25
                ez=float(expected_pose["y"])*.25
                direction=-math.pi/2-math.radians(float(expected_pose["yaw"]))
                direction=math.atan2(math.sin(direction),math.cos(direction))
                for _ in range(30):
                    pose=frame.get("pose") or {}
                    diff=math.hypot(float(pose.get("x",-100))-ex,
                                    float(pose.get("z",-100))-ez)
                    angle=abs(math.atan2(
                        math.sin(float(pose.get("yaw",-100))-direction),
                        math.cos(float(pose.get("yaw",-100))-direction)))
                    if diff<.10 and angle<.20:
                        break
                    time.sleep(.3)
                    frame=page.evaluate(
                        "() => window.__aurora_visual_lab_030.captureEye()")
                else:
                    raise RuntimeError("Rendered body did not reach original motor pose")
                probe=page.evaluate(
                    "(id) => window.__aurora_visual_lab_030.inspectEyeTarget(id)",
                    target_id)
                if probe.get("source")!="same_original_aurora_head_eye_camera" or (
                   probe.get("viewer_or_body_motor_commands")!=0):
                    raise RuntimeError("Eye probe has incorrect original-motor provenance")
            else:
                probe=None
            scene = page.evaluate("""() => ({
                source:window.__aurora_visual_lab_030.source,
                run_id:window.__aurora_visual_lab_030.runId,
                blocks:window.__aurora_visual_lab_030.list()
                .map(({id,position})=>({id,position})).sort((a,b)=>a.id.localeCompare(b.id)),
                model_status:document.getElementById('modelStatus')?.textContent,
                autonomy_status:document.getElementById('autonomyStatus')?.textContent
            })""")
            if errors:
                raise RuntimeError("Original 3D scene raised browser errors: " + str(errors[:2]))
            if not frame or not isinstance(frame.get("image"), str):
                raise RuntimeError("Original Aurora eye returned no image")
            image_data = frame["image"]
            header = "data:image/jpeg;base64,"
            if not image_data.startswith(header):
                raise RuntimeError("Eye camera did not render JPEG pixels")
            raw = base64.b64decode(image_data[len(header):], validate=True)
            if not (1000 < len(raw) < LIMIT_BYTES):
                raise RuntimeError("Invalid eye image size")
            with Image.open(io.BytesIO(raw)) as im:
                if im.format != "JPEG" or im.size != (320,240):
                    raise RuntimeError("Original Three.js eye image dimensions mismatch")
                rgb = ImageOps.exif_transpose(im).convert("RGB")
                # Tiny nonsemantic trainable-memory input. No labels/masks,
                # never substitutes for the full-resolution original frame.
                thumb = rgb.resize((48,48), Image.Resampling.LANCZOS)
                preview = io.BytesIO()
                thumb.save(preview, format="PNG", optimize=True)
                small = preview.getvalue()
                # Spatial sensory grid; not a learned network or a claim
                # of visual understanding. Exact sampled RGB only.
                reduced = thumb.resize((4,4),Image.Resampling.BOX)
                patch_rgb = [round(v / 255.0,6)
                             for pixel in reduced.getdata()
                             for v in pixel]
                if len(patch_rgb)!=48:
                    raise RuntimeError("Incorrect compact eye RGB dimensions")
                gray = thumb.convert("L")
                pixels = list(gray.getdata())
                tiny = gray.resize((8,8),Image.Resampling.BILINEAR)
                levels=list(tiny.getdata())
                avg=sum(levels)/len(levels)
                signature=sum((1 << (63-i)) for i,value in enumerate(levels) if value >= avg)
                perceptual_hash=f"{signature:016x}"
                if max(pixels)-min(pixels) < 10:
                    raise RuntimeError("Original eye image lacked meaningful contrast")
            if not scene or scene.get("run_id") != RUN or scene.get("source") != "original_aurora_v2_world":
                raise RuntimeError("Cannot confirm one original Aurora")
            if not "skinned GLB body active" in (scene.get("model_status") or ""):
                raise RuntimeError("Original body was not loaded for the eye capture")
            pose=frame.get("pose")
            if not isinstance(pose,dict) or not all(isinstance(pose.get(k),(int,float))
                                                    for k in ("x","z","yaw")):
                raise RuntimeError("Original recorded pose unavailable")
            scene_digest = hashlib.sha256(json.dumps(scene["blocks"], sort_keys=True,
                                                  separators=(",",":")).encode()).hexdigest()
            return {
                "run_id":RUN,
                "source":"actual_original_threejs_head_eye_camera",
                "visual_basis":"aurora-031-original-rgb-eye-provisional-v1",
                "viewpoint":"original_saved_3d_body_pose",
                "captured_at":frame["createdAt"],
                "eye_pose":pose,
                "scene_state_digest":scene_digest,
                "block_count":len(scene["blocks"]),
                "frame_width":320,"frame_height":240,
                "rgb_jpeg_b64":base64.b64encode(raw).decode("ascii"),
                "rgb_jpeg_sha256":hashlib.sha256(raw).hexdigest(),
                "rgb_perceptual_hash_64":perceptual_hash,
                "rgb48_png_b64":base64.b64encode(small).decode("ascii"),
                "rgb48_patch_rgb":patch_rgb,
                "rgb48_patch_basis":"rgb48_patches_4x4_untrained_v1",
                "neural_model_trained_on_this_frame":False,
                "autobiographical_memory_promoted":False,
                "body_actions_requested":0,
                "room_or_motor_state_modified":False,
                "original_neural_motor_target_probe":probe,
            }
        finally:
            browser.close()


@app.get("/health")
def health():
    return {"status":"running","identity":"one-original-Aurora-sensor",
            "run_id":RUN,"can_act":False,"writes_original_brain":False,
            "renders_browser_independent":True,
            "has_captured_frame":cached is not None}


@app.get("/api/visual031/capture")
def capture():
    global cached, cached_mono, failures
    with lock:
        if cached is not None and time.monotonic()-cached_mono < CAPTURE_INTERVAL_SEC:
            return {**cached,"cached":True}
        try:
            result=_capture()
            cached=result
            cached_mono=time.monotonic()
            return {**result,"cached":False}
        except Exception as exc:
            failures+=1
            # No synthetic images or motor activity on failure.
            raise HTTPException(503,
                detail="Original Aurora 3D eye capture unavailable: "+str(exc)[:170]) from exc


def _read_original_body() -> dict:
    with urllib.request.urlopen(urllib.request.Request(
            BODY,headers={"User-Agent":"Aurora-original-neural-gaze-034/1"},
            method="GET"),timeout=18) as response:
        data=json.load(response)
    if (data.get("run_id")!=RUN or data.get("identity")!="one-original-Aurora"
        or data.get("avatar_motion_authority")!="original_supabase_motor_records_only"
        or data.get("read_only") is not True):
        raise RuntimeError("Original neural body authority mismatch")
    return data

def _eligible_action(state:dict) -> dict | None:
    actions=state.get("latest_motor_actions") or []
    a=actions[0] if actions else None
    if not isinstance(a,dict):
        return None
    if not (a.get("kind")=="orient_to" and
        a.get("neural_origin_verified") is True and
        a.get("controller_version")=="neural_body_gate_v2" and
        a.get("executed") in (True,"true") and
        isinstance(a.get("object_id"),str) and
        a.get("original_motor_goal_id") is not None and
        a.get("original_neural_frame_id") is not None and
        str(a.get("neural_channels"))=="128"):
        return None
    try:
        age=(datetime.now(timezone.utc)-
             datetime.fromisoformat(str(a["created_at"]).replace("Z","+00:00"))).total_seconds()
    except Exception:
        return None
    if not (0<=age<=900):
        return None
    return a

@app.get("/api/visual034/capture")
def capture_original_neural_gaze():
    # No visitor-supplied object, motor goal, body pose or image.
    with lock:
        try:
            before=_read_original_body()
            action=_eligible_action(before)
            if action is None:
                return {"status":"no_fresh_verified_original_neural_turn",
                        "captured":False,"no_motor_action_issued":True}
            pose=before["run"]
            pos=pose.get("avatar_position") or {}
            rot=pose.get("avatar_orientation") or {}
            if not all(isinstance(pos.get(k),(int,float)) for k in ("x","y")):
                raise RuntimeError("No original motor position")
            if not isinstance(rot.get("yaw"),(int,float)):
                raise RuntimeError("No original body bearing")
            frame=_capture(target_id=action["object_id"],
                           expected_pose={**pos,"yaw":rot["yaw"]})
            after=_read_original_body()
            latest=_eligible_action(after)
            if latest is None or latest.get("id")!=action.get("id"):
                raise RuntimeError("Original neural motor action changed during capture")
            pp=after["run"].get("avatar_position") or {}
            rr=after["run"].get("avatar_orientation") or {}
            if math.hypot(float(pp.get("x",-100))-float(pos["x"]),
                          float(pp.get("y",-100))-float(pos["y"]))>.05:
                raise RuntimeError("Original body moved during eye observation")
            if abs(float(rr.get("yaw",-999))-float(rot["yaw"]))>.2:
                raise RuntimeError("Original bearing changed during eye observation")
            return {**frame,
                "status":"verified_original_neural_turn_eye_observed",
                "motor_action_id":int(action["id"]),
                "original_motor_goal_id":int(action["original_motor_goal_id"]),
                "original_neural_frame_id":int(action["original_neural_frame_id"]),
                "original_neural_cycle_id":int(action["neural_cycle_id"]),
                "eval_only_motor_target_id":action["object_id"],
                "original_motor_action_created_at":action["created_at"],
                "neural_provenance_verified":True,
                "actual_object_recognition_demonstrated":False,
                "same_original_motor_action_before_after":True,
                "capture_intervened_on_motor":False}
        except Exception as exc:
            raise HTTPException(503,
                detail="Original motor-coupled visual capture rejected: "+
                    str(exc)[:180]) from exc
