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
LIMIT_BYTES = 240_000
CAPTURE_INTERVAL_SEC = 100
app = FastAPI(title="Aurora 031 Original Eye Sensor", docs_url=None,
              openapi_url=None, redoc_url=None)
lock = threading.Lock()
cached = None
cached_mono = 0.0
failures = 0


def _capture() -> dict:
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
