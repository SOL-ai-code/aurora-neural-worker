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
import secrets
import hmac
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps
from playwright.sync_api import sync_playwright

RUN = "bd873088-c812-4392-9098-ba608f3a338a"
VIEWER = "https://aurora-neural-worker-production.up.railway.app/world3d?visual_lab=030"
BODY = "https://ouoqxwbuitqonshvryfp.supabase.co/functions/v1/aurora-body-sense-v1"
LIMIT_BYTES = 240_000
RETINA_INGEST_URL = "https://aurora-original-eye-sensor-031-production.up.railway.app/api/retina051/ingest"
# Per-boot, ephemeral capability installed only into the single original
# server-owned Playwright page; never written to source files or logs.
_RETINA_INGEST_TOKEN = secrets.token_urlsafe(36)
app = FastAPI(title="Aurora 031 Original Eye Sensor", docs_url=None,
              openapi_url=None, redoc_url=None)
app.add_middleware(CORSMiddleware,
    allow_origins=["https://aurora-neural-worker-production.up.railway.app"],
    allow_credentials=False,
    allow_methods=["POST"],
    allow_headers=["Content-Type","X-Aurora-Original-Retina"])
lock = threading.Lock()
cached = None
cached_mono = 0.0
failures = 0
# One browser in ONE rendering thread: retain original 3D room and avatar
# between event-triggered camera requests. No second Aurora or new brain.
eye_executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix="OriginalEyeCamera")
_page_pw=None
_page_browser=None
_page=None
_page_errors=[]
# True live sensory stream in Python process memory, separate from
# event-triggered JPEG storage. No second world, no background motor agent.
retina_lock=threading.Lock()
retina_frames=deque(maxlen=60)
retina_receive_count=0
retina_rejected_count=0

def _receive_retinal_frame(frame):
    global retina_receive_count,retina_rejected_count
    if (not isinstance(frame,dict)
        or frame.get("source")!="actual_original_avatar_eye_render"
        or frame.get("no_object_labels") is not True
        or frame.get("no_motor_commands") is not True
        or frame.get("retina_shape")!=[12,16,3]
        or not isinstance(frame.get("rgb"),list)
        or len(frame["rgb"])!=576
        or not isinstance(frame.get("seq"),int)
        or not all(type(v) is int and 0<=v<=255 for v in frame["rgb"])
        or not isinstance(frame.get("at"),str)
        or not isinstance(frame.get("pose"),dict)
        or not isinstance(frame["pose"].get("quaternion"),list)
        or len(frame["pose"]["quaternion"])!=4):
        with retina_lock: retina_rejected_count+=1
        return False
    try:
        exposure=datetime.fromisoformat(frame["at"].replace("Z","+00:00"))
        age=(datetime.now(timezone.utc)-exposure).total_seconds()
        if exposure.tzinfo is None or age>4.0 or age < -2.0:
            with retina_lock: retina_rejected_count+=1
            return False
    except (ValueError,TypeError):
        with retina_lock: retina_rejected_count+=1
        return False
    with retina_lock:
        if retina_frames and frame["at"]<=retina_frames[-1]["at"]:
            return False
        if retina_frames and frame["seq"]<retina_frames[-1]["seq"]:
            retina_frames.clear()  # original sensor page restarted
        retina_frames.append(frame)
        retina_receive_count+=1
    return True


def _close_visual_page():
    global _page_pw,_page_browser,_page
    try:
        if _page is not None: _page.close()
    except Exception: pass
    try:
        if _page_browser is not None: _page_browser.close()
    except Exception: pass
    try:
        if _page_pw is not None: _page_pw.stop()
    except Exception: pass
    _page_pw=None
    _page_browser=None
    _page=None

def _original_live_page():
    global _page_pw,_page_browser,_page
    if _page is not None:
        try:
            if _page.evaluate("() => window.__aurora_visual_lab_030?.runId")==RUN:
                return _page
        except Exception:
            _close_visual_page()
    _page_pw=sync_playwright().start()
    try:
        _page_browser=_page_pw.chromium.launch(
            headless=True,
            args=["--no-sandbox","--disable-gpu-sandbox","--enable-webgl",
                  "--use-gl=angle","--use-angle=swiftshader",
                  "--disable-web-security"])
        _page=_page_browser.new_page(viewport={"width":480,"height":360},
                                    device_scale_factor=1)
        _page.on("pageerror",lambda err:_page_errors.append(str(err)))
        # Only THIS server-owned original Aurora page receives the per-boot
        # in-process sensory ingest capability, never the public world viewer.
        # Browser fetch delivers pixels without relying on the Playwright
        # synchronous callback event loop used by JPEG captures.
        transport_json=json.dumps({
            "url": RETINA_INGEST_URL, "key": _RETINA_INGEST_TOKEN
        })
        _page.add_init_script(script=(
            "Object.defineProperty(window,'__aurora_retina_transport_052',"
            "{value:Object.freeze("+transport_json+"),"
            "writable:false,configurable:false});"
        ))
        print("ORIGINAL_EYE_049 viewer_navigation_start",flush=True)
        response=_page.goto(VIEWER,wait_until="domcontentloaded",timeout=18000)
        status=response.status if response is not None else None
        print("ORIGINAL_EYE_052 original_viewer_http",status,
              "page_url",_page.url,flush=True)
        if status!=200:
            raise RuntimeError("Original 3D world HTML unavailable HTTP "+str(status))
        print("ORIGINAL_EYE_049 viewer_navigation_complete",flush=True)
        _page.wait_for_function("""
          () => {
            const lab=window.__aurora_visual_lab_030;
            const body=document.getElementById('autonomyStatus');
            const objects=document.getElementById('count');
            return lab && lab.runId==='bd873088-c812-4392-9098-ba608f3a338a'
              && lab.source==='original_aurora_v2_world'
              && lab.list().length>=18
              && body?.textContent?.startsWith('Original Aurora')
              && objects?.textContent?.includes('saved objects represented in 3D');
          }""",timeout=60000)
        print("ORIGINAL_EYE_049 world_geometry_ready",flush=True)
        _page.wait_for_function(
          "() => document.getElementById('modelStatus')?.textContent?.includes('skinned GLB body active')",
          timeout=60000)
        print("ORIGINAL_EYE_049 original_skinned_avatar_ready",flush=True)
        return _page
    except Exception as e:
        try:
            if _page is not None:
                diagnostic=_page.evaluate("""() => ({
                  hasOriginalLab:!!window.__aurora_visual_lab_030,
                  blocks:window.__aurora_visual_lab_030?.list?.().length??null,
                  body:(document.getElementById('autonomyStatus')?.textContent||'').slice(0,190),
                  count:(document.getElementById('count')?.textContent||'').slice(0,190),
                  room:(document.getElementById('status')?.textContent||'').slice(0,190),
                  model:(document.getElementById('modelStatus')?.textContent||'').slice(0,190),
                  retina:window.__aurora_visual_lab_030?.retinalStatus?.()
                })""")
                print("ORIGINAL_EYE_052 warmup_world_diagnostic",
                      json.dumps(diagnostic,default=str)[:1100],flush=True)
        except Exception as diagnose:
            print("ORIGINAL_EYE_052 warmup_diagnostic_failed",
                  repr(diagnose)[:180],flush=True)
        print("ORIGINAL_EYE_049 viewer_warmup_failed",repr(e)[:420],
              "page_js_errors",repr(_page_errors[-2:])[:250],flush=True)
        _close_visual_page()
        raise

# Keep the one original, read-only eye alive after startup as well as before it.
# Recovery does NOT save images, change the body, write memories, or start another agent.
_retina_watchdog_stop = threading.Event()
_retina_watchdog_thread = None
_retina_page_ready_mono = None
_RETINA_STALE_SECONDS = 12.0
_RETINA_STARTUP_GRACE_SECONDS = 25.0

def _retina_stream_fresh(now):
    with retina_lock:
        latest = retina_frames[-1] if retina_frames else None
    if latest is None:
        return False
    try:
        timestamp = datetime.fromisoformat(latest["at"].replace("Z", "+00:00"))
        age = (now - timestamp).total_seconds()
        return timestamp.tzinfo is not None and -2.0 <= age <= _RETINA_STALE_SECONDS
    except (ValueError, TypeError, KeyError):
        return False

def _ensure_original_eye_stream():
    # Called ONLY on the existing single camera executor, including recovery.
    # No second browser is opened until its predecessor is closed.
    global _retina_page_ready_mono
    if _page is not None:
        if _retina_stream_fresh(datetime.now(timezone.utc)):
            return "fresh"
        if _retina_page_ready_mono is None:
            _retina_page_ready_mono = time.monotonic()
            return "waiting_for_first_frame"
        if time.monotonic() - _retina_page_ready_mono < _RETINA_STARTUP_GRACE_SECONDS:
            return "waiting_for_first_frame"
        print("ORIGINAL_EYE_062 stale_stream_recovering",flush=True)
        _close_visual_page()
        _retina_page_ready_mono = None
    _original_live_page()
    _retina_page_ready_mono = time.monotonic()
    print("ORIGINAL_EYE_062 single_camera_ready_waiting_for_authentic_frames",flush=True)
    return "camera_ready"

@app.on_event("startup")
def warm_original_visual_world():
    global _retina_watchdog_thread
    if _retina_watchdog_thread is not None and _retina_watchdog_thread.is_alive():
        return
    _retina_watchdog_stop.clear()
    def _supervise():
        delay = 5.0
        while not _retina_watchdog_stop.is_set():
            try:
                # Wait outside the camera executor: no endless startup retry
                # loop monopolizing the one worker or queuing duplicate recovery.
                eye_executor.submit(_ensure_original_eye_stream).result()
                delay = 5.0
            except Exception as error:
                print("ORIGINAL_EYE_062 recovery_retry",repr(error)[:350],flush=True)
                delay = min(30.0, max(10.0, delay * 2))
            _retina_watchdog_stop.wait(delay)
    _retina_watchdog_thread = threading.Thread(
        target=_supervise,name="OriginalEyeWatchdog",daemon=True)
    _retina_watchdog_thread.start()

@app.on_event("shutdown")
def stop_original_visual_watchdog():
    _retina_watchdog_stop.set()


def _capture(target_id: str | None = None, expected_pose: dict | None = None) -> dict:
    # Freeze the ORIGINAL run's motor authority before rendering. Captures
    # without a specified target must be just as pose-verified as target probes.
    # This is a read-only observation, never a motor command or fabricated pose.
    # The camera itself reads one original authority state at exposure.
    # No second DB read may replace a legitimate 2-second-old motor pose.
    authority_before = None
    page = _original_live_page()
    print("ORIGINAL_EYE_049 rendering_genuine_event_frame",flush=True)
    _page_errors.clear()
    errors = _page_errors
    try:
            if target_id is None:
                # The isolated browser snaps to one ACTUAL saved motor state.
                # Aurora need NOT remain still while her eye observation is
                # processed. No synthetic action or body position is created.
                snapshot=page.evaluate(
                    "async () => window.__aurora_visual_lab_030.syncOriginalSavedBodyPose()")
                if (snapshot.get("run_id")!=RUN or
                    snapshot.get("source")!="original_supabase_motor_records_only" or
                    snapshot.get("renderer_only") is not True or
                    snapshot.get("motor_commands_issued")!=0):
                    raise RuntimeError("Renderer snapshot lacks original motor provenance")
                original_x=snapshot.get("original_world_grid_x")
                original_y=snapshot.get("original_world_grid_y")
                original_yaw=snapshot.get("original_world_yaw_degrees")
                if not all(isinstance(k,(float,int)) and math.isfinite(k)
                           for k in (original_x,original_y,original_yaw)):
                    raise RuntimeError("Original snapshot was not tied to saved motor position")
                expected_pose={"x":original_x,"y":original_y,"yaw":original_yaw}
            frame = page.evaluate(
                "() => window.__aurora_visual_lab_030.captureEye()")
            if expected_pose is None:
                raise RuntimeError("No original authoritative motor pose to synchronize")
            # Do NOT capture mid-interpolation. Resolve the original Supabase
            # motor position and heading in the spectator BEFORE taking RGB.
            # The model-loading indicator alone does not imply a settled body.
            ex=float(expected_pose["x"])*.25
            ez=float(expected_pose["y"])*.25
            direction=-math.pi/2-math.radians(float(expected_pose["yaw"]))
            direction=math.atan2(math.sin(direction),math.cos(direction))
            settled_pose=None
            for _ in range(3 if target_id is None else 40):
                pose=frame.get("pose") or {}
                diff=math.hypot(float(pose.get("x",-100))-ex,
                                float(pose.get("z",-100))-ez)
                angle=abs(math.atan2(
                    math.sin(float(pose.get("yaw",-100))-direction),
                    math.cos(float(pose.get("yaw",-100))-direction)))
                if diff<.04 and angle<.06:
                    settled_pose=pose
                    break
                time.sleep(.3)
                frame=page.evaluate(
                    "() => window.__aurora_visual_lab_030.captureEye()")
            if settled_pose is None:
                raise RuntimeError("Original avatar body not settled at saved motor pose")
            # The target-specific optical probe is an *additional* validation.
            if target_id is not None:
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
            # A genuine per-event eye is a snapshot of the original native
            # pose, not a requirement that the live neural motor loop stop
            # for the several seconds needed to compress a JPEG.
            # The attestation below refers to the saved pose AT exposure.
            captured_from_authoritative_snapshot=(target_id is None)
            return {
                "run_id":RUN,
                "source":"actual_original_threejs_head_eye_camera",
                "visual_basis":"aurora-031-original-rgb-eye-provisional-v1",
                "viewpoint":"original_saved_3d_body_pose",
                "captured_at":frame["createdAt"],
                "eye_pose":pose,
                "motor_authority_pose_sync_verified":True,
                "motor_authority_pose_sync_tolerance_m":0.04,
                "motor_authority_yaw_tolerance_radians":0.06,
                "motor_authority_before_after_stable":target_id is not None,
                "motor_authority_snapshot_verified":captured_from_authoritative_snapshot,
                "sensor_pose_sync_version":("original_saved_motor_snapshot_v049"
                     if captured_from_authoritative_snapshot
                     else "original_body_authority_settled_v042"),
                "event_frame_rendered_from_original_saved_pose":captured_from_authoritative_snapshot,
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
    except Exception:
        # Preserve an otherwise healthy world across a transient motor-pose
        # change; discard/reinitialize only if the browser context broke.
        try:
            page.evaluate("() => window.__aurora_visual_lab_030?.runId")
        except Exception:
            _close_visual_page()
        raise


@app.get("/health")
def health():
    return {"status":"running","identity":"one-original-Aurora-sensor",
            "run_id":RUN,"can_act":False,"writes_original_brain":False,
            "renders_browser_independent":True,
            "has_captured_frame":cached is not None}


# Experiment 051: inspect the continuously sampled ORIGINAL eye.
# This is short-lived true pixel perception, NOT event memory and NOT
# presently wired into original 128-channel neural executive decisions.
# One authoritative renderer thread owns the camera for all requests.
@app.post("/api/retina051/ingest")
async def ingest_original_private_retina(request: Request):
    # Short-term authentic pixel stream, never permanent image storage.
    # Unauthenticated browsers MUST NOT be able to supply fabricated sight.
    candidate=request.headers.get("X-Aurora-Original-Retina","")
    if not candidate or not hmac.compare_digest(candidate,_RETINA_INGEST_TOKEN):
        raise HTTPException(status_code=403,detail="Original eye stream capability required")
    if request.headers.get("Content-Length","").isdigit():
        if int(request.headers["Content-Length"])>13500:
            raise HTTPException(status_code=413,detail="Oversized retinal exposure")
    body=await request.body()
    if len(body)>13500:
        raise HTTPException(status_code=413,detail="Oversized retinal exposure")
    try:
        frame=json.loads(body)
    except (ValueError,UnicodeDecodeError):
        raise HTTPException(status_code=422,detail="Invalid pixel transport")
    accepted=_receive_retinal_frame(frame)
    return {"accepted":accepted,"original_eye_only":True,
            "no_neural_command":True,"stored_longterm_image":False}


@app.get("/api/retina051/status")
def retina051_status():
    with retina_lock:
        latest=retina_frames[-1] if retina_frames else None
        observed=retina_receive_count
        size=len(retina_frames)
        rejected=retina_rejected_count
    if latest is None:
        raise HTTPException(status_code=503,
            detail="Original retina has not delivered an authentic frame yet")
    age=(datetime.now(timezone.utc)-
         datetime.fromisoformat(latest["at"].replace("Z","+00:00"))).total_seconds()
    return {
        "original_run":RUN,"kind":"real_eye_pixel_stream",
        "source":"actual_original_avatar_eye_render",
        "enabled":True,"frames_observed":observed,
        "most_recent":latest["at"],
        "age_seconds":round(age,3),
        "last_frame_render_ms":latest.get("render_ms"),
        "errors":rejected,
        "buffer_length":size,"buffer_capacity":60,
        "delivery":"browser_optical_eye_to_same_process_bounded_ram",
        "independent_of_jpeg_event_capture":True,
        "brain_receiving_retina":False,
        "neural_delivery_verification":"check original native 052 database trace"
    }

@app.get("/api/retina051/frames")
def retina051_frames(after:int=0,limit:int=8):
    with retina_lock:
        frames=[f for f in retina_frames if f["seq"]>max(after,0)]
        frames=frames[-max(1,min(limit,12)):]
    return {
        "original_run":RUN,"source":"actual_original_avatar_eye_render",
        "brain_receiving_retina":False,
        "delivery":"direct_read_from_original_sensor_memory",
        "frames":frames
    }


@app.get("/api/visual031/capture")
def capture():
    global cached, cached_mono, failures
    # Every invocation renders fresh original-eye pixels for an observed event.
    # Never reuse a 100-second cached image as a new sensory experience.
    # A lock prevents parallel Chromium sessions from racing for the same eye.
    with lock:
        try:
            # Execute all Playwright operations in its owning browser thread.
            # The original camera stays warm, but pixels are NEVER cached.
            result=eye_executor.submit(_capture).result(timeout=175)
            cached=result
            cached_mono=time.monotonic()
            return {**result,"cached":False}
        except Exception as exc:
            failures+=1
            print("ORIGINAL_EYE_049 capture_failure",repr(exc)[:550],flush=True)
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
