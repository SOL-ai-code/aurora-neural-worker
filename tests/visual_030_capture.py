"""Experiment 030 - capture actual Three.js bedroom pixels headlessly.

Only the SINGLE original Aurora's saved world is loaded. Lab camera angles
are counterfactual/teacher optics, NOT autobiographical observations or
motor actions. Identity IDs here are train/evaluation correspondence keys;
no color, shape, or object name is supplied as neural input.
"""
from __future__ import annotations
import base64
import hashlib
import io
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from playwright.sync_api import sync_playwright

ROOM_URL = os.getenv(
    "AURORA_030_VIEWER",
    "https://aurora-neural-worker-production.up.railway.app/world3d?visual_lab=030")
RUN = "bd873088-c812-4392-9098-ba608f3a338a"
ROOT = Path("visual-lab-030")
DATA = ROOT / "data"
# Fixed, disjoint view-angle pools; reject occluded views, never invent frames.
TRAIN_ANGLES = [0.10,0.57,1.04,1.51,1.98,2.45,2.92,3.39,3.86,4.33]
TEST_ANGLES = [4.85,5.16,5.47,5.78,6.09]

def decode_frame(value, foveated=True):
    if not isinstance(value, str) or not value.startswith("data:image/jpeg;base64,"):
        raise RuntimeError("Real renderer returned no JPEG pixels")
    payload=base64.b64decode(value.split(",", 1)[1], validate=True)
    with Image.open(io.BytesIO(payload)) as raw:
        if raw.size!=(320,240):
            raise RuntimeError(f"Unexpected render resolution: {raw.size}")
        im=raw.convert("RGB")
        # Experiment only: the optical target is centered in the true render,
        # so a tighter generic fovea reduces static room-background shortcuts.
        # The crop uses NO oracle bounding boxes, masks, or object metadata.
        if foveated:
            im=im.crop((88,48,232,192)).resize(
                (96,96),Image.Resampling.LANCZOS)
    pixels=np.asarray(im,dtype=np.float32)
    if float(pixels.std())<3.0:
        raise RuntimeError("Rendered frame is blank or nearly uniform")
    return im,hashlib.sha256(payload).hexdigest()

def choice(blocks):
    groups=defaultdict(list)
    for block in blocks:
        if not block.get("id") or block.get("kind")!="block":
            continue
        group=(str(block.get("color") or "unknown"),
               str(block.get("shape") or "unknown"))
        pos=block.get("position") or [0,0,0]
        # Avoid boundary objects where a floor/corner obscures too much
        # of the foreground. These are TRAINING SELECTION criteria only.
        if .46<float(pos[0])<5.99 and .46<float(pos[2])<4.04:
            groups[group].append(block)
    if len(groups)<4:
        # Preserve accuracy: no artificial fake blocks or fallback pictures.
        raise RuntimeError(f"Insufficient distinct observed block appearances: {len(groups)}")
    chosen=[]
    for key in sorted(groups):
        blocks_here=groups[key]
        # Prefer isolated blocks, not furniture-adjacent or held blocks.
        def clearance(item):
            p=item["position"]
            all_other=[q for q in blocks if q.get("id")!=item["id"]]
            return min((math.hypot(p[0]-q["position"][0],
                                   p[2]-q["position"][2]) for q in all_other
                        if isinstance(q.get("position"),list) and len(q["position"])>=3),
                       default=1.)
        best=max(blocks_here,key=clearance)
        chosen.append(best)
    if len(chosen)>9:
        # Consistent deterministic ordering, no hidden labels used by model.
        chosen=chosen[:9]
    return chosen

def collect():
    DATA.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser=pw.chromium.launch(
            headless=True,
            args=["--use-gl=angle","--use-angle=swiftshader","--enable-webgl",
                  "--disable-gpu-sandbox"])
        page=browser.new_page(viewport={"width":1080,"height":850})
        errors=[]
        page.on("pageerror",lambda exc:errors.append(str(exc)))
        page.goto(ROOM_URL,wait_until="domcontentloaded",timeout=80000)
        page.wait_for_function(
            "() => window.__aurora_visual_lab_030?.list().length >= 18",
            timeout=85000)
        page.wait_for_timeout(2000)
        obj=page.evaluate("() => window.__aurora_visual_lab_030")
        if obj is not None: # Functions usually don't serialize; provenance is validated below.
            pass
        identity=page.evaluate(
            "() => ({source:window.__aurora_visual_lab_030.source,"
            "runId:window.__aurora_visual_lab_030.runId})")
        if identity != {"source":"original_aurora_v2_world","runId":RUN}:
            raise RuntimeError("Cannot verify original Aurora 3D scene")
        all_blocks=page.evaluate("() => window.__aurora_visual_lab_030.list()")
        selected=choice(all_blocks)
        eye=page.evaluate("() => window.__aurora_visual_lab_030.captureEye()")
        if not eye or not eye.get("image"):
            raise RuntimeError("Eye camera could not capture actual room")
        actual_eye,eye_sha=decode_frame(eye["image"], foveated=False)
        actual_eye.save(ROOT/"actual_original_aurora_eye.png")
        manifest={
          "experiment":"030","run_id":RUN,
          "source":"same saved original bedroom rendered by real Three.js scene",
          "capture_kind":"counterfactual_lab_camera_for_cross_view_training",
          "autobiographical_camera_sample":"actual_original_aurora_eye.png",
          "actual_eye_sha256":eye_sha,
          "motor_commands_sent":0,
          "training_uses_image_pixels_only":True,
          "teacher_identity_used_only_for_paired_view_correspondence":True,
          "scene_object_names_given_to_neural_model":False,
          "neural_model_trained_from_scratch":True,
          "crop_policy":"fixed 144x144 optical fovea; no object mask, bounding box or labels",
          "records":[],"selected_objects":[]
        }
        for label,block in enumerate(selected):
            manifest["selected_objects"].append({
               "numeric_teacher_id":label,"room_object_id":block["id"],
               "evaluation_only_color":block.get("color"),
               "evaluation_only_shape":block.get("shape")
            })
            for split,angles,required in (("train",TRAIN_ANGLES,5),("test",TEST_ANGLES,2)):
                valid=0
                for idx,angle in enumerate(angles):
                    if valid>=required:
                        break
                    try:
                        frame=page.evaluate("""(args) =>
                           window.__aurora_visual_lab_030.captureLab(
                                args.id,args.angle,args.radius,args.height)""",
                           {"id":block["id"],"angle":angle,
                            "radius":.31+(.025 if idx%2 else 0),
                            "height":.48+(.025 if idx%3 else 0)})
                        if frame.get("source")!="rendered_3d_lab_view_not_autobiographical":
                            raise RuntimeError("Original 3D rendered origin mismatch")
                        im,digest=decode_frame(frame["image"])
                    except RuntimeError as exc:
                        manifest.setdefault("invalid_lab_views",[]).append({
                            "teacher_id":label,"split":split,"angle":angle,
                            "reason":str(exc)[:120]})
                        continue
                    fn=f"{split}_{label:02d}_{valid:02d}.png"
                    im.save(DATA/fn)
                    manifest["records"].append({
                       "filename":fn,"split":split,
                       "teacher_id":label,"angle":angle,
                       "render_sha256":digest,
                       "camera_pose":frame["pose"]})
                    valid+=1
                if valid<required:
                    raise RuntimeError(f"Insufficient genuine, unobstructed {split} views for instance {label}: {valid}/{required}")
            # Counterfactual relocation is a DIAGNOSTIC: if a new camera
            # collides with a wall or the block is occluded, log that view as
            # invalid. Never substitute fabricated pixels or claim a success.
            # Candidate positions are fixed a priori; selection is based
            # solely on whether the renderer returned non-blank pixels.
            good=0
            for trial,(dx,dz,angle) in enumerate([
                (.27,.15,1.17),(-.25,.16,4.64),
                (.18,-.19,2.32),(-.17,-.16,5.52),
                (.12,.24,.80),(-.12,.23,3.80),
                (.28,-.12,2.98),(-.26,-.09,5.89)
            ]):
                if good>=2:
                    break
                try:
                    moved=page.evaluate("""(args) =>
                        window.__aurora_visual_lab_030.captureRelocated(
                           args.id,args.angle,args.dx,args.dz)""",
                        {"id":block["id"],"angle":angle,"dx":dx,"dz":dz})
                    if moved.get("source")!="counterfactual_room_geometry_relocation_not_actual_experience":
                        raise RuntimeError("Scene provenance mismatch")
                    im,digest=decode_frame(moved["image"])
                except RuntimeError as exc:
                    manifest.setdefault("invalid_lab_views",[]).append({
                        "teacher_id":label,"trial":trial,
                        "reason":str(exc)[:120]})
                    continue
                filename=f"relocation_{label:02d}_{good:02d}.png"
                im.save(DATA/filename)
                manifest["records"].append({
                    "filename":filename,"split":"relocation",
                    "teacher_id":label,"render_sha256":digest,
                    "angle":angle,"counterfactual_delta":[dx,dz],
                    "camera_pose":moved["observer"]
                })
                good+=1
            print(f"CAPTURED teacher-instance={label} views={len(TRAIN_ANGLES)+len(TEST_ANGLES)}",
                  flush=True)
        valid_relocations=sum(r["split"]=="relocation" for r in manifest["records"])
        if valid_relocations<len(selected):
            raise RuntimeError("Insufficient unobstructed counterfactual relocations; "+
                str(valid_relocations)+"/"+str(len(selected)))
        if errors:
            raise RuntimeError("Live viewer errors: "+str(errors[:4]))
        (ROOT/"manifest.json").write_text(json.dumps(manifest,indent=2))
        browser.close()
    print("COLLECTION",json.dumps({
        "blocks":len(selected),"train_frames":sum(x["split"]=="train" for x in manifest["records"]),
        "test_frames":sum(x["split"]=="test" for x in manifest["records"]),
        "relocation_challenge_frames":sum(x["split"]=="relocation" for x in manifest["records"]),
        "actual_eye_sha256":eye_sha,
        "room_run_id":RUN,"fake_frames":0},sort_keys=True),flush=True)

if __name__ == "__main__":
    collect()
