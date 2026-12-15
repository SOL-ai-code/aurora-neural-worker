"""Experiment 033: original autonomous motor orientation -> real camera gaze.

Read-only observer. Fetches the last *actual, verified* motor command, then
checks where its saved target projects in the real Three.js head-eye optics.
No visitor motor commands, scripted head turns, artificial target images,
new Aurora runs, or language-model substitution.
"""
from __future__ import annotations
import base64
import hashlib
import io
import json
import time
import urllib.request
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright

BODY="https://ouoqxwbuitqonshvryfp.supabase.co/functions/v1/aurora-body-sense-v1"
VIEWER="https://aurora-neural-worker-production.up.railway.app/world3d?visual_lab=030"
RUN="bd873088-c812-4392-9098-ba608f3a338a"
OUT=Path("visual-lab-033")

def current_body():
    with urllib.request.urlopen(BODY, timeout=30) as response:
        data=json.load(response)
    assert data["run_id"]==RUN
    assert data["read_only"] is True
    assert data["avatar_motion_authority"]=="original_supabase_motor_records_only"
    return data

def main():
    OUT.mkdir(exist_ok=True)
    before=current_body()
    last=(before.get("latest_motor_actions") or [None])[0]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(headless=True,args=[
            "--no-sandbox","--enable-webgl","--use-gl=angle",
            "--use-angle=swiftshader","--disable-gpu-sandbox"])
        page=browser.new_page(viewport={"width":1040,"height":800})
        errors=[]
        page.on("pageerror",lambda err:errors.append(str(err)))
        page.goto(VIEWER,wait_until="domcontentloaded",timeout=80000)
        page.wait_for_function(
            "() => window.__aurora_visual_lab_030?.list().length>=18 "+
            "&& document.getElementById('modelStatus')?.textContent?.includes('skinned GLB body active') "+
            "&& document.getElementById('poseStatus')?.textContent?.includes('Recorded position')",
            timeout=85000)
        page.wait_for_timeout(1400)
        ident=page.evaluate("() => ({source:window.__aurora_visual_lab_030.source,runId:window.__aurora_visual_lab_030.runId})")
        assert ident=={"source":"original_aurora_v2_world","runId":RUN},ident
        eye=page.evaluate("() => window.__aurora_visual_lab_030.captureEye()")
        assert eye and eye["image"].startswith("data:image/jpeg;base64,"),eye
        raw=base64.b64decode(eye["image"].split(",",1)[1],validate=True)
        with Image.open(io.BytesIO(raw)) as im:
            assert im.size==(320,240)
            im.convert("RGB").save(OUT/"original_motor_eye_033.png")
        # Experiment 034 optical QA: take any saved original block and
        # independently raycast the real scene from Aurora's actual eyes.
        # This is NOT another neural decision or a success classification.
        sample=page.evaluate(
            "() => window.__aurora_visual_lab_030.list()[0].id")
        sample_probe=page.evaluate(
            "(id) => window.__aurora_visual_lab_030.inspectEyeTarget(id)",sample)
        assert sample_probe["occlusion_tested"] is True,sample_probe
        assert isinstance(sample_probe["unobstructed_target_center"],bool),sample_probe
        assert isinstance(sample_probe["nearer_occluding_surfaces"],int),sample_probe
        assert sample_probe["model_recognized_object"] is False
        assert sample_probe["viewer_or_body_motor_commands"]==0
        if sample_probe["unobstructed_target_center"]:
            assert sample_probe["point_in_camera_frustum"] is True
        print("RAYCAST_ORIGINAL_EYE_034",json.dumps({
            "raycast_performed":True,
            "target_center_unobstructed":sample_probe["unobstructed_target_center"],
            "center_in_frustum":sample_probe["point_in_camera_frustum"],
            "nearer_occluders":sample_probe["nearer_occluding_surfaces"],
            "original_neural_intent_not_changed":True
        },sort_keys=True),flush=True)
        report={
          "experiment":"033","source":"actual_original_room_and_head_eye",
          "original_run":RUN,
          "eye_frame_sha256":hashlib.sha256(raw).hexdigest(),
          "original_head_eye_frame_recorded":True,
          "spectator_does_not_send_motor_commands":True,
          "original_neural_weights_modified":False,
          "autobiographical_memories_modified":False,
          "latest_action_verified":bool(last and last.get("neural_origin_verified")),
          "original_motor_goal":None if not last else last.get("original_motor_goal_id"),
          "evaluated_target":False,
          "evidence_limit":"Camera frustum projection only, not evidence of actual object recognition or unoccluded pixels."
        }
        after=current_body()
        last_after=(after.get("latest_motor_actions") or [None])[0]
        if last and last_after and last.get("id")==last_after.get("id") \
          and last.get("neural_origin_verified") is True \
          and last.get("kind")=="orient_to" \
          and isinstance(last.get("object_id"),str):
            target=last["object_id"]
            probe=page.evaluate(
              "(id) => window.__aurora_visual_lab_030.inspectEyeTarget(id)",target)
            assert probe["source"]=="same_original_aurora_head_eye_camera",probe
            assert probe["viewer_or_body_motor_commands"]==0
            report["evaluated_target"]=True
            report["neural_target_id_for_evaluation_only"]=target
            report["gaze_projection"]=probe
            # The screen X coordinate is unreliable when Y is far outside
            # the projection frustum. Do not mistake perspective distortion
            # for an independently commanded sideways head movement.
            if abs(probe["actual_bone_pitch_deg"]) > probe["limited_head_pitch_max_abs_deg"]+.05:
                raise AssertionError("Original articulated head exceeded real mechanical limit: "+str(probe))
            physically_reachable=abs(probe["required_gaze_elevation_deg"]) <= (
                probe["limited_head_pitch_max_abs_deg"]+
                probe["vertical_fov_half_angle_deg"])
            if physically_reachable:
                if abs(probe["normalized_screen_point"][0])>.28:
                    raise AssertionError(
                      "Original neurally oriented target misaligned horizontally: "+str(probe))
                if not probe["point_in_camera_frustum"]:
                    raise AssertionError(
                      "Motor-selected target should be visible but is outside camera frustum: "+str(probe))
                report["gaze_result"]="neural_target_inside_real_eye_frustum"
            else:
                report["gaze_result"]="original_target_outside_physical_eye_limit"
                report["invisible_to_actual_head_camera"]=True
        if errors:
            raise AssertionError("Viewer errors: "+str(errors[:3]))
        (OUT/"gaze_alignment_report.json").write_text(json.dumps(report,indent=2))
        print("GAZE_ALIGNMENT",json.dumps(report,sort_keys=True),flush=True)
        browser.close()
if __name__=="__main__":
    main()
