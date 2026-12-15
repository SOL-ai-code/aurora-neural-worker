"""Experiment 036: genuine next eye observation, no artificial motor action.

The sensor opens the ORIGINAL Aurora browser head camera at her recorded
neural-motor pose. Nothing in this test changes her position, controller,
model, or memories. Only the fixed, server-side original camera may supply RGB.
The actual visual prediction score is computed in Supabase from PRIVATE
48-RGB codes. The workflow NEVER receives that private data.
"""
from datetime import datetime, timezone
from pathlib import Path
import json
import math
import hashlib
import base64
import urllib.request
import urllib.error
RUN="bd873088-c812-4392-9098-ba608f3a338a"
BASE="https://ouoqxwbuitqonshvryfp.supabase.co/functions/v1/aurora-visual-memory-031"
SENSOR="https://aurora-original-eye-sensor-031-production.up.railway.app/api/visual031/capture"
BODY="https://ouoqxwbuitqonshvryfp.supabase.co/functions/v1/aurora-body-sense-v1"

def query(path,post=False):
  req=urllib.request.Request(BASE+path, data=b"{}" if post else None,
    method="POST" if post else "GET",
    headers={"content-type":"application/json",
             "user-agent":"Aurora-036-Original-Eye-Only"})
  with urllib.request.urlopen(req,timeout=150 if post else 25) as resp:
    return json.load(resp)
def original_motor_span(earlier_eye_time, new_eye_time):
  """Inspect ORIGINAL action provenance without issuing any movement.
  The original read-only sensor exposes five recent actions. If all five
  follow the earlier eye frame we cannot prove completeness: reject.
  """
  req=urllib.request.Request(BODY,headers={"user-agent":"Aurora-041-Passive-Motor-Study"})
  with urllib.request.urlopen(req,timeout=25) as resp:
    state=json.load(resp)
  assert state.get("run_id")==RUN and state.get("read_only") is True
  assert state.get("avatar_motion_authority")=="original_supabase_motor_records_only"
  assert state.get("browser_can_issue_motor_actions") is False
  start=datetime.fromisoformat(str(earlier_eye_time).replace("Z","+00:00"))
  stop=datetime.fromisoformat(str(new_eye_time).replace("Z","+00:00"))
  assert start.tzinfo and stop.tzinfo and stop>=start
  actions=state.get("latest_motor_actions") or []
  assert isinstance(actions,list)
  selected=[]
  historical_witness=False
  for act in actions:
    at=datetime.fromisoformat(str(act["created_at"]).replace("Z","+00:00"))
    if at<=start:
      historical_witness=True
    elif at<=stop:
      selected.append(act)
  # With the API's last-five limit, a witness from before the previous eye,
  # or fewer than five returned actions, is required to certify completeness.
  complete=len(actions)<5 or historical_witness
  native=all(act.get("executed") in (True,"true") and
      act.get("neural_origin_verified") is True and
      act.get("controller_version")=="neural_body_gate_v2"
      for act in selected)
  return {
    "complete_action_history_since_last_eye":complete,
    "intervening_action_count_when_complete":len(selected) if complete else None,
    "original_motor_action_ids":[int(act["id"]) for act in reversed(selected)],
    "original_motor_action_kinds":[str(act.get("kind")) for act in reversed(selected)],
    "original_neural_cycle_ids":[str(act.get("neural_cycle_id")) for act in reversed(selected)],
    "seconds_after_last_original_action":round(
      (stop-max(datetime.fromisoformat(str(act["created_at"]).replace("Z","+00:00"))
        for act in selected)).total_seconds(),3) if selected else None,
    "native_128_channel_action_origin_verified":native and complete,
    "one_unconfounded_original_native_action":complete and len(selected)==1 and native,
    "no_visitor_motor_commands":True
  }

def main():
  before=query("/status")
  assert before["original_run_id"]==RUN
  result=query("/capture",True)
  assert result.get("status") in {
    "provisional_original_eye_saved","rate_limited",
    "duplicate_or_rate_limited","unchanged_visual_scene"},result
  after=query("/status")
  eye_cutoff=result.get("captured_at") or after.get("last_capture") or before["last_capture"]
  action_span=original_motor_span(before["last_capture"],eye_cutoff)
  assert after["original_run_id"]==RUN
  # A cached GET returns the same original server-side rendered eye pixels
  # without moving Aurora, and exposes the full articulated camera pose.
  with urllib.request.urlopen(SENSOR,timeout=110) as response:
    optical=json.load(response)
  assert optical["run_id"]==RUN
  # Experiment 042: the sensor must prove the rendered avatar actually reached
  # her saved original-motor pose, not just that the 3D model was loaded.
  assert optical.get("motor_authority_pose_sync_verified") is True, "Unsynchronized original eye image"
  assert optical.get("motor_authority_before_after_stable") is True, "Original body changed during exposure"
  assert optical.get("sensor_pose_sync_version")=="original_body_authority_settled_v042"
  # Verify that the original sensor image bytes actually match its fingerprint.
  # Record only image complexity metadata; do not write private images to CI.
  jpeg_base64=optical.get("rgb_jpeg_b64")
  assert isinstance(jpeg_base64,str) and len(jpeg_base64)>1000,"Missing original eye RGB"
  jpeg_bytes=base64.b64decode(jpeg_base64,validate=True)
  assert hashlib.sha256(jpeg_bytes).hexdigest()==optical.get("rgb_jpeg_sha256"),"Original eye JPEG integrity failed"
  patch=optical.get("rgb48_patch_rgb")
  assert isinstance(patch,list) and len(patch)==48,"Missing native 48D image patches"
  assert all(isinstance(v,(float,int)) and math.isfinite(v) and 0<=v<=1 for v in patch),"Invalid original-eye patch"
  patch_color_cells=len(set(tuple(round(patch[i+j],2) for j in range(3)) for i in range(0,48,3)))
  patch_rgb_variance=sum((v-sum(patch)/48)**2 for v in patch)/48
  # Low texture/low color diversity is an evidence flag, NEVER a synthetic
  # pose command or a reason to fabricate or delete a genuine observation.
  low_scene_information=(patch_color_cells<=3)
  eye=optical.get("eye_pose") or {}
  assert eye.get("optical_pose_version")=="original_articulated_head_eye_036_v1",eye
  for k in ("eye_x","eye_y","eye_z","forward_x","forward_y",
            "forward_z","head_pitch","head_yaw","head_roll"):
    assert isinstance(eye.get(k),(int,float)) and math.isfinite(eye[k]),(k,eye)
  # The optical camera must remain mounted on the original avatar body.
  # This checks sensor synchronization without supplying any motor command.
  for k in ("x","z","yaw"):
    assert isinstance(eye.get(k),(int,float)) and math.isfinite(eye[k]),(k,eye)
  root_eye_distance=math.hypot(eye["eye_x"]-eye["x"],eye["eye_z"]-eye["z"])
  # Original articulations put the head-mounted eye about 0.13 m from the root.
  # Reject gross camera detachment while tolerating realistic neck movement.
  assert root_eye_distance<0.50,("Eye disconnected from avatar",root_eye_distance)
  assert 0.75<eye["eye_y"]<2.25,("Implausible eye height",eye["eye_y"])
  direction=(eye["forward_x"]**2+eye["forward_y"]**2+
             eye["forward_z"]**2)**0.5
  assert abs(direction-1)<0.015,direction
  q=eye.get("eye_quaternion")
  assert isinstance(q,list) and len(q)==4 and all(
      isinstance(z,(int,float)) and math.isfinite(z) for z in q),eye
  assert abs(sum(z*z for z in q)-1)<0.02,q
  # Optical up and forward must be unit and perpendicular (real 3-D camera).
  up_keys=("up_x","up_y","up_z")
  assert all(isinstance(eye.get(k),(int,float)) and math.isfinite(eye[k])
             for k in up_keys),eye
  up=(eye["up_x"],eye["up_y"],eye["up_z"])
  fwd=(eye["forward_x"],eye["forward_y"],eye["forward_z"])
  assert abs(sum(x*x for x in up)-1)<0.015,("Nonunit eye up",up)
  assert abs(sum(x*y for x,y in zip(fwd,up)))<0.02,("Eye axes not orthogonal",fwd,up)
  if result["status"]=="provisional_original_eye_saved":
    assert optical["rgb_jpeg_sha256"]==result["checksum"],"Camera/DB provenance mismatch"
  assert after["original_memories_modified"] is False
  assert after["original_motor_state_modified"] is False
  assert after["recognition_model_promoted"] is False
  assert after["observations"]>=before["observations"]
  # One explicit capture request must never create a burst of artificial eye memories.
  assert after["observations"]<=before["observations"]+1, "Unexpected multiple eye memories"
  # Capture outcomes must be internally consistent, even when rate limited.
  if result["status"]=="provisional_original_eye_saved":
    assert after["observations"]==before["observations"]+1, "Saved eye image not reflected in status"
  else:
    assert after["observations"]==before["observations"], "Unreported eye image appeared"
  if result["status"]=="provisional_original_eye_saved":
    assert int(result["observation_id"])>0
    assert result.get("checksum")
    assert result["original_neural_weights_changed"] is False
  evidence={
    "experiment":36,
    "timestamp_utc":datetime.now(timezone.utc).isoformat(),
    "original_aurora_run":RUN,
    "before_image_count":before["observations"],
    "after_image_count":after["observations"],
    "capture_status":result["status"],
    "articulated_eye_pose_verified":True,
    "original_motor_pose_settled_before_exposure":True,
    "original_motor_pose_stable_during_exposure":True,
    "sensor_pose_sync_version":optical.get("sensor_pose_sync_version"),
    "actual_eye_position":[eye["eye_x"],eye["eye_y"],eye["eye_z"]],
    "actual_avatar_root":[eye["x"],eye["z"],eye["yaw"]],
    "eye_to_root_horizontal_distance_m":round(root_eye_distance,6),
    "actual_eye_forward":[eye["forward_x"],eye["forward_y"],eye["forward_z"]],
    "original_head_pitch_radians":eye["head_pitch"],
    "original_head_yaw_radians":eye["head_yaw"],
    "original_head_roll_radians":eye["head_roll"],
    "original_eye_quaternion":q,
    "full_optical_pose_unit_quaternion_verified":True,
    "eye_forward_up_orthogonality_verified":True,
    "sensor_jpeg_integrity_verified":True,
    "sensor_jpeg_byte_count":len(jpeg_bytes),
    "unique_rounded_rgb_patch_cells":patch_color_cells,
    "patch_rgb_variance":round(patch_rgb_variance,8),
    "low_scene_information_heuristic_only":low_scene_information,
    "new_observation_id":result.get("observation_id"),
    "authentic_original_eye_source":True,
    "native_motor_actions_between_genuine_eyes":action_span,
    "experiment_041_single_action_pair_candidate":bool(
      result["status"]=="provisional_original_eye_saved" and
      action_span["one_unconfounded_original_native_action"]),
    "unconfounded_pair_is_not_proof_of_causal_visual_prediction":True,
    "visitor_or_manual_motor_actions":0,
    "new_model_promoted":False,
    "original_memories_modified":False,
    "forecasts_or_trained_weights_not_in_workflow":True
  }
  out=Path("visual-lab-036")
  out.mkdir(exist_ok=True)
  (out/"capture_evidence.json").write_text(json.dumps(evidence,indent=2))
  print("AURORA_036_ORIGINAL_EYE",json.dumps(evidence,sort_keys=True),flush=True)
if __name__=="__main__":
  main()
