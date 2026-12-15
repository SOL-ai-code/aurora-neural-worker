"""Experiment 031: validate real server-side eye and private Supabase persistence.
The POST body is discarded by the server. No artificial image or world mutation.
"""
import json
import hashlib
import base64
import re
import urllib.request
import urllib.error
SENSOR="https://aurora-original-eye-sensor-031-production.up.railway.app"
INGEST="https://ouoqxwbuitqonshvryfp.supabase.co/functions/v1/aurora-visual-memory-031"
RUN="bd873088-c812-4392-9098-ba608f3a338a"
def get(url):
 try:
  with urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"Aurora-Original-Eye-031-QA"}),timeout=110) as response:
   return response.status,json.load(response)
 except urllib.error.HTTPError as err:
  print("ORIGINAL_EYE_HTTP_ERROR",url,err.code,err.read(4000).decode("utf-8","replace"),flush=True)
  raise
def run():
 status,health=get(SENSOR+"/health")
 assert status==200 and health["run_id"]==RUN and health["can_act"] is False,health
 print("SENSOR_HEALTH",json.dumps(health),flush=True)
 status,eye=get(SENSOR+"/api/visual031/capture")
 assert status==200 and eye["run_id"]==RUN and eye["source"]=="actual_original_threejs_head_eye_camera",eye
 assert eye["body_actions_requested"]==0
 assert eye["autobiographical_memory_promoted"] is False
 assert eye["frame_width"]==320 and eye["frame_height"]==240
 assert re.fullmatch(r"[0-9a-f]{16}",eye.get("rgb_perceptual_hash_64","")),eye.get("rgb_perceptual_hash_64")
 assert len(eye["rgb_jpeg_b64"])>1000 and len(eye["rgb48_png_b64"])>100
 jpeg=base64.b64decode(eye["rgb_jpeg_b64"],validate=True)
 assert jpeg[:2]==b"\xff\xd8"
 assert hashlib.sha256(jpeg).hexdigest()==eye["rgb_jpeg_sha256"]
 assert eye.get("rgb48_patch_basis")=="rgb48_patches_4x4_untrained_v1",eye
 assert len(eye.get("rgb48_patch_rgb",[]))==48,eye.get("rgb48_patch_rgb")
 assert all(isinstance(n,(float,int)) and 0<=n<=1 for n in eye["rgb48_patch_rgb"])
 print("VERIFIED_ACTUAL_EYE",json.dumps({
    "sha256":eye["rgb_jpeg_sha256"],"scene_hash":eye["scene_state_digest"],
    "pose":eye["eye_pose"],"blocks":eye["block_count"],
    "original_agent_id":eye["run_id"]}),flush=True)
 request=urllib.request.Request(INGEST+"/capture",data=b"{}",method="POST",
   headers={"Content-Type":"application/json","User-Agent":"Aurora-031-Sensor-Integration-Test"})
 with urllib.request.urlopen(request,timeout=110) as response:
  saved=json.load(response)
  assert response.status==200 and saved["status"] in (
    "provisional_original_eye_saved","duplicate_or_rate_limited",
    "rate_limited","unchanged_visual_scene"),saved
 print("PERSISTENCE_RESULT",json.dumps(saved),flush=True)
 status,summary=get(INGEST+"/status")
 assert status==200 and summary["original_run_id"]==RUN,summary
 assert summary["observations"]>=2,summary
 assert summary["preserved_original_full_rgb_frames"]>=1,summary
 assert summary["provisional_compact_visual_codes"]>=1,summary
 if saved["status"]=="provisional_original_eye_saved":
  assert summary["provisional_compact_visual_codes"]>=2,summary
  assert str(saved.get("nearest_prior_observation_id")) in ("2","3"),saved
 assert summary["recognition_model_promoted"] is False
 assert summary["original_memories_modified"] is False
 print("DATABASE_VALIDATED",json.dumps(summary),flush=True)
if __name__=="__main__":run()
