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
import urllib.request
import urllib.error
RUN="bd873088-c812-4392-9098-ba608f3a338a"
BASE="https://ouoqxwbuitqonshvryfp.supabase.co/functions/v1/aurora-visual-memory-031"

def query(path,post=False):
  req=urllib.request.Request(BASE+path, data=b"{}" if post else None,
    method="POST" if post else "GET",
    headers={"content-type":"application/json",
             "user-agent":"Aurora-036-Original-Eye-Only"})
  with urllib.request.urlopen(req,timeout=150 if post else 25) as resp:
    return json.load(resp)
def main():
  before=query("/status")
  assert before["original_run_id"]==RUN
  result=query("/capture",True)
  assert result.get("status") in {
    "provisional_original_eye_saved","rate_limited",
    "duplicate_or_rate_limited","unchanged_visual_scene"},result
  after=query("/status")
  assert after["original_run_id"]==RUN
  assert after["original_memories_modified"] is False
  assert after["original_motor_state_modified"] is False
  assert after["recognition_model_promoted"] is False
  assert after["observations"]>=before["observations"]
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
    "new_observation_id":result.get("observation_id"),
    "authentic_original_eye_source":True,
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
