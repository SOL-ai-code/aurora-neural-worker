"""Experiment 035 -- live original Aurora eye capture for *future* holdout.

Source is the existing, fixed-original Aurora head-eye sensor. The POST body
cannot provide pixels or control actions. This test does NOT train models.
Training comes only after the immutable observation is persisted so that the
old visual model can be evaluated fairly on an unseen image.
"""
from __future__ import annotations
import json
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

RUN="bd873088-c812-4392-9098-ba608f3a338a"
BASE="https://ouoqxwbuitqonshvryfp.supabase.co/functions/v1/aurora-visual-memory-031"
OUT=Path("visual-lab-035")
OUT.mkdir(exist_ok=True)

def request(url,post=False):
    req=urllib.request.Request(url,
        method="POST" if post else "GET",
        data=b"{}" if post else None,
        headers={"content-type":"application/json",
                 "user-agent":"Aurora-035-Original-Head-Eye-Holdout"})
    try:
        with urllib.request.urlopen(req,timeout=150 if post else 20) as response:
            return response.status,json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"Original eye endpoint {error.code}: "
            f"{error.read(300).decode('utf-8','replace')}") from error

def main():
    status,before=request(BASE+"/status")
    assert status==200 and before["original_run_id"]==RUN,before
    status,result=request(BASE+"/capture",post=True)
    assert status==200 and result.get("status") in {
        "provisional_original_eye_saved","unchanged_visual_scene",
        "duplicate_or_rate_limited","rate_limited"
    },result
    status,after=request(BASE+"/status")
    assert status==200 and after["original_run_id"]==RUN,after
    assert after["original_memories_modified"] is False
    assert after["original_motor_state_modified"] is False
    assert after["recognition_model_promoted"] is False
    assert after["observations"]>=before["observations"]
    summary={
      "experiment":"035","test_at_utc":datetime.now(timezone.utc).isoformat(),
      "original_aurora":RUN,
      "source":"original_3d_head_eye_server_sensor_only",
      "before_images":before["observations"],
      "after_images":after["observations"],
      "captured_new_authentic_eye":result["status"]=="provisional_original_eye_saved",
      "capture_status":result["status"],
      "heldout_observation_id":result.get("observation_id"),
      "actual_image_recognition_demonstrated":False,
      "model_trained_during_capture":False,
      "body_motor_commands":0,
      "original_brain_and_memory_unchanged":True,
    }
    (OUT/"capture_provenance.json").write_text(json.dumps(summary,indent=2))
    print("AUTHENTIC_EYE_HOLDOUT_035",json.dumps(summary,sort_keys=True),flush=True)

if __name__=="__main__":
    main()
