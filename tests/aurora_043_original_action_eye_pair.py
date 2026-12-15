"""Experiment 043: one bounded prospective original-Aurora eye/action/eye pair.

Never issues a motor command. This ONE GitHub Actions job observes the original
native neural executive's next spontaneous, verified action. The pre-action
RGB48 vector is frozen before that action; both RGB frames must be real eye
captures synchronized with the authoritative original motor pose (042).

No pretrained model, parallel Aurora, scheduled recurrence, visual labels,
neural/controller writes or fabricated camera/scene states. Only the existing
verified eye ingestion function may persist authentic images. Evidence excludes
private frame bytes, RGB48 vectors, service secrets, or conversation data.

A single run times out if no action happens. It does not retry in perpetuity.
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
from pathlib import Path
import time
import urllib.request
from datetime import datetime, timezone

RUN = "bd873088-c812-4392-9098-ba608f3a338a"
BODY = "https://ouoqxwbuitqonshvryfp.supabase.co/functions/v1/aurora-body-sense-v1"
INGEST = "https://ouoqxwbuitqonshvryfp.supabase.co/functions/v1/aurora-visual-memory-031"
SENSOR = "https://aurora-original-eye-sensor-031-production.up.railway.app/api/visual031/capture"
OUT = Path("visual-lab-043") / "native_action_pair_evidence.json"
OUT.parent.mkdir(parents=True, exist_ok=True)

def request(url: str, post: bool = False, timeout: int = 45) -> dict:
    req = urllib.request.Request(
        url, data=b"{}" if post else None,
        method="POST" if post else "GET",
        headers={"User-Agent": "Aurora-043-one-original-neural-action-study/1",
                 "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)

def parse_time(value: str) -> datetime:
    v = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if v.tzinfo is None:
        raise ValueError("Eye or native action time missing timezone")
    return v

def body() -> dict:
    s = request(BODY)
    assert s["identity"] == "one-original-Aurora" and s["run_id"] == RUN
    assert s["read_only"] is True
    assert s["avatar_motion_authority"] == "original_supabase_motor_records_only"
    assert s["browser_can_issue_motor_actions"] is False
    return s

def action_id(s: dict) -> int:
    return int((s.get("latest_motor_actions") or [{"id": 0}])[0]["id"])

def same_authority_pose(first: dict, later: dict) -> bool:
    a, b = first["run"], later["run"]
    pa, pb = a["avatar_position"], b["avatar_position"]
    ra, rb = a["avatar_orientation"], b["avatar_orientation"]
    xy = math.hypot(float(pa["x"])-float(pb["x"]),
                    float(pa["y"])-float(pb["y"]))
    dyaw = math.atan2(
        math.sin(math.radians(float(ra["yaw"])-float(rb["yaw"]))),
        math.cos(math.radians(float(ra["yaw"])-float(rb["yaw"]))))
    return xy < 0.05 and abs(dyaw) < 0.06

def validate_eye_pose(eye: dict, native: dict) -> tuple[float, float]:
    assert eye["motor_authority_pose_sync_verified"] is True
    assert eye["motor_authority_before_after_stable"] is True
    assert eye["sensor_pose_sync_version"] == "original_body_authority_settled_v042"
    pose = eye["eye_pose"]
    assert pose["optical_pose_version"] == "original_articulated_head_eye_036_v1"
    p = native["run"]["avatar_position"]
    actual = math.hypot(float(pose["x"])-float(p["x"])*.25,
                        float(pose["z"])-float(p["y"])*.25)
    predicted_yaw = -math.pi/2-math.radians(
        float(native["run"]["avatar_orientation"]["yaw"]))
    difference = abs(math.atan2(math.sin(float(pose["yaw"])-predicted_yaw),
                                math.cos(float(pose["yaw"])-predicted_yaw)))
    assert actual < .04 and difference < .06, "Original body and camera not aligned"
    return actual, difference

def wait_for_capture_slot(expected_native: dict, expected_action_id: int) -> None:
    """Honor the ORIGINAL ingestion service's four-minute image interval.

    During the bounded wait, keep validating original neural motor authority.
    Abort if Aurora independently moves again: never misattribute an image.
    No synthetic frame, forced movement, background task, or rate-limit bypass.
    """
    deadline = time.monotonic() + 360
    while time.monotonic() < deadline:
        current = body()
        if action_id(current) != expected_action_id or not same_authority_pose(
                expected_native, current):
            raise RuntimeError("Original motor state changed while awaiting genuine-eye capture slot")
        status = request(INGEST + "/status")
        assert status.get("original_run_id") == RUN
        last = status.get("last_capture")
        age = (datetime.now(timezone.utc) - parse_time(last)).total_seconds() if last else 1000
        if age >= 260:  # 240s service limit plus 20s safety margin
            return
        time.sleep(min(12.0, max(1.0, 260.0 - age)))
    raise RuntimeError("No safe original-eye capture slot within bounded verification window")


def original_eye_capture(expected_native: dict) -> dict:
    """Existing original sensor/ingestion endpoints; no motor mutation."""
    before = request(INGEST + "/status")
    assert before["original_run_id"] == RUN
    result = request(INGEST + "/capture", post=True, timeout=170)
    after = request(INGEST + "/status")
    assert after["original_run_id"] == RUN
    if result["status"] != "provisional_original_eye_saved":
        raise RuntimeError("No new genuine eye observation: " + str(result["status"]))
    assert int(result["observation_id"]) > 0
    assert after["observations"] == before["observations"] + 1
    assert after["original_memories_modified"] is False
    assert after["original_motor_state_modified"] is False
    assert after["recognition_model_promoted"] is False
    assert result["original_neural_weights_changed"] is False
    optical = request(SENSOR, timeout=130)
    assert optical["run_id"] == RUN
    assert result["checksum"] == optical["rgb_jpeg_sha256"]
    raw = base64.b64decode(optical["rgb_jpeg_b64"], validate=True)
    assert hashlib.sha256(raw).hexdigest() == result["checksum"]
    patch = optical["rgb48_patch_rgb"]
    assert isinstance(patch, list) and len(patch) == 48
    assert all(isinstance(v, (float, int)) and math.isfinite(v)
               and 0 <= v <= 1 for v in patch)
    offset, angle = validate_eye_pose(optical, expected_native)
    stamp = parse_time(optical["captured_at"])
    return {
        "id": int(result["observation_id"]),
        "capture_time": stamp,
        "patch": patch,
        "checksum": optical["rgb_jpeg_sha256"],
        "position_error_m": offset,
        "yaw_error_rad": angle,
        "scene_hash": optical["scene_state_digest"],
        # Keep the 3-D optical camera pose local to this one-shot run. Only
        # derived kinematic measurements, never private RGB arrays, are logged.
        "eye_pose": optical["eye_pose"]
    }

def visual_scene_diversity(patch: list[float]) -> dict:
    """Report label-free information content of a *real* original eye view.

    No oracle object names. A low-diversity wall view remains an authentic
    memory but must not be mistaken for rich object-learning supervision.
    """
    assert len(patch) == 48
    avg = sum(patch) / len(patch)
    variance = sum((v - avg) ** 2 for v in patch) / len(patch)
    colors = {
        tuple(round(float(patch[i + k]), 2) for k in range(3))
        for i in range(0, 48, 3)
    }
    return {
        "rgb_patch_variance": round(variance, 9),
        "unique_rounded_rgb_cells": len(colors),
        "information_heuristic_only_not_semantics": True,
    }


def public_evidence(eye: dict) -> dict:
    return {
        "id": eye["id"],
        "capture_utc": eye["capture_time"].isoformat(),
        "jpeg_checksum_prefix": eye["checksum"][:12],
        "pose_offset_m": round(eye["position_error_m"], 5),
        "yaw_offset_rad": round(eye["yaw_error_rad"], 5)
    }

def report(payload: dict) -> None:
    OUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print("AURORA_043", json.dumps(payload, sort_keys=True), flush=True)

def main() -> None:
    evidence = {
        "experiment": "046", "original_run": RUN,
        "one_shot_event_window": True,
        "background_schedule_created": False,
        "synthetic_or_viewer_motor_commands": 0,
        "original_neural_weights_modified": False,
        "original_autobiography_modified": False,
        "original_language_model_modified": False,
        "external_pretrained_llm_used": False,
        "raw_rgb_or_jpeg_uploaded_to_ci_artifact": False,
        "no_model_promoted": True,
        "status": "not_yet_a_qualifying_native_prepost_pair"
    }
    report(evidence)
    start_body = body()
    start_motor_id = action_id(start_body)
    print("AURORA_043 baseline_action_id", start_motor_id, flush=True)

    # The first image is committed to the original sensory record BEFORE the
    # next native motor action. Its 48-D signature stays private in memory.
    wait_for_capture_slot(start_body, start_motor_id)
    before_eye = original_eye_capture(start_body)
    shortly_after = body()
    if action_id(shortly_after) != start_motor_id or not same_authority_pose(
            start_body, shortly_after):
        raise RuntimeError("Original Aurora acted while pre-action image was being captured")
    evidence["pre_action_eye"] = public_evidence(before_eye)
    evidence["motor_goal_at_pre_action_eye"] = start_motor_id
    evidence["status"] = "pre_action_eye_frozen_awaiting_one_native_action"
    evidence["post_capture_cooldown_checked_against_live_ingestion"] = True
    report(evidence)

    # ONE bounded observation window (not a scheduled repeating task).
    # Never ask Aurora to move. Just witness her original spontaneous action.
    deadline = time.monotonic() + 720
    selected = None
    while time.monotonic() < deadline:
        state = body()
        new = [a for a in state.get("latest_motor_actions", [])
               if int(a["id"]) > start_motor_id]
        if len(new) > 1 or (new and int(new[0]["id"]) != start_motor_id + 1):
            raise RuntimeError("Multiple/interleaved motor actions: not isolated")
        if len(new) == 1:
            selected = new[0]
            break
        time.sleep(15)
    if selected is None:
        raise RuntimeError("No original native action within one-shot window")
    # Every new original action counts for isolation, including an
    # unsuccessful reach attempt. Reject that attempt with explicit provenance
    # rather than silently treating it as a successful neural movement.
    if selected.get("executed") not in (True, "true"):
        raise RuntimeError(
            "Intervening original motor action did not execute: "
            f"id={selected.get('id')} kind={selected.get('kind')}; "
            "not a valid completed movement-to-eye training pair")
    if selected.get("neural_origin_verified") is not True or (
       selected.get("controller_version") != "neural_body_gate_v2"
       or str(selected.get("neural_channels")) != "128"):
        raise RuntimeError(
            "Intervening original action has unverified 128-channel native origin: "
            f"id={selected.get('id')} kind={selected.get('kind')}")
    if parse_time(selected["created_at"]) <= before_eye["capture_time"]:
        raise RuntimeError("Native action did not occur strictly after frozen eye image")
    evidence["original_native_action"] = {
        "id": int(selected["id"]),
        "kind": str(selected.get("kind")),
        "original_neural_cycle_id": int(selected["neural_cycle_id"]),
        "original_motor_goal_id": int(selected["original_motor_goal_id"]),
        "created_at": selected["created_at"],
        "verified_native_128_channel_origin": True
    }
    evidence["status"] = "one_original_action_observed_post_image_not_yet_verified"
    report(evidence)

    # The sensor itself rejects movement occurring during exposure.
    post_authority = body()
    assert action_id(post_authority) == int(selected["id"])
    wait_for_capture_slot(post_authority, int(selected["id"]))
    post_eye = original_eye_capture(post_authority)
    final_body = body()
    assert action_id(final_body) == int(selected["id"])
    assert same_authority_pose(post_authority, final_body)
    assert post_eye["capture_time"] >= parse_time(selected["created_at"])
    mse = sum((a-b)**2 for a, b in zip(
        post_eye["patch"], before_eye["patch"])) / 48
    evidence["post_action_eye"] = public_evidence(post_eye)
    # The 042 pose attestation prevents confusing transient spectator
    # interpolation with the original avatar's completed neural action.
    p0, p1 = before_eye["eye_pose"], post_eye["eye_pose"]
    optical_translation = math.sqrt(sum(
        (float(p1[k]) - float(p0[k]))**2
        for k in ("eye_x", "eye_y", "eye_z")))
    f0 = [float(p0[k]) for k in ("forward_x", "forward_y", "forward_z")]
    f1 = [float(p1[k]) for k in ("forward_x", "forward_y", "forward_z")]
    cos_angle = sum(a*b for a, b in zip(f0, f1)) / (
        math.hypot(*f0) * math.hypot(*f1))
    optical_rotation = math.acos(max(-1.0, min(1.0, cos_angle)))
    b0 = start_body["run"]["avatar_orientation"]["yaw"]
    b1 = final_body["run"]["avatar_orientation"]["yaw"]
    native_yaw_change = math.atan2(
        math.sin(math.radians(float(b1)-float(b0))),
        math.cos(math.radians(float(b1)-float(b0))))
    evidence["observed_optical_motion"] = {
        "camera_translation_m": round(optical_translation, 7),
        "forward_direction_change_radians": round(optical_rotation, 7),
        "head_pitch_change_radians": round(
            float(p1["head_pitch"]) - float(p0["head_pitch"]), 7),
        "native_body_yaw_delta_radians": round(native_yaw_change, 7),
        "movement_directly_measured_not_predicted": True
    }
    # A scene STATE digest may change during animation even with no object
    # displacement. Do NOT mislabel a changed digest as an object-layout move.
    evidence["scene_state_digest_changed"] = (
        post_eye["scene_hash"] != before_eye["scene_hash"])
    evidence["scene_digest_change_proves_object_layout_changed"] = False
    evidence["view_information"] = {
        "before": visual_scene_diversity(before_eye["patch"]),
        "after": visual_scene_diversity(post_eye["patch"])
    }
    evidence["before_after_rgb48_change_mse"] = round(mse, 10)
    evidence["unchanged_image_prediction_error_mse"] = round(mse, 10)
    evidence["qualifying_original_native_single_action_pair"] = True
    evidence["native_future_visual_prediction_proven"] = False
    evidence["status"] = "one_genuine_synchronized_original_native_action_eye_pair"
    evidence["next_scientific_gate"] = (
        "Collect >=5 distinct valid pre/post action pairs. Train only a shadow "
        "predictor frozen before new actions and compare on unseen holdouts.")
    report(evidence)

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        existing = {}
        if OUT.exists():
            try:
                existing = json.loads(OUT.read_text())
            except (ValueError, OSError):
                pass
        existing["status"] = "single_action_pair_not_proven"
        existing["error_type"] = type(exc).__name__
        existing["error_summary"] = str(exc)[:220]
        report(existing)
        raise
