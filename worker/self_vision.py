"""Deterministic egocentric vision sensor for Aurora's one original bedroom.

This is a perception scaffold, NOT proof of self-recognition or autonomous learning.
World objects come from the original read-only state bridge. No extra AI model,
database write, or external LLM is used. Mirror images are simulated and labeled.
"""
from __future__ import annotations
import math
import json
import urllib.request

ROOM_URL = ("https://ouoqxwbuitqonshvryfp.supabase.co/functions/v1/"
            "aurora-original-room-v1?action=state")
ORIGINAL_RUN = "bd873088-c812-4392-9098-ba608f3a338a"
ROOM_SIZE = (26.0, 18.0)

def capture_room_state():
    request = urllib.request.Request(ROOM_URL, headers={"User-Agent": "Aurora-Egocentric-Sensor/1.0"})
    with urllib.request.urlopen(request, timeout=12) as reply:
        payload = reply.read(600001)
    if len(payload) > 600000:
        raise ValueError("World snapshot too large")
    state = json.loads(payload)
    if (state.get("room_run_id") != ORIGINAL_RUN or
            state.get("source") != "original_aurora_v2_world"):
        raise ValueError("Original world identity mismatch")
    return state

def self_view(state, avatar_x=5.0, avatar_y=10.0, heading=0.0,
              fov_degrees=100.0, reach=12.0):
    """Return camera-relative objects. Coordinates are provisional until linked
    to the actual motor/proprioception state; no fabricated visual recognition."""
    if not all(math.isfinite(float(v)) for v in
               (avatar_x, avatar_y, heading, fov_degrees, reach)):
        raise ValueError("Nonfinite camera parameter")
    if not (0 <= avatar_x <= 26 and 0 <= avatar_y <= 18 and
            5 <= fov_degrees <= 180 and 0 < reach <= 40):
        raise ValueError("Camera out of bounds")
    seen = []
    for obj in state.get("objects", []):
        p = obj.get("position") or {}
        try:
            x, y = float(p["x"]), float(p["y"])
        except (ValueError, TypeError, KeyError):
            continue
        dx, dy = x - avatar_x, y - avatar_y
        distance = math.hypot(dx, dy)
        angle = (math.atan2(dy, dx) - heading + math.pi) % (2 * math.pi) - math.pi
        if distance > reach or (distance > 0.001 and abs(angle) > math.radians(fov_degrees / 2)):
            continue
        seen.append({
            "object_id": obj.get("id"), "kind": obj.get("kind"),
            "distance": round(distance, 3),
            "camera_horizontal": round(angle / math.radians(fov_degrees / 2), 4),
            "color": (obj.get("properties") or {}).get("color"),
            "provenance": "saved_room_geometry_not_pixel_classification"
        })
    seen.sort(key=lambda o: o["distance"])
    return {
        "identity": "one-original-Aurora",
        "room_run_id": ORIGINAL_RUN,
        "world_tick": (state.get("run") or {}).get("tick"),
        "simulation_running": state.get("simulation_running") is True,
        "camera": {"position": [avatar_x, avatar_y],
                   "heading_radians": heading, "fov_degrees": fov_degrees,
                   "source": "provisional_viewer_coordinates_not_motor_pose"},
        "visible_objects": seen,
        "body_visible": False,
        "body_visibility_reason": "First-person camera cannot see face without mirror; limbs require body geometry",
        "mirror_self_recognition": "not_implemented",
        "neural_visual_memory_updated": False,
        "autonomous_action_executed": False,
        "note": "Geometric egocentric sensor scaffold, not neural recognition."
    }
