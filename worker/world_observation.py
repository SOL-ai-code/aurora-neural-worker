"""Aurora 025-C perceives an object from her ORIGINAL persistent bedroom.
No added LLM, no second agent, no motor-action claims. Image is a simplified
pictorial view rendered from a saved object, not a webcam image."""
from __future__ import annotations
import base64, io, json, re, urllib.request
from PIL import Image, ImageDraw

ROOM_URL = ("https://ouoqxwbuitqonshvryfp.supabase.co/functions/v1/"
            "aurora-original-room-v1?action=state")
ORIGINAL_RUN = "bd873088-c812-4392-9098-ba608f3a338a"
COLORS = {"red": (231, 45, 43), "green": (39, 177, 63),
          "blue": (41, 97, 222), "yellow": (248, 214, 40)}
OBJECT_ID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I)
QUESTIONS = {"what color is the block?", "what color is the block ?"}

def find_world_object(object_id: str) -> dict:
    if not isinstance(object_id,str) or not OBJECT_ID.fullmatch(object_id):
        raise ValueError("Invalid original-world object ID")
    request=urllib.request.Request(ROOM_URL,headers={"User-Agent":"Aurora-One-Agent-World-Sense/1.0"})
    with urllib.request.urlopen(request,timeout=12) as response:
        raw=response.read(600_001)
    if len(raw)>600_000:
        raise ValueError("Original room exceeds expected memory size")
    state=json.loads(raw)
    if state.get("room_run_id")!=ORIGINAL_RUN or state.get("source")!="original_aurora_v2_world":
        raise ValueError("Original Aurora world identity mismatch")
    return next((obj for obj in state.get("objects",[]) if obj.get("id")==object_id),None)

def render_visual_object(obj: dict) -> str:
    if not isinstance(obj,dict) or obj.get("kind")!="block":
        raise ValueError("This visual lesson currently supports blocks only")
    color=(obj.get("properties") or {}).get("color")
    shape=(obj.get("properties") or {}).get("shape")
    if color not in COLORS or shape not in ("cube","rectangular_prism"):
        raise ValueError("This block has not yet been validated for Aurora 025-C")
    im=Image.new("RGB",(320,224),(247,244,231))
    d=ImageDraw.Draw(im)
    d.rectangle((0,174,319,223),fill=(222,216,204))
    d.ellipse((56,35,99,79),fill=(38,40,45))
    d.rounded_rectangle((58,76,96,164),radius=8,fill=(38,40,45))
    d.line([(66,145),(53,195)],fill=(38,40,45),width=9)
    d.line([(86,145),(108,195)],fill=(38,40,45),width=9)
    d.line([(60,95),(30,132)],fill=(38,40,45),width=9)
    d.line([(93,95),(131,128)],fill=(38,40,45),width=9)
    d.rounded_rectangle((165,102,247,172),radius=5,
                        fill=COLORS[color],outline=(34,36,43),width=4)
    d.polygon([(165,102),(188,84),(267,84),(247,102)],
              fill=tuple(min(255,v+18) for v in COLORS[color]),
              outline=(34,36,43))
    buf=io.BytesIO();im.save(buf,format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")

def observe_original_object(aurora,object_id: str,question: str) -> dict:
    if not isinstance(question,str) or question.lower().strip() not in QUESTIONS:
        return {"supported":False,"answer":"I have not learned that kind of room question yet.",
                "model":"aurora-025c","original_world_run_id":ORIGINAL_RUN}
    obj=find_world_object(object_id)
    if obj is None:
        raise ValueError("Object not found in Aurora original room")
    picture=render_visual_object(obj)
    result=aurora.observe_visual(picture,question)
    result.update({"original_world_run_id":ORIGINAL_RUN,
                   "original_world_object_id":object_id,
                   "observation_provenance":"server-rendered_saved_original_room_object",
                   "not_an_aurora_motor_action":True,
                   "original_room_active":False})
    return result
