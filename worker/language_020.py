"""Inference-only Experiment 020 language head over persisted Aurora 017 visual codes.

The model was trained solely on a small synthetic 20-task visual world.
It does NOT learn from conversations at request time and is not open-domain.
There is no database access here; Supabase owns Aurora's persisted memories.
"""
import hashlib
import io
import re
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from model import experiment_018 as e18
from model import experiment_020 as e20


class Language020:
    def __init__(self, checkpoint_path: Path):
        self._load_blob(Path(checkpoint_path).read_bytes())

    @classmethod
    def from_bytes(cls, raw: bytes):
        """Atomically validate a downloaded candidate before swapping Aurora's model."""
        if not isinstance(raw,bytes) or len(raw) > 4_500_000 or len(raw) < 1000:
            raise ValueError("Invalid neural language checkpoint size")
        obj = cls.__new__(cls)
        obj._load_blob(raw)
        return obj

    def _load_blob(self, raw: bytes):
        # weights_only disallows arbitrary Python object deserialization.
        payload = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        if payload.get("task_count") != 20 or payload.get("vocabulary") != e18.VOC:
            raise ValueError("Aurora language checkpoint vocabulary mismatch")
        self.model = e20.VisualLanguage020()
        self.model.load_state_dict(payload["model"], strict=True)
        self.model.eval()
        self.checkpoint_sha256 = hashlib.sha256(raw).hexdigest()
        self.model_id = "experiment-021" if str(payload.get("experiment_label","")).startswith("experiment-021") else "experiment-020"
        self.version = ("Experiment 021 supervised visual-language research" if self.model_id == "experiment-021"
                        else "Experiment 020 visual-grounded neural language")
        self.question_examples = [group[0] for group in e20.TRAIN]

    def answer(self, code: np.ndarray, question: str):
        if code.shape != (16, 96) or not np.isfinite(code).all():
            raise ValueError("Expected finite 16x96 stored visual memory")
        sentence = question.strip()[:1000]
        # Only studied scenes are supported. Avoid inventing broad conversational
        # capabilities just because a closed-world intent softmax is confident.
        norm = re.findall(r"[a-z]+", sentence.lower())
        story_tokens = {"ball", "book", "ada", "ben", "cara", "who", "where", "person",
                        "asked", "asking", "ask", "request", "requested", "took",
                        "take", "picked", "moved", "move", "location", "place",
                        "last", "first", "before", "after", "end", "story", "travel",
                        "traveled", "held", "holding", "had", "at", "time", "did",
                        "was", "final", "latest", "which", "item", "object", "cause"}
        if len(norm) < 3 or not any(token in story_tokens for token in norm) or (
            not any(t in norm for t in ("ball", "book", "ada", "ben", "cara",
                                       "person", "story", "object", "item"))
        ):
            return {"answer": "I can answer questions about the scenes I have learned, but I have not learned open conversation yet.",
                    "supported": False, "confidence": None, "model": self.model_id}
        memory = torch.from_numpy(np.ascontiguousarray(code, dtype=np.float32))[None]
        inp = e20.qbatch([sentence])
        with torch.no_grad():
            logits,_ = self.model.core(memory,inp)
            class_probs=F.softmax(logits,dim=-1)
            answer_id=int(class_probs.argmax(-1)[0].item())
            class_conf=float(class_probs[0,answer_id].item())
            intent=F.softmax(self.model.classify_intent(inp),dim=-1)
            task_id=int(intent.argmax(-1)[0].item())
            task_conf=float(intent[0,task_id].item())
            _,generated=self.model.speak(memory,inp)
        answer=e18.detokenize(generated[0].cpu().numpy()).strip()
        if not answer:
            return {"answer": "I cannot form an answer from this memory yet.",
                    "supported":False, "confidence":class_conf,"model":self.model_id}
        return {"answer":answer,"supported":True,"confidence":round(class_conf,4),
                "question_type":task_id,"intent_confidence":round(task_conf,4),
                "model":self.model_id, "visual_world":"synthetic_scene_16_frame"}

    def questions(self):
        return list(self.question_examples)
