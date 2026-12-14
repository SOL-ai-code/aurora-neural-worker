"""Aurora Experiment 022 neural dialogue inference adapter.

This is the same Aurora project with an added trainable conversational module.
Answers are generated token by token by a neural recurrent attention decoder;
there are no stored answer templates in the live request path.
"""
import hashlib
import io
from pathlib import Path

import torch

from model import dialogue_022 as d


class DialogueInference022:
    def __init__(self, checkpoint):
        self._load(Path(checkpoint).read_bytes())

    @classmethod
    def from_bytes(cls, data):
        if not isinstance(data,bytes) or len(data)<1000 or len(data)>5_000_000:
            raise ValueError("Unexpected dialogue checkpoint size")
        model=cls.__new__(cls)
        model._load(data)
        return model

    def _load(self,data):
        payload=torch.load(io.BytesIO(data),map_location="cpu",weights_only=True)
        if payload.get("experiment")!="022" or payload.get("vocabulary")!=d.VOC or payload.get("production_approved") is not True:
            raise ValueError("Experiment 022 vocabulary/checkpoint mismatch")
        self.model=d.Dialogue022()
        self.model.load_state_dict(payload["model"],strict=True)
        self.model.eval()
        self.checkpoint_sha256=hashlib.sha256(data).hexdigest()
        self.version="experiment-022"

    def answer(self,question,context):
        clean_question=str(question).strip()[:900]
        if not clean_question:
            return {"answer":"","supported":False,"model":self.version}

        # Unknown words are not grounded in 022's tiny closed vocabulary.
        # Do not generate unrelated fluent text and mark it as supported.
        unseen=sorted(set(t for t in d.tokenize(clean_question)
                          if t.isalpha() and t not in d.W2I))
        if unseen:
            return {"answer":"I haven't learned that question yet.",
                    "supported":False,"model":self.version,
                    "reason":"unrecognized_question_vocabulary",
                    "unrecognized_words":unseen[:6]}

        turns=[]
        for turn in context[-8:]:
            if not isinstance(turn,dict):continue
            role="aurora" if turn.get("role")=="aurora" else "user"
            text=str(turn.get("body",""))[:500]
            turns.append({"role":role,"body":text})

        # Personal facts require actual user-provided context, not an invented
        # biography, another visitor's memory, or Aurora's name in its place.
        q=" ".join(d.tokenize(clean_question))
        personal={" ".join(d.tokenize(x))
                  for slot in d.SLOTS.values()
                  for x in slot["queries"]+slot["blind"]}
        if q in personal and not any(t["role"]=="user" for t in turns):
            return {"answer":"I don't have that information in this conversation.",
                    "supported":False,"model":self.version,
                    "reason":"missing_user_grounding"}

        inp=d.encode_prompt(turns,clean_question)
        with torch.no_grad():
            tokens,probs=self.model.generate(inp)
        generated=d.decode_tokens(tokens[0].cpu().numpy()).strip()
        mean_prob=float(probs[0].mean().item())
        # Confidence is an uncalibrated generation metric, not correctness.
        return {"answer":generated,"supported":bool(generated),
                "confidence":round(mean_prob,4),
                "confidence_note":"uncalibrated token likelihood",
                "model":self.version,"context_turns":len(turns),
                "training_scope":"synthetic multi-turn dialogue research"}
