"""Aurora's trained 025-C visual memories, attached to the SAME Aurora worker.

No pretrained LLM. Only the exact validated 025-C weights may load.
017 and 025-C have different 16x96 feature bases; crossing those streams
is explicitly forbidden. Supabase owns permanent storage and visitor
continuity. This neural worker does not access the database.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import io
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError

from model import lesson_net_025 as neural

TRAINED_SHA256="d35d79b544727efac54ec1a713a767788a52bf5c67b6be00b82a966ddd35a304"
BASIS="aurora-025c-visual-lessons"
MEMORY_SHAPE=[16,96]
MAX_IMAGE_BYTES=2_000_000
MAX_IMAGE_PIXELS=2_200_000
UNDERSTOOD={"what","which","color","colours","colors","object","is",
            "are","there","the","a","of","does","do","how","many","aurora",
            "holding","hold","left","right","near","on","top","under",
            "ball","balls","cup","cups","book","books","apple","banana",
            "block","blocks","green","blue","red","yellow","car","hat",
            "count","number","see","sees","wearing","look","looking",
            "side","more","than","at","in","scene","first","second",
            "big","small","where","what's"}

class VisualMemory025:
    """One named subnetwork of one Aurora, not a new agent or memory."""
    def __init__(self, checkpoint):
        data=Path(checkpoint).read_bytes()
        digest=hashlib.sha256(data).hexdigest()
        if digest!=TRAINED_SHA256:
            raise ValueError("Unapproved 025-C checkpoint; expected original trained checksum")
        state=torch.load(io.BytesIO(data),map_location="cpu",weights_only=True)
        if (state.get("experiment")!="025c" or
            state.get("external_pretrained_LLM_used") is not False or
            state.get("visual_feature_basis_compatible_with_017") is not False or
            state.get("mental_image_shape")!=MEMORY_SHAPE or
            state.get("trainable_parameters")!=153144):
            raise ValueError("025-C neural architecture/identity mismatch")
        self.net=neural.AuroraImageLanguage025(state["vocabulary"],state["answers"])
        self.net.load_state_dict(state["model"],strict=True)
        self.net.eval()
        self.checkpoint_sha256=digest
        self.vocabulary=state["vocabulary"]
        self.answers=state["answers"]
        self.wordset=set(self.vocabulary)
        self.model_id="aurora-025c-visual-lessons"

    @staticmethod
    def _image_tensor(image_b64):
        if not isinstance(image_b64,str) or not image_b64:
            raise ValueError("Base64 image missing")
        if image_b64.startswith("data:"):
            prefix,sep,image_b64=image_b64.partition(",")
            if not sep or not prefix.startswith("data:image/"):
                raise ValueError("Expected encoded image data")
        if len(image_b64)>2_750_000:
            raise ValueError("Image exceeds 2 MB")
        try:
            raw=base64.b64decode(image_b64,validate=True)
        except (ValueError,binascii.Error) as exc:
            raise ValueError("Invalid base64 image") from exc
        if len(raw)>MAX_IMAGE_BYTES:
            raise ValueError("Image exceeds 2 MB")
        try:
            with Image.open(io.BytesIO(raw)) as im:
                if im.format not in ("PNG","JPEG","WEBP"):
                    raise ValueError("Only PNG/JPEG/WebP images")
                w,h=im.size
                if not 32<=w<=2048 or not 32<=h<=2048 or w*h>MAX_IMAGE_PIXELS:
                    raise ValueError("Image dimensions outside supported bounds")
                transformed=ImageOps.exif_transpose(im).convert("RGB")
                resized=transformed.resize((160,112),Image.Resampling.BICUBIC)
                pix=np.asarray(resized,dtype=np.uint8).copy()
        except (UnidentifiedImageError,OSError,Image.DecompressionBombError) as exc:
            raise ValueError("Unreadable image") from exc
        return torch.from_numpy(np.moveaxis(pix,2,0)[None,...].copy())

    @staticmethod
    def encode_latent(latent):
        z=np.ascontiguousarray(latent,dtype=np.float16)
        if list(z.shape)!=MEMORY_SHAPE or not np.isfinite(z).all():
            raise ValueError("Unexpected visual latent")
        return {"latent_b64":base64.b64encode(z.tobytes()).decode("ascii"),
                "shape":MEMORY_SHAPE,"codec":"float16","basis":BASIS}

    @staticmethod
    def decode_latent(record):
        if (not isinstance(record,dict) or
            record.get("basis")!=BASIS or
            record.get("shape")!=MEMORY_SHAPE or
            record.get("codec")!="float16"):
            raise ValueError("Mental image basis/shape mismatch: cannot mix 017 and 025-C")
        encoded=record.get("latent_b64")
        if not isinstance(encoded,str) or len(encoded)!=4096:
            raise ValueError("Invalid visual-memory encoded length")
        try:
            raw=base64.b64decode(encoded,validate=True)
        except (binascii.Error,ValueError) as exc:
            raise ValueError("Invalid visual-memory encoding") from exc
        if len(raw)!=3072:
            raise ValueError("025-C mental image must contain 16x96 float16 values")
        code=np.frombuffer(raw,dtype=np.float16).reshape(16,96)
        if not np.isfinite(code).all():
            raise ValueError("Nonfinite image memory")
        return torch.from_numpy(code.astype(np.float32)[None,...].copy())

    def question_supported(self,question):
        if not isinstance(question,str) or not question.strip() or len(question)>350:
            return False
        tokens=neural.words(question)
        if len(tokens)<3 or len(tokens)>neural.MAX_Q:
            return False
        unknown=sum(t not in self.wordset for t in tokens)
        if unknown/max(len(tokens),1)>.30:
            return False
        # Reject clearly unsupported story/emotion or math requests; do not
        # pretend that the image-lesson model has open-world comprehension.
        if re.search(r"\b(why|feel|think|believe|future|yesterday|algebra|opinion)\b",question.lower()):
            return False
        return True

    @torch.inference_mode()
    def _infer(self,code,question):
        if not self.question_supported(question):
            return {"model":self.model_id,"supported":False,
                    "answer":"I have not learned that kind of image question yet.",
                    "checkpoint_sha256":self.checkpoint_sha256,
                    "visual_memory_basis":BASIS}
        q=neural.encode([question],self.vocabulary)
        thought,attention=self.net.think_from_memory(code,q)
        logits=self.net.classifier(thought)
        idx=int(logits[0].argmax().item())
        predicted=self.answers[idx]
        # Neural autoregressive words are generated from the SAME retrieved
        # thought state, not from a hardcoded object/category mapping.
        previous=torch.full((1,),1,dtype=torch.long)
        state=thought
        tokens=[]
        for _ in range(12):
            state=self.net.speaker(torch.cat((self.net.word(previous),thought),dim=-1),state)
            previous=self.net.voice(state).argmax(-1)
            token=int(previous.item())
            if token==2:break
            tokens.append(token)
        spoken=neural.decode(tokens,self.vocabulary).strip()
        consistent=spoken.rstrip(".!? ").lower()==predicted.lower()
        return {"model":self.model_id,"supported":True,
                "answer":spoken if consistent else predicted,
                "predicted_class":predicted,
                "speech_consistent":consistent,
                "checkpoint_sha256":self.checkpoint_sha256,
                "visual_memory_basis":BASIS,
                "scope":"Aurora object/color/position/count/action illustrations only"}

    @torch.inference_mode()
    def observe(self,image_b64,question):
        pixels=self._image_tensor(image_b64)
        memory=self.net.image_memory(pixels)
        result=self._infer(memory,question)
        # The latent can be stored separately by Supabase under its exact
        # feature-basis tag; never write or re-interpret a 017 memory record.
        result["mental_image"]=self.encode_latent(memory[0].cpu().numpy())
        return result

    @torch.inference_mode()
    def recall(self,record,question):
        memory=self.decode_latent(record)
        return self._infer(memory,question)
