"""Aurora Experiment 024-B: words should *evoke mental visual images*.

Train a compact text encoder from SCRATCH to approximate the first 48 entries
of Aurora's frozen 017 neural action-image code. That makes spoken experience
available in the same representation as visual experience.

Training captions come from the simulator solely to supervise pairing.
At inference: text -> learned neural embedding -> visual-memory comparison.
No other model or external language weights are imported.
"""
from __future__ import annotations
import re
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import base_015 as original

TRAIN_PHRASES={
  "take":["{actor} takes the {object} .",
          "the {object} was taken by {actor} .",
          "{actor} picked up the {object} ."],
  "ask":["{actor} asks {recipient} about the {object} .",
         "{recipient} is asked about the {object} by {actor} .",
         "{actor} asked {recipient} for the {object} ."],
  "move":["{actor} moves to the {place} .",
          "the {place} is where {actor} moved .",
          "{actor} goes to the {place} ."],
}
BLIND_PHRASES={
  "take":["the {object} {actor} picked up ."],
  "ask":["about the {object} {actor} asks {recipient} ."],
  "move":["{actor} moved to the {place} ."],
}
TOK=re.compile(r"[a-z]+|[?.!]",re.I)
SPECIAL=["<pad>","<unk>"]
VOC=SPECIAL+sorted({token for phrases in [TRAIN_PHRASES,BLIND_PHRASES]
  for variants in phrases.values() for phrase in variants
  for token in TOK.findall(phrase)}|set(original.P+original.ITEM+original.LOC))
W2I={x:i for i,x in enumerate(VOC)}
MAXLEN=16

def caption(event,variant=0,blind=False):
    verb,actor,arg,recipient=[int(v) for v in event]
    kind=["take","ask","move"][verb]
    texts=(BLIND_PHRASES if blind else TRAIN_PHRASES)[kind]
    template=texts[variant%len(texts)]
    return template.format(
      actor=original.P[actor],
      recipient=original.P[recipient] if recipient!=3 else "none",
      object=original.ITEM[arg] if verb in (0,1) else "none",
      place=original.LOC[arg] if verb==2 else "none")

def encode_text(sentences):
    arr=[]
    for sentence in sentences:
        tokens=TOK.findall(sentence.lower())[:MAXLEN]
        ids=[W2I.get(token,1) for token in tokens]
        ids=ids+[0]*(MAXLEN-len(ids))
        arr.append(ids)
    return torch.tensor(arr,dtype=torch.long)

class VisualImagination024(nn.Module):
    """24k-ish trainable weights; maps words to original Aurora visual latent space."""
    def __init__(self):
        super().__init__()
        self.word=nn.Embedding(len(VOC),20,padding_idx=0)
        self.reader=nn.GRU(20,40,bidirectional=True,batch_first=True)
        self.mental_sketch=nn.Linear(80,48)

    def forward(self,text):
        length=text.ne(0).sum(-1).clamp(min=1).cpu()
        packed=nn.utils.rnn.pack_padded_sequence(
            self.word(text),length,batch_first=True,enforce_sorted=False)
        _,h=self.reader(packed)
        thought=torch.cat((h[-2],h[-1]),dim=-1)
        return self.mental_sketch(thought)

def similarity(a,b):
    return (F.normalize(a,dim=-1)*F.normalize(b,dim=-1)).sum(-1)

def parameter_count(model):
    return sum(t.numel() for t in model.parameters() if t.requires_grad)
