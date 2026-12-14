"""Aurora Experiment 023: genuine neural learning from raster images.

Unlike the compressed synthetic scene-code exercises in Experiments 017–021,
this branch trains a CNN on 96x96 RGB PIL images that resemble simple data
charts. Questions are natural-language tokens, not task IDs at inference.
The image (not source numbers) is the visual model's only source of facts.

Closed-world graph reading is not proof of general real-photo understanding.
"""
from __future__ import annotations

import random
import re
from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn
from torch.nn import functional as F

SIZE=96
COLORS={"red":(212,65,68),"blue":(60,109,213),"green":(53,163,104)}
ORDER=("red","blue","green")
TASKS={
  "highest":{
   "train":["which colored bar is tallest ?","which bar has the greatest height ?",
            "which reading is highest ?"],
   "blind":["identify the color of the bar with the largest reading ?"]},
  "lowest":{
   "train":["which colored bar is shortest ?","which bar has the smallest height ?",
            "which reading is lowest ?"],
   "blind":["identify the color of the bar with the smallest reading ?"]},
  "red_value":{
   "train":["how tall is the red bar ?","what value does the red bar show ?",
            "how many units high is red ?"],
   "blind":["what is the height represented by red ?"]},
  "blue_value":{
   "train":["how tall is the blue bar ?","what value does the blue bar show ?",
            "how many units high is blue ?"],
   "blind":["what is the height represented by blue ?"]},
  "comparison":{
   "train":["is the blue bar higher than the green bar ?",
            "does blue have more units than green ?",
            "is blue taller than green ?"],
   "blind":["does the blue reading exceed the green reading ?"]},
  "difference":{
   "train":["how many more units does blue show than red ?",
            "find the blue value minus the red value ?",
            "what is the difference blue minus red ?"],
   "blind":["subtract the red bar height from the blue bar height ?"]},
  "fraction":{
   "train":["what fraction of bars have readings above five ?",
            "what share of the bars is taller than five units ?",
            "how many of the three bars are greater than five ?"],
   "blind":["what portion of the three bars exceeds five units ?"]},
}
TASK_NAMES=list(TASKS)
ANSWERS=list(ORDER)+["yes","no"]+[str(i) for i in range(-8,10)]+[f"{i}/3" for i in range(4)]
A2I={w:i for i,w in enumerate(ANSWERS)}
TKN=re.compile(r"[a-z]+|[0-9]+|[?]",re.I)
VOC=["<pad>","<unk>"]+sorted({t for task in TASKS.values() for q in task["train"]+task["blind"] for t in TKN.findall(q.lower())})
W2I={w:i for i,w in enumerate(VOC)}
QMAX=19

def encode_questions(texts):
    return torch.tensor([
        ([W2I.get(token,1) for token in TKN.findall(s.lower())[:QMAX]]
         +[0]*QMAX)[:QMAX] for s in texts],dtype=torch.long)

def render_bars(heights,seed):
    """Draw actual RGB pixels; no labels/latent hints passed to the CNN."""
    rng=random.Random(seed)
    image=Image.new("RGB",(SIZE,SIZE),(248,250,251))
    draw=ImageDraw.Draw(image)
    for y in range(14,79,8):
        gray=230+rng.randrange(0,11)
        draw.line((10,y,89,y),fill=(gray,gray,gray),width=1)
    draw.line((10,82,89,82),fill=(45,51,64),width=2)
    xs=(18,43,68)
    for i,color in enumerate(ORDER):
        h=int(heights[i])
        base=COLORS[color]
        jitter=rng.randrange(-7,8)
        rgb=tuple(max(0,min(255,v+jitter)) for v in base)
        # Each unit corresponds to 7 pixels. A number cannot be read from
        # metadata: the model sees a solid bar and must infer its height.
        top=82-7*h
        draw.rectangle((xs[i],top,xs[i]+16,81),fill=rgb,
                       outline=tuple(max(0,v-34) for v in rgb))
    return np.asarray(image,dtype=np.uint8).copy()

def label(heights,task):
    r,b,g=map(int,heights)
    if task=="highest":return ORDER[max(range(3),key=lambda i:heights[i])]
    if task=="lowest":return ORDER[min(range(3),key=lambda i:heights[i])]
    if task=="red_value":return str(r)
    if task=="blue_value":return str(b)
    if task=="comparison":return "yes" if b>g else "no"
    if task=="difference":return str(b-r)
    if task=="fraction":return str(sum(v>5 for v in heights))+"/3"
    raise KeyError(task)

def chart_samples(seed,n):
    rng=random.Random(seed)
    heights=[]
    images=[]
    for i in range(n):
        vals=rng.sample(range(1,10),3)
        heights.append(vals)
        images.append(render_bars(vals,seed+i*11+829))
    return np.stack(images),np.asarray(heights,dtype=np.int64)

class VisualQuestion023(nn.Module):
    """Trainable pixel -> scene representation fused with learned text meaning."""
    def __init__(self):
        super().__init__()
        self.pixels=nn.Sequential(
            nn.Conv2d(3,20,5,stride=2,padding=2),nn.BatchNorm2d(20),nn.GELU(),
            nn.Conv2d(20,32,3,stride=2,padding=1),nn.BatchNorm2d(32),nn.GELU(),
            nn.Conv2d(32,48,3,stride=2,padding=1),nn.BatchNorm2d(48),nn.GELU(),
            nn.Conv2d(48,64,3,stride=2,padding=1),nn.BatchNorm2d(64),nn.GELU(),
            nn.Flatten(),
            nn.Linear(64*6*6,160),nn.GELU(),nn.LayerNorm(160)
        )
        self.embedding=nn.Embedding(len(VOC),48,padding_idx=0)
        self.query=nn.GRU(48,80,batch_first=True)
        self.fuse=nn.Sequential(
            nn.Linear(240,160),nn.GELU(),nn.LayerNorm(160),
            nn.Linear(160,len(ANSWERS)))
    def forward(self,pixels,questions):
        x=self.pixels(pixels.float()/255.0)
        lengths=questions.ne(0).sum(dim=1).clamp(min=1).cpu()
        packed=nn.utils.rnn.pack_padded_sequence(
            self.embedding(questions),lengths,batch_first=True,enforce_sorted=False)
        _,h=self.query(packed)
        return self.fuse(torch.cat((x,h[-1]),dim=1))

def pixel_tensor(images):
    return torch.from_numpy(np.moveaxis(np.asarray(images),-1,1).copy())

def percent_from_bars(heights):
    """Reference for a later Grade 6 fraction/percent curriculum."""
    return round(100*sum(v>5 for v in heights)/3,2)
