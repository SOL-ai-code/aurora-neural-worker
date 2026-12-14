"""Experiment 030 - train tiny Aurora-specific vision network on real 3D pixels.

No pretrained network or external LLM. During training only an integer
correspondence key identifies different views of the same original room
object. Names/colors/shapes are never supplied to the network.
Held-out angles were not seen in training. This is a LAB checkpoint: do not
merge with her original autobiographical memory or 025-C feature basis.
"""
from __future__ import annotations
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

BASE=Path("visual-lab-030")
DATA=BASE/"data"
SEED=30030

class AuroraVisual030(nn.Module):
    def __init__(self, classes:int):
        super().__init__()
        self.features=nn.Sequential(
            nn.Conv2d(3,16,5,stride=2,padding=2),nn.GELU(),
            nn.Conv2d(16,24,3,stride=2,padding=1),nn.GELU(),
            nn.Conv2d(24,32,3,stride=2,padding=1),nn.GELU(),
            nn.Conv2d(32,40,3,stride=2,padding=1),nn.GELU(),
            nn.AdaptiveAvgPool2d((4,4)),nn.Flatten(),
            nn.Linear(640,48),nn.GELU())
        self.out=nn.Linear(48,classes)

    def forward(self,x):
        emb=self.features(x)
        return self.out(emb),nn.functional.normalize(emb,dim=-1)

def read_batch(rows):
    tensors=[]
    for rec in rows:
        with Image.open(DATA/rec["filename"]) as im:
            x=np.asarray(im.convert("RGB"),dtype=np.float32)/255.
            tensors.append(x.transpose(2,0,1))
    return torch.from_numpy(np.stack(tensors)),torch.tensor(
        [r["teacher_id"] for r in rows],dtype=torch.long)

def augment(x,epoch):
    # Genuine RGB images only; augmentation does not supply object identities
    # and does not fabricate training scenes or replace source pixels.
    if epoch%2:
        x=torch.flip(x,[-1])
    # Change the portion of nearby floor/background while preserving the
    # central optical object. Reflection padding prevents black-edge shortcuts.
    padded=nn.functional.pad(x,(7,7,7,7),mode="reflect")
    crops=[]
    for i in range(len(x)):
        dx=random.randint(1,13)
        dy=random.randint(1,13)
        crops.append(padded[i,:,dy:dy+96,dx:dx+96])
    x=torch.stack(crops)
    gain=.90+.20*torch.rand((len(x),1,1,1))
    x=(x*gain+torch.randn_like(x)*.008).clamp(0,1)
    return x

def paired_view_contrastive(emb,labels,temperature=.22):
    # Only same-source pairing is supervision; NO textual color, shape,
    # block names, world coordinates, or pixel masks.
    similar=emb@emb.T/temperature
    n=len(labels)
    ident=torch.eye(n,dtype=torch.bool)
    positives=(labels[:,None]==labels[None,:])&(~ident)
    valid=positives.sum(dim=1)>0
    if not bool(valid.any()):
        return emb.new_tensor(0.)
    similar=similar.masked_fill(ident,-1e5)
    logp=similar-torch.logsumexp(similar,dim=1,keepdim=True)
    pos=logp.masked_fill(~positives,0).sum(dim=1)/positives.sum(dim=1).clamp(min=1)
    return -pos[valid].mean()

def stats(pred,correct,classes):
    return {"top1":round(float((pred==correct).float().mean()),4),
      "correct":int((pred==correct).sum()),"total":int(len(correct)),
      "chance":round(1/classes,4)}

def train():
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    torch.set_num_threads(2)
    manifest=json.loads((BASE/"manifest.json").read_text())
    if manifest.get("run_id")!="bd873088-c812-4392-9098-ba608f3a338a":
        raise RuntimeError("Incorrect Aurora run in training dataset")
    rows=manifest["records"]
    tr=[r for r in rows if r["split"]=="train"]
    te=[r for r in rows if r["split"]=="test"]
    moved=[r for r in rows if r["split"]=="relocation"]
    labels=sorted(set(r["teacher_id"] for r in rows))
    if labels!=list(range(len(labels))) or len(labels)<4:
        raise RuntimeError("Original world observation set too small")
    if len(tr)<len(labels)*4 or len(te)<len(labels)*2:
        raise RuntimeError("Missing held-out view pairs")
    train_x,train_y=read_batch(tr);test_x,test_y=read_batch(te)
    moved_x,moved_y=read_batch(moved) if moved else (None,None)
    classes=len(labels)
    net=AuroraVisual030(classes)
    params=sum(x.numel() for x in net.parameters() if x.requires_grad)
    opt=torch.optim.AdamW(net.parameters(),lr=.0025,weight_decay=.0002)

    # Initial untrained weights provide an honest control baseline.
    net.eval()
    with torch.no_grad():
        raw_pred=net(test_x)[0].argmax(dim=1)
    initial=stats(raw_pred,test_y,classes)

    net.train()
    losses=[]
    for epoch in range(100):
        perm=torch.randperm(len(train_y))
        epoch_loss=0.
        for start in range(0,len(perm),24):
            batch=perm[start:start+24]
            opt.zero_grad(set_to_none=True)
            x=augment(train_x[batch],epoch)
            logits,feature=net(x)
            # Encourage identical blocks to form nearby mental-image codes
            # across real changing camera angles. The teacher correspondence
            # is not an English concept or a hard-coded visual feature.
            identity_loss=nn.functional.cross_entropy(logits,train_y[batch])
            consistency_loss=paired_view_contrastive(feature,train_y[batch])
            loss=identity_loss+.30*consistency_loss
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.0)
            opt.step()
            epoch_loss+=float(loss)*len(batch)
        losses.append(round(epoch_loss/len(train_y),5))
        if epoch in (0,19,39,59,79,99):
            print("EPOCH",epoch+1,"loss",losses[-1],flush=True)
    net.eval()
    with torch.inference_mode():
        train_logits,train_embeddings=net(train_x)
        test_logits,test_embeddings=net(test_x)
        if moved:
            moved_logits,moved_embeddings=net(moved_x)
    training=stats(train_logits.argmax(dim=1),train_y,classes)
    heldout=stats(test_logits.argmax(dim=1),test_y,classes)
    # New camera angles of the same object (NOT generalization to new objects).
    # Cosine retrieval is assessed separately from the class-prediction head.
    similarity=test_embeddings@train_embeddings.T
    indices=similarity.argmax(dim=-1)
    retrieval=stats(train_y[indices],test_y,classes)
    # Simple pixel NN baseline: controls whether neural model provides
    # more than matching the entire foreground/background image.
    pixel_train=train_x.flatten(1)
    pixel_test=test_x.flatten(1)
    raw_dist=torch.cdist(pixel_test,pixel_train)
    pixel=stats(train_y[raw_dist.argmin(dim=1)],test_y,classes)
    if moved:
        relocated=stats(moved_logits.argmax(dim=1),moved_y,classes)
        relocated_retrieval=stats(
            train_y[(moved_embeddings@train_embeddings.T).argmax(dim=1)],
            moved_y,classes)
        moved_pixel=stats(
            train_y[torch.cdist(moved_x.flatten(1),pixel_train).argmin(dim=1)],
            moved_y,classes)
    else:
        relocated=relocated_retrieval=moved_pixel=None
    results={
      "experiment":"030",
      "run_id":manifest["run_id"],
      "scope":"real original-room 3D block viewpoints, laboratory study",
      "neural_input":"rendered RGB pixels only",
      "learning_rule":"multi-view instance contrastive plus classification, no pretrained weights",
      "optical_attention":"fixed image-center crop and random translational nuisance augmentation",
      "cross_view_correspondence_supervision":"integer source-instance pairing",
      "image_object_labels_used_as_neural_input":False,
      "pretrained_network_or_LLM":False,
      "parameters":params,
      "embedding_dimensions":48,
      "training_samples":len(tr),"heldout_samples":len(te),
      "unique_original_objects":classes,
      "initial_random_head":initial,
      "train":training,
      "heldout_unseen_angles":heldout,
      "heldout_cosine_retrieval":retrieval,
      "raw_pixel_nearest_neighbor_baseline":pixel,
      "relocated_unseen_scene_position":relocated,
      "relocated_visual_retrieval":relocated_retrieval,
      "relocated_pixel_baseline":moved_pixel,
      "counterfactual_relocation_is_not_autobiographical_memory":True,
      "loss_start":losses[0],"loss_end":losses[-1],
      "original_memory_modified":False,
      "original_neural_weights_modified":False,
      "deployment_to_live_neural_brain":False,
      "autobiographical_eye_frame_included_in_training":False,
      "limitations":[
        "Trained/tested on counterfactual laboratory viewpoints, not autonomous 3D experiences.",
        "Held-out angles of seen objects do not establish generalization to new objects or environments.",
        "Classification head trained on instance correspondence, not language or learned semantic object names.",
        "Relocation challenge changes only a temporary rendered object mesh, not Aurora's real world or memories.",
        "Same visual-object identities across splits; unknown objects and occlusion not yet evaluated.",
        "Must validate neural memory consolidation and safe original-brain integration separately."
      ],
      "pass_visual_viewpoint_baseline":bool(
        heldout["top1"]>=max(initial["top1"]+.10,pixel["top1"]+.02,2/classes)),
      "pass_relocation_challenge":bool(moved and relocated["top1"]>=
        max(2/classes,moved_pixel["top1"]+.05))
    }
    BASE.mkdir(exist_ok=True)
    (BASE/"report.json").write_text(json.dumps(results,indent=2))
    torch.save({
       "experiment":"030","basis":"aurora-030-live-3d-lab-views",
       "run_id":manifest["run_id"],"model":net.state_dict(),
       "teacher_id_count":classes,
       "parameters":params,"source":"original_threejs_world",
       "pretrained":False,"autobiographical_memory_compatible":False,
       "live_brain_integration_approved":False,
       "training_loss":losses,
    },BASE/"visual_030_lab_only.pt")
    print("RESULT",json.dumps(results,sort_keys=True),flush=True)

if __name__=="__main__":
    train()
