"""Aurora Experiment 032: can a SMALL learned image code retrieve UNSEEN room blocks?

Uses immutable original-Three.js 030 RGB camera frames, NOT a simulated
user chat or a pretrained LLM. No instance chosen for an evaluation fold
appears in that fold's neural-weight training. The support (one RGB view)
is stored as a provisional "visual memory" and its compact code is
retrieved for novel query angles and relocated scenes.

This is still an isolated LAB, not Aurora's live eye->brain integration.
"""
from __future__ import annotations
import json
import random
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn

sys.path.insert(0,str(Path("tests").resolve()))
from visual_030_train import AuroraVisual030,read_batch

ROOT=Path("visual-lab-030")
SEEDS=(32032,32033,32034)
EPOCHS=70
RUN="bd873088-c812-4392-9098-ba608f3a338a"

def augment(x,epoch):
    # Camera/photo perturbation without artificial supervision.
    # Train uses only real original-room pixels; augmented views
    # are not represented as Aurora's actual lived observations.
    if epoch%2:
        x=x.flip(-1)
    padded=nn.functional.pad(x,(5,5,5,5),mode="reflect")
    imgs=[]
    for i in range(len(x)):
        dx=random.randint(0,10);dy=random.randint(0,10)
        imgs.append(padded[i,:,dy:dy+96,dx:dx+96])
    x=torch.stack(imgs)
    return (x*(.93+torch.rand((len(x),1,1,1))*.14)).clamp(0,1)

def contrastive(emb,target,temp=.2):
    logits=emb@emb.T/temp
    labels=target[:,None]==target[None,:]
    diag=torch.eye(len(target),dtype=torch.bool)
    same=labels&~diag
    logits=logits.masked_fill(diag,-1e7)
    logp=nn.functional.log_softmax(logits,dim=1)
    usable=same.any(dim=1)
    if not bool(usable.any()):
        raise RuntimeError("No same-object paired laboratory views")
    return -((logp*same.float()).sum(dim=1)/same.sum(dim=1).clamp(min=1))[usable].mean()

def accuracy(support_x,support_y,query_x,query_y,features):
    with torch.no_grad():
        support=features(support_x)
        query=features(query_x)
        sim=query@support.T
        ids=support_y[sim.argmax(dim=1)]
        correct=(ids==query_y)
    return {"correct":int(correct.sum()),"total":len(correct),
            "top1":round(float(correct.float().mean()),4)}

def raw_pixel_accuracy(support_x,support_y,query_x,query_y):
    support=support_x.flatten(1);query=query_x.flatten(1)
    neighbors=torch.cdist(query,support).argmin(dim=1)
    result=support_y[neighbors]==query_y
    return {"correct":int(result.sum()),"total":len(result),
            "top1":round(float(result.float().mean()),4)}

def main():
    torch.set_num_threads(2)
    manifest=json.loads((ROOT/"manifest.json").read_text())
    assert manifest["run_id"]==RUN
    assert manifest["source"].startswith("same saved original bedroom")
    rows=manifest["records"]
    ids=sorted(set(r["teacher_id"] for r in rows))
    assert len(ids)>=9 and ids==list(range(len(ids)))
    for obj in ids:
        assert sum(r["teacher_id"]==obj and r["split"]=="train" for r in rows)>=5
        assert sum(r["teacher_id"]==obj and r["split"]=="test" for r in rows)>=2
        assert sum(r["teacher_id"]==obj and r["split"]=="relocation" for r in rows)>=2
    reports=[]
    for fold in range(3):
        unseen=[i for i in ids if i%3==fold]
        trained=[i for i in ids if i%3!=fold]
        assert not set(unseen)&set(trained)
        # Selected unique objects are withheld completely from training,
        # including any alternative RGB pose of that original object.
        tr=[r for r in rows if r["split"]=="train" and r["teacher_id"] in trained]
        sp=[next(r for r in rows if r["split"]=="train" and r["teacher_id"]==u)
            for u in unseen]
        angle=[r for r in rows if r["split"]=="test" and r["teacher_id"] in unseen]
        move=[r for r in rows if r["split"]=="relocation" and r["teacher_id"] in unseen]
        X,Y=read_batch(tr)
        sx,sy=read_batch(sp)
        ax,ay=read_batch(angle)
        mx,my=read_batch(move)
        raw_angles=raw_pixel_accuracy(sx,sy,ax,ay)
        raw_moved=raw_pixel_accuracy(sx,sy,mx,my)
        class_map={name:i for i,name in enumerate(trained)}
        target=torch.tensor([class_map[int(label)] for label in Y.tolist()])
        for seed in SEEDS:
            random.seed(seed+fold*1000)
            np.random.seed(seed+fold*1000)
            torch.manual_seed(seed+fold*1000)
            net=AuroraVisual030(len(trained))
            opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.0005)
            net.train()
            for ep in range(EPOCHS):
                opt.zero_grad(set_to_none=True)
                x=augment(X,ep)
                logits,embedding=net(x)
                loss=nn.functional.cross_entropy(logits,target)+.32*contrastive(embedding,Y)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.)
                opt.step()
            net.eval()
            neural_angles=accuracy(sx,sy,ax,ay,net.features)
            # Features is unnormalized; use the original model's L2-normalized
            # codes to make association retrieval magnitude-independent.
            def code(z):
                return nn.functional.normalize(net.features(z),dim=1)
            neural_angles=accuracy(sx,sy,ax,ay,code)
            neural_moved=accuracy(sx,sy,mx,my,code)
            model_params=sum(p.numel() for p in net.parameters())
            row={
              "seed":seed,"fold":fold,
              "trained_objects":len(trained),"completely_unseen_objects":len(unseen),
              "source_training_ids":trained,"heldout_ids_for_scoring_only":unseen,
              "train_views":len(tr),"heldout_support_views":len(sp),
              "new_angle_queries":len(angle),"relocation_queries":len(move),
              "model_parameters":model_params,
              "heldout_angles_neural":neural_angles,
              "heldout_angles_raw_pixel":raw_angles,
              "heldout_relocation_neural":neural_moved,
              "heldout_relocation_raw_pixel":raw_moved,
              "trained_from_scratch":True,
              "original_aurora_neural_state_modified":False,
              "original_aurora_visual_memory_modified":False}
            reports.append(row)
            print("FOLD_SEED",json.dumps({
              "fold":fold,"seed":seed,
              "unseen_angle_network":neural_angles["top1"],
              "unseen_angle_raw_pixel":raw_angles["top1"],
              "unseen_relocation_network":neural_moved["top1"],
              "unseen_relocation_raw_pixel":raw_moved["top1"]}),flush=True)
    def summarize(field,baseline):
        learned=[r[field]["top1"] for r in reports]
        raw=[r[baseline]["top1"] for r in reports]
        return {
          "mean_network_accuracy":round(sum(learned)/len(learned),4),
          "mean_pixel_match_accuracy":round(sum(raw)/len(raw),4),
          "advantage_percentage_points":round((sum(learned)-sum(raw))*100/len(learned),2),
          "win_repetitions":sum(a>b for a,b in zip(learned,raw)),
          "comparison_count":len(reports)}
    angles=summarize("heldout_angles_neural","heldout_angles_raw_pixel")
    moved=summarize("heldout_relocation_neural","heldout_relocation_raw_pixel")
    success=angles["win_repetitions"]>=7 and moved["win_repetitions"]>=7
    report={
      "experiment":"032","scope":"new-room-block-identity laboratory visual retrieval",
      "run_id":RUN,"data":"real saved Three.js room RGB pixels, no external LLM",
      "model_parameters":reports[0]["model_parameters"],
      "compact_visual_code_dimensions":48,
      "folds":3,"seeds":list(SEEDS),
      "identity_holdout_method":"every query object removed from model weight training for that fold",
      "support_only":"one actual original 3D room rendered view of previously unseen object",
      "new_object_viewpoint":angles,
      "new_object_relocation":moved,
      "trainable_improvement_reliable":success,
      "pass_threshold":"must beat raw pixels in >=7/9 repeats for BOTH challenges",
      "original_autobiographical_memory_modified":False,
      "original_motor_or_physics_changed":False,
      "no_claim_of_lifelong_learning":True,
      "actual_eye_observation_031_used_in_training":False,
      "caveats":[
        "Unseen saved objects, NOT unseen real-world semantic categories.",
        "The first support photograph provides one-shot correspondence; it is not a verbally learned label.",
        "Only nine original room blocks, measured in tiny folds with only 3 novel identities.",
        "Counterfactual optics are experimental, not autonomous Aurora motor experiences.",
        "Online self-supervised learning on multiple private 031 eye frames remains unproven."
      ],
      "runs":reports}
    out=Path("visual-lab-032")
    out.mkdir(exist_ok=True)
    (out/"novel_object_retrieval.json").write_text(json.dumps(report,indent=2))
    print("SUMMARY_032",json.dumps({k:v for k,v in report.items() if k!="runs"},
                                   sort_keys=True),flush=True)

if __name__=="__main__":
    main()
