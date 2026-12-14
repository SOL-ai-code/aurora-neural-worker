"""Aurora 026: compact visual sensorimotor self-model laboratory.

One Aurora, no pretrained models. Trains a tiny action->visual-change predictor
from paired pixel frames generated using saved body joint positions. Mirror and
independent moving distractor are *experimental*, not original world objects.
The learner receives neither a self label nor region category during training.
No original motor action or Supabase memory is changed.
"""
from __future__ import annotations
import json
import math
import urllib.request
import numpy as np
from PIL import Image, ImageDraw

SOURCE = ("https://ouoqxwbuitqonshvryfp.supabase.co/functions/v1/"
          "aurora-body-sense-v1")
RUN = "bd873088-c812-4392-9098-ba608f3a338a"

def read_original_body():
    req = urllib.request.Request(SOURCE, headers={"User-Agent": "Aurora-Self-Model-026"})
    with urllib.request.urlopen(req, timeout=12) as response:
        raw = response.read(200001)
    if len(raw) > 200000:
        raise ValueError("Body sample too large")
    body = json.loads(raw)
    if body.get("run_id") != RUN or body.get("source") != "aurora_v2.avatar_body_joints":
        raise ValueError("Original Aurora identity/body data not verified")
    return body

def _pose(body):
    joints={j["joint_key"]:j.get("current_pose") or {} for j in body["joints"]}
    left=float(joints.get("left_shoulder",{}).get("pitch",0))
    right=float(joints.get("right_shoulder",{}).get("pitch",0))
    if not (math.isfinite(left) and math.isfinite(right)):
        raise ValueError("Invalid real joint pose")
    return np.clip(np.array([left,right],dtype=np.float32)/90.0,-1.0,1.0)

def render_frame(pose, distractor):
    """Three unlabeled regions: direct arm view, reflected arm, independent toy.
    Both arm images derive from the same simulated body joint pose."""
    im=Image.new("RGB",(96,48),(239,234,221))
    d=ImageDraw.Draw(im)
    # Three visually similar moving indicators, deliberately no text labels.
    def mark(x, y):
        y=int(np.clip(y,5,42))
        d.line([(x-9,24),(x,y)],fill=(34,69,103),width=4)
        d.ellipse((x-3,y-3,x+3,y+3),fill=(192,71,58))
    mark(16,24 + 13*float(pose[0]))
    mark(48,24 - 13*float(pose[0])) # mirror inversion
    mark(80,24 + 13*float(distractor))
    return np.asarray(im,dtype=np.float32)/255.0

def _features(frame):
    # Extract spatial observations from pixels, not declared self/distractor tags.
    # For each region, estimate vertical red-point center-of-mass.
    out=[]
    for lo,hi in ((0,32),(32,64),(64,96)):
        pix=frame[:,lo:hi,:]
        red=(pix[:,:,0] > pix[:,:,1]*1.45) & (pix[:,:,0]>pix[:,:,2]*1.45)
        count=float(red.sum())
        y=float((np.arange(48,dtype=np.float32)[:,None]*red).sum()/max(1,count))
        out.append((y-24.0)/13.0)
    return np.asarray(out,dtype=np.float32)

def run_experiment(seed=26,train_steps=240,test_steps=80,body=None):
    if not isinstance(seed,int) or not 0<=seed<=2147483647:
        raise ValueError("Invalid seed")
    if not 16<=train_steps<=600 or not 16<=test_steps<=200:
        raise ValueError("Invalid episode length")
    original=body if body is not None else read_original_body()
    base=_pose(original)
    rng=np.random.default_rng(seed)
    # An initially untrained 2 input x 3 output visual predictor.
    # Online gradient learning on visual changes; no supplied self labels.
    weights=np.zeros((2,3),dtype=np.float32)
    previous=base.copy()
    previous_noise=float(rng.uniform(-1,1))
    previous_features=_features(render_frame(previous,previous_noise))
    loss_first=[];loss_last=[]
    for step in range(train_steps):
        movement=rng.uniform(-.4,.4,size=2).astype(np.float32)
        now=np.clip(previous+movement,-.85,.85)
        actual=now-previous
        noise=float(rng.uniform(-.8,.8))
        observation=_features(render_frame(now,noise))
        target=observation-previous_features
        prediction=actual @ weights
        error=target-prediction
        weights+=.08*np.outer(actual,error)
        (loss_first if step<30 else loss_last).append(float(np.mean(error**2)))
        previous,previous_noise,previous_features=now,noise,observation
    # Held-out movements, including the second arm, unseen during the readout.
    mse=[];baseline=[];per_region=np.zeros(3,dtype=np.float64)
    for _ in range(test_steps):
        movement=rng.uniform(-.35,.35,size=2).astype(np.float32)
        now=np.clip(previous+movement,-.85,.85)
        delta=now-previous
        noise=float(rng.uniform(-.8,.8))
        obs=_features(render_frame(now,noise))
        truth=obs-previous_features
        guess=delta@weights
        mse.append(float(np.mean((guess-truth)**2)))
        baseline.append(float(np.mean(truth**2)))
        per_region+=(guess-truth)**2
        previous,previous_noise,previous_features=now,noise,obs
    # Which two regions are significantly predicted by self movement?
    baseline_mse=float(np.mean(baseline))
    test_mse=float(np.mean(mse))
    per_region=(per_region/test_steps).tolist()
    sensitivities=np.abs(weights[0]).tolist()
    paired_regions=[i for i,v in enumerate(sensitivities) if v>0.45]
    return {
        "experiment":"026", "identity":"one-original-Aurora",
        "original_run_id":RUN,
        "source":"read-only original body joints + simulated image frames",
        "seed":seed,"train_steps":train_steps,"test_steps":test_steps,
        "initial_joint_pose_normalized":base.round(4).tolist(),
        "trainable_parameters":6,
        "learned_weights":weights.round(5).tolist(),
        "train_early_mse":float(np.mean(loss_first)),
        "train_late_mse":float(np.mean(loss_last)),
        "heldout_prediction_mse":test_mse,
        "heldout_zero_prediction_mse":baseline_mse,
        "improvement_vs_zero":round(1-test_mse/max(baseline_mse,1e-9),4),
        "heldout_mse_by_region":[round(x,5) for x in per_region],
        "inferred_action_correlated_regions":paired_regions,
        "expected_regions_for_lab_only":[0,1],
        "motor_actions_executed_in_original_world":False,
        "original_world_modified":False,
        "visual_025c_checkpoint_modified":False,
        "mirror_is_experimental":True,
        "learned_checkpoint_format":"2x3 float32 weights; no LLM",
        "caveat":"Success means learned correlations in synthetic rendered frames, not self-awareness or real mirror recognition."
    }
