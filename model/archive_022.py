"""Archive Aurora 022 research and select the safest continuation checkpoint.

Never treats a passed GitHub job as a passed language-learning gate.
An unapproved model is preserved for future training but may NOT be used by
Aurora's public chat. The live adapter requires production_approved=True.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import dialogue_022 as d

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--baseline",default=str(ROOT/"baseline_022"))
    p.add_argument("--repair",default=str(ROOT/"repair_022b"))
    args=p.parse_args()
    base=Path(args.baseline);rep=Path(args.repair)
    base_metrics=json.loads((base/"metrics_022.json").read_text())
    repair_metrics=json.loads((rep/"metrics_022b.json").read_text())
    initial=base/"dialogue_022.pt"
    candidate=rep/"dialogue_022b.pt"
    assert sha(initial)==base_metrics["weights_sha256"]
    assert sha(candidate)==repair_metrics["checkpoint_sha256"]
    assert repair_metrics["source_checkpoint_sha256"]==sha(initial)
    assert repair_metrics["synthetic_worlds"]["blind"]>=500

    old=repair_metrics["baseline_new_blind"]
    new=repair_metrics["candidate_new_blind"]
    improved=(new["exact"]>=old["exact"] and
              new["value_accuracy"]>=old["value_accuracy"] and
              new["value_accuracy"]>=repair_metrics["candidate_blank_history"]["value_accuracy"]+.1)
    use_repair=bool(improved)
    selected=(candidate if use_repair else initial)
    payload=torch.load(selected,map_location="cpu",weights_only=True)
    assert payload["experiment"]=="022" and payload["vocabulary"]==d.VOC
    approved=bool(use_repair and repair_metrics["gate_passed"])
    payload["production_approved"]=approved
    payload["selection_reason"]="022b passed blind recall gates" if approved else "research only; online language gate not passed"
    public=ROOT/"checkpoints/dialogue_022.pt"
    public.parent.mkdir(parents=True,exist_ok=True)
    torch.save(payload,public)
    # Maintain a separate trainable lineage while the public checkpoint remains
    # unchanged unless strong blind-test gates have been satisfied.
    research=ROOT/"checkpoints/dialogue_022_research.pt"
    research_payload=dict(payload)
    research_payload["production_approved"]=False
    research_payload["training_scope"]="continuing_research_022"
    torch.save(research_payload,research)
    # Verify no tensor corruption: strict compatibility and no new architecture.
    reloaded=torch.load(public,map_location="cpu",weights_only=True)
    model=d.Dialogue022()
    model.load_state_dict(reloaded["model"],strict=True)
    assert reloaded["production_approved"] is approved
    reports=ROOT/"reports";reports.mkdir(parents=True,exist_ok=True)
    (reports/"metrics_022.json").write_text(json.dumps(base_metrics,indent=2)+"\n")
    (reports/"metrics_022b.json").write_text(json.dumps(repair_metrics,indent=2)+"\n")
    selection={
        "experiment":"022","selected_model":"022b" if use_repair else "022",
        "public_chat_approved":approved,
        "candidate_improved_on_independent_blind":use_repair,
        "retained_sha256":sha(public),"research_sha256":sha(research),
        "source_checkpoint_sha256":sha(selected),
        "blind_exact":new["exact"] if use_repair else old["exact"],
        "blind_value_accuracy":new["value_accuracy"] if use_repair else old["value_accuracy"],
        "note":"Until accepted, this checkpoint is research-only; Experiment 021 remains live."
    }
    (reports/"selection_022.json").write_text(json.dumps(selection,indent=2)+"\n")
    print("AURORA022_ARCHIVED",json.dumps(selection),flush=True)

if __name__=="__main__":main()
