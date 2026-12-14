"""Experiment 030 reproducibility study on the exact same REAL 3D pixels.

Only trainable weights and minibatch randomness change between seeds.
No image regeneration, synthetic labels, other LLM, Supabase changes, or
additional agents. Keep every trained checkpoint separate from original Aurora.
"""
import importlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0,str(Path("tests").resolve()))
experiment=importlib.import_module("visual_030_train")
ROOT=Path("visual-lab-030")
SEEDS=(30030,30031,30032,30033,30034)

def run():
    reports=[]
    for seed in SEEDS:
        experiment.SEED=seed
        experiment.train()
        report=json.loads((ROOT/"report.json").read_text())
        report["seed"]=seed
        reports.append(report)
        (ROOT/f"report_seed_{seed}.json").write_text(json.dumps(report,indent=2))
        shutil.copyfile(ROOT/"visual_030_lab_only.pt",
                        ROOT/f"visual_030_seed_{seed}_lab_only.pt")
        print("REPEAT",seed,
              "angle",report["heldout_unseen_angles"]["top1"],
              "angle_baseline",report["raw_pixel_nearest_neighbor_baseline"]["top1"],
              "relocation",report["relocated_unseen_scene_position"]["top1"],
              "relocation_baseline",report["relocated_pixel_baseline"]["top1"],
              flush=True)
    angular_diff=[
        r["heldout_unseen_angles"]["top1"] -
        r["raw_pixel_nearest_neighbor_baseline"]["top1"] for r in reports]
    moved_diff=[
        r["relocated_unseen_scene_position"]["top1"] -
        r["relocated_pixel_baseline"]["top1"] for r in reports]
    angular_wins=sum(x>.0001 for x in angular_diff)
    relocation_wins=sum(x>.0001 for x in moved_diff)
    agg={
      "experiment":"030_reproducibility","run_id":reports[0]["run_id"],
      "seed_count":len(reports),"seeds":list(SEEDS),
      "unique_real_3d_objects":reports[0]["unique_original_objects"],
      "per_seed":[{"seed":r["seed"],
        "unseen_angle_accuracy":r["heldout_unseen_angles"]["top1"],
        "relocated_accuracy":r["relocated_unseen_scene_position"]["top1"]}
        for r in reports],
      "mean_angle_advantage_vs_pixel_baseline":round(sum(angular_diff)/len(angular_diff),4),
      "mean_relocation_advantage_vs_pixel_baseline":round(sum(moved_diff)/len(moved_diff),4),
      "angle_winning_seeds":angular_wins,
      "relocation_winning_seeds":relocation_wins,
      "robust_both_tests":angular_wins>=4 and relocation_wins>=4,
      "no_pretrained_llm":True,"original_neural_weights_modified":False,
      "autobiographical_memory_modified":False,
      "limitations":"Small nine-object study; same captured images across seeds. Not a new object or continuous autonomous eye-learning test."
    }
    (ROOT/"reproducibility.json").write_text(json.dumps(agg,indent=2))
    print("AGGREGATED",json.dumps(agg,sort_keys=True),flush=True)

if __name__=="__main__":
    run()
