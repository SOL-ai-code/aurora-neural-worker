"""Direct grade 6-8 pilot evaluation of Aurora 023, not just training-style tests.

Unlike the 023 synthetic curriculum assessment, this deliberately asks 023
fresh, untutored middle-school questions. It does not feed any expected answer
into the model. Image-only cases are counted as UNSUPPORTED, because the native
language and pixel branches do not yet share a fused multimodal attention head.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import torch
import language_023 as native
import grade_benchmark_023 as benchmark

ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",default=str(ROOT/"checkpoints/language_023.pt"))
    p.add_argument("--out",default=str(ROOT/"results_023_native_grade"))
    args=p.parse_args()
    torch.set_num_threads(2)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    source=Path(args.source)
    data=torch.load(source,weights_only=True,map_location="cpu")
    assert data["experiment"]=="023" and data["vocabulary"]==native.VOC
    model=native.Dialogue023()
    model.load_state_dict(data["model"],strict=True)
    model.eval()
    results=[];scored=[]
    for case in benchmark.cases():
        if case.image is not None:
            results.append({"id":case.case_id,"category":case.category,
                            "supported":False,"reason":"The 023 native language head is not yet connected to the RGB image reader",
                            "image_case":True})
            continue
        prompt={"context":[],"question":case.prompt,"answer":""}
        x,_=native.batch([prompt])
        with torch.no_grad(): ids=model.generate(x,max_tokens=20)[0].tolist()
        answer=native.decode(ids)
        match=benchmark.score(answer,case.expected)
        row={"id":case.case_id,"category":case.category,
             "supported":True,"question":case.prompt,
             "generated":answer,"heuristic_match":match,
             "manual_review_required":case.human_review,
             "image_case":False}
        results.append(row)
        if not case.human_review:scored.append(match)
        print("AURORA023_NATIVE_GRADE_CASE",json.dumps(row),flush=True)
    report={
       "experiment":"023-native-grade-pilot","native_checkpoint_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
       "weights_origin":"Aurora 023 native student model warm-started from 022 neural memory",
       "trained_on_this_benchmark":False,
       "grade_level_certified":False,
       "total_cases":len(results),
       "unsupported_image_cases":sum(x.get("image_case") for x in results),
       "text_auto_scored":len(scored),
       "text_auto_score":round(sum(scored)/max(1,len(scored)),4),
       "cases":results,
       "limitations":"Only a tiny custom pilot; lexical heuristic grading; no joined RGB-language branch."
    }
    (out/"benchmark_native_023.json").write_text(json.dumps(report,indent=2)+"\n")
    print("AURORA023_NATIVE_GRADE_FINAL",json.dumps({
        "text_auto_scored":len(scored),"text_auto_accuracy":report["text_auto_score"],
        "unsupported_image":report["unsupported_image_cases"]}),flush=True)

if __name__=="__main__":main()
