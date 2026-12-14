"""Experiment 023 separate pretrained multimodal transfer-learning benchmark.

This evaluates an unmodified Apache-2.0 pretrained foundation, NOT an
Aurora-trained model. It establishes whether transfer rather than 172-token
from-scratch training is a plausible path to grades 6-8 conversation and
real image understanding. No results can automatically change live Aurora.
"""
from __future__ import annotations
import argparse
import gc
import hashlib
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoProcessor,AutoModelForMultimodalLM
import grade_benchmark_023 as benchmark

ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",default=str(ROOT/"results_023_transfer"))
    p.add_argument("--model",default="Qwen/Qwen3.5-0.8B")
    p.add_argument("--limit",type=int,default=17)
    args=p.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    cases=benchmark.cases()
    for c in cases:
        if c.image is not None:
            c.image.save(out/(c.case_id+".png"))
    began=time.monotonic()
    torch.set_num_threads(3)
    os.environ["HF_HUB_DISABLE_TELEMETRY"]="1"
    print("AURORA023_TRANSFER_START",json.dumps({
      "model":args.model,"sample_count":min(args.limit,len(cases)),
      "image_cases":sum(c.image is not None for c in cases),
      "critical_note":"Pretrained transfer baseline, not Aurora native training"}),flush=True)
    loaded_model=None;processor=None
    try:
        processor=AutoProcessor.from_pretrained(args.model)
        # Preserve memory on no-GPU GitHub-hosted runner. This model may use
        # unsupported ops on CPU; errors are part of feasibility testing.
        loaded_model=AutoModelForMultimodalLM.from_pretrained(
            args.model,torch_dtype=torch.bfloat16,
            device_map="cpu",low_cpu_mem_usage=True)
        loaded_model.eval()
        print("AURORA023_TRANSFER_MODEL_LOADED",json.dumps({
            "model":args.model,"device":str(loaded_model.device),
            "parameters":sum(p.numel() for p in loaded_model.parameters())}),flush=True)
    except Exception as e:
        (out/"startup_failure.json").write_text(json.dumps({
            "model":args.model,"error_type":type(e).__name__,
            "error":str(e)[:1100],"runtime_seconds":round(time.monotonic()-began,1)
        },indent=2)+"\n")
        raise
    reports=[];by=defaultdict(list)
    for index,item in enumerate(cases[:args.limit]):
        start=time.monotonic()
        try:
            msgs=benchmark.messages_for(item)
            tokenized=processor.apply_chat_template(
                msgs,add_generation_prompt=True,tokenize=True,
                return_dict=True,return_tensors="pt")
            tokenized=tokenized.to("cpu")
            with torch.inference_mode():
                out_ids=loaded_model.generate(
                    **tokenized,max_new_tokens=70,do_sample=False,
                    use_cache=True)
            prompt_len=tokenized["input_ids"].shape[-1]
            response=processor.decode(out_ids[0][prompt_len:],skip_special_tokens=True).strip()
            passed=benchmark.score(response,item.expected)
            if not item.human_review:by[item.category].append(passed)
            result={"id":item.case_id,"category":item.category,"grade":item.grade,
                    "with_image":item.image is not None,
                    "question":item.prompt,"generated_answer":response[:1000],
                    "expected_terms":item.expected,"heuristic_match":bool(passed),
                    "manual_review_required":item.human_review,
                    "latency_seconds":round(time.monotonic()-start,1)}
            reports.append(result)
            print("AURORA023_TRANSFER_CASE",json.dumps(result),flush=True)
        except Exception as exc:
            report={"id":item.case_id,"category":item.category,
                    "error_type":type(exc).__name__,"error":str(exc)[:800],
                    "latency_seconds":round(time.monotonic()-start,1)}
            reports.append(report)
            print("AURORA023_TRANSFER_CASE_ERROR",json.dumps(report),flush=True)
    scored=[r for r in reports if "heuristic_match" in r and not r["manual_review_required"]]
    summary={
      "experiment":"023-transfer-baseline",
      "foundation_model":args.model,
      "license":"Apache-2.0 (provider model card)",
      "weights_origin":"pretrained by Qwen; not Aurora self-developed weights",
      "fine_tuned_in_this_run":False,
      "images_are_processed_directly":True,
      "benchmark":"custom small grade 6-8 inspired factual and visual task set; NOT standardized",
      "no_live_production_promotion":True,
      "total_questions":len(reports),"auto_scored":len(scored),
      "auto_scored_accuracy":round(sum(r["heuristic_match"] for r in scored)/max(1,len(scored)),4),
      "by_category":{k:round(sum(vals)/len(vals),4) for k,vals in by.items()},
      "cases":reports,"elapsed_seconds":round(time.monotonic()-began,1)}
    (out/"benchmark_023_transfer.json").write_text(json.dumps(summary,indent=2)+"\n")
    print("AURORA023_TRANSFER_FINAL",json.dumps({
        "auto_score":summary["auto_scored_accuracy"],
        "cases":len(reports),"elapsed":summary["elapsed_seconds"],
        "failed":sum("error_type" in row for row in reports)}),flush=True)

if __name__=="__main__":main()
