"""Experiment 034 live end-to-end: one Aurora's original neural turn -> eye pixels.
No hand-injected frames, scripted gaze, second agent or motor mutations.
"""
import json,urllib.request,urllib.error
END="https://ouoqxwbuitqonshvryfp.supabase.co/functions/v1/aurora-visual-attention-034"
def request(path,post=False):
    r=urllib.request.Request(END+path,data=b"{}" if post else None,
        method="POST" if post else "GET",
        headers={"content-type":"application/json","user-agent":"Aurora034-original-neural-eye-qa"})
    try:
        with urllib.request.urlopen(r,timeout=130) as res:
            return res.status,json.load(res)
    except urllib.error.HTTPError as err:
        body=err.read(1200).decode("utf-8","replace")
        print("ORIGINAL_EYE_DIAGNOSTIC_HTTP",err.code,body,flush=True)
        raise
def main():
    st,prev=request("/status")
    assert st==200 and prev["run_id"]=="bd873088-c812-4392-9098-ba608f3a338a"
    st,now=request("/capture",post=True)
    assert st==200,now
    assert now["status"] in {
        "original_neural_turn_eye_linked","no_fresh_neural_orientation",
        "event_capture_rate_limited","action_frame_duplicate_or_provenance_not_match"},now
    st,after=request("/status")
    assert st==200
    assert after["original_brain_modified"] is False
    assert after["visual_recognition_proven"] is False
    if now["status"]=="original_neural_turn_eye_linked":
        assert after["matched_original_motor_eye_events"]>=prev["matched_original_motor_eye_events"]+1
        assert now["motor_decisions_modified"] is False
        assert now["neural_object_recognition_proven"] is False
        assert isinstance(now.get("target_center_unobstructed"),bool),now
        assert now.get("learned_semantic_object_identity") is False,now
        assert now.get("prior_eye_memory_id") is not None,now
        print("VERIFIED_NEURAL_ACTION_TO_TRUE_EYE_IMAGE",json.dumps(now,sort_keys=True))
    else:
        print("NO_VALID_NEURAL_EYE_ASSOCIATION_YET",json.dumps(now,sort_keys=True))
    print("EXPERIMENT_034_STATUS",json.dumps(after,sort_keys=True),flush=True)
if __name__=="__main__":main()
