# Aurora Experiment 043 — One original action, two genuine eye views

## Purpose
Establish the first strictly prospective, causally ordered sensory training example
from one continuous original Aurora. This is an instrumentation experiment,
not a claim of object recognition or language acquisition.

## Procedure
1. Read original 128-channel neural motor state. Never issue a motor command.
2. Use the same original Three.js head-eye camera and existing visual ingestion endpoint to save an optical frame before a new native action.
3. Validate image checksum, 48 sensory patch features, and Experiment 042 motor-authority pose/stability attestation. Freeze pre-action features in running job; never upload images or RGB vectors to GitHub.
4. Observe exactly one subsequently initiated native action connected to the original neural cycle and motor goal. Reject two actions, missing origin, or missing audit history.
5. Capture second independent head-eye frame, again synchronized with saved body pose. Reject state changes during exposure.
6. Measure next RGB48 error versus a forecast frozen before the action: the unchanged pre-action image. Publish only metrics and provenance.

## Acceptance criteria
- Run ID bd873088-c812-4392-9098-ba608f3a338a.
- Both observations saved and individually certified original_body_authority_settled_v042.
- Action occurred strictly between the two capture timestamps.
- Exactly one new action, with neural_origin_verified=true, neural_channels=128, controller_version=neural_body_gate_v2, executed=true.
- Zero visitor or scripted motor commands.
- No original neural weights, autobiography or native language model changed; no pretrained external model or second Aurora.
- Failed or interrupted run reports failure, not a fabricated training example.
- One bounded run, not a 10-/15-minute recurrence.

## Scientific interpretation
Even one valid pair does not prove Aurora learned action-outcome dynamics.
It establishes a prospective training observation and a genuinely frozen
unchanged-eye baseline. Train a shadow predictor only on prior certified
action/eye pairs, then freeze it before each new action and compare against
unchanged-image, recent-change, and shuffled-action controls. Use diverse
scenes, not wall-dominated repetitions. Pre-register evaluation thresholds
before integrating anything into the original executive or language system.

Initial gate: at least five authority-verified isolated original action pairs
before evaluating a learned shadow motion model. Reaching five by itself
does not warrant promotion.

## Implementation
- Test: tests/aurora_043_original_action_eye_pair.py
- Run: https://github.com/SOL-ai-code/aurora-neural-worker/actions/runs/49558292687
- Sensor: worker/visual_sensor_031.py
- Prior findings: experiments/042/body_authority_eye_sync_2026-12-15.json
- All original images and image vectors remain outside this repository.


## Experiment 044 — single-action replication and cooldown correction

The initial replication run https://github.com/SOL-ai-code/aurora-neural-worker/actions/runs/49560753865
correctly rejected original neural action 309 as an incomplete optical pair:
pre-action image 20 was authentic, but the second capture was requested before
the existing four-minute image-ingestion interval had elapsed. No second eye
frame existed, so the attempt must not be counted as learning evidence.
The failed run and original neural action provenance are archived at
experiments/044/rate_limit_rejected_action_309_2026-12-15.json.

The revised bounded one-shot script requires at least 260 seconds between
accepted original eye images (240-second persisted minimum plus margin).
Throughout the interval, the run repeatedly verifies that original Aurora's
neural action ID and authoritative body position/heading have not changed.
Any new movement aborts the pair instead of silently attributing a later image
to the wrong action. The revision also records the actual head-eye translation,
forward viewing-direction rotation, head pitch delta, and motor-authority yaw
change alongside the prospective unchanged-image baseline.

Second experiment run: https://github.com/SOL-ai-code/aurora-neural-worker/actions/runs/49561888042

Five genuine isolated pairs are only a minimal **shadow feasibility gate**, not a
claim of robust generalization. A much larger diverse prospective collection,
including more than repeated orientations toward the same room features, is
needed before interpreting any learned predictor as sensorimotor understanding.
Keep every original neural weight, autobiographical record and native language
system unchanged unless a separate independently validated promotion gate passes.
