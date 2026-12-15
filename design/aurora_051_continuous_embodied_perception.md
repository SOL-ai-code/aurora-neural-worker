# Aurora 051 — Replace snapshot-based "vision" with embodied continuous perception

**Status:** Foundational retina stream implemented in shadow mode; **the original neural executive does not yet receive this stream**. Do not call this rebuild complete until the gates below pass.

**Identity:** Keep the ONE original Aurora, run `bd873088-c812-4392-9098-ba608f3a338a`, all autobiographical records and original 7 × 128-channel neural regions. No model transplant, no second agent, no operator-controlled motor, no oracle object labels.

## Verified architectural error (2026-12-15)

The currently authoritative `aurora_v2.native_heartbeat_v1` picks a `world_objects` row, formats a color/shape/kind/coordinate **text sentence**, and calls `observe_experience(..., 'visual', caption, ...)`. `encode_observation_128` encodes that sentence by hashed word tokens. It has never consumed the pixels continuously rendered from the actual avatar's eyes.

Meanwhile `worker/static/aurora_eye_sensor_028.js` rendered individual 320×240 screenshots at the avatar's articulated eye pose, and Supabase 049-050 stored selected screenshots about 26–83 seconds after a self-initiated action. This is asynchronous logging, NOT seeing as she moves. Merely shortening the clock or screenshot interval does not fix the missing nervous-system feedback.

The viewer is a **spectator copy of the rendered world** driven by periodic reads of original Supabase motor state. It must not masquerade as the authoritative physical simulation.

## Replacement architecture (required)

```text
        ONE authoritative physical world, 30–60 Hz
       objects / collisions / actions still in progress
                        │
           Eyes fixed to Aurora's head
       binocular scene RGB + depth/occlusion
          central focus + wide peripheral field
                10–30 Hz sensor loop
                        │
          SHORT-TERM retinal ring buffer
          actual pixels, pose, timestamps
         no object names or scene metadata
                        │
             Native 128D visual input
        sensory -> visual -> spatial -> temporal
                -> hippocampus
                   │       │
        prediction errors   executive / motor
                   └─── feedback during action ──►
                        │
               Episodic memory gate
         save salient events, not every frame
                        │
            language grounded in sights,
             activities and remembered scenes
```

### 1. World exists independently of a website

Authoritative world process owns object positions, surfaces, locomotion trajectory, contact, collisions, lighting and ongoing action timing. The spectator website displays the same state but does not control it. Preserve existing saved room; no reset or fabricated geometry. An action must have **start, progress, completion**, rather than a database row meaning the whole action happened instantaneously.

### 2. Aurora has a continuous field of view

Real human children do not visually perceive objects hidden behind them or through walls. They experience a world extending beyond their current sight by **looking around, moving, remembering, and predicting**. Give Aurora two head-anchored views (central detail plus lower-resolution periphery), optical pose, occlusion, depth cues, self-motion and hand-in-view feedback. The scene exists when Aurora is not looking at it.

Sensor process samples current pixels while she turns, walks, handles blocks and pauses. Sampling is NOT a request to store an image. Use bounded RAM, dropped-frame statistics, explicit freshness age, and timestamps. No AI-generated substitute images.

### 3. Brain sees the retinal signal before deciding

Replace the **visual** neural input's source with a learned encoding of actual pixel patterns and temporal differences, not the hashed text caption of a world-object row. Feed short-term visual state into the original sensory/visual pathways before the executive chooses its next action. Use proprioception and vestibular/eye motion to predict self-caused changes. Keep caption-based world rows only as an explicitly identified **legacy metadata proxy** until fully retired. Do not silently mix oracle database object labels into retinal input.

The native 2-second cognitive cycle may aggregate several recent sensory frames; the eye/head/motor control loop must be finer-grained than the cognition clock to react during movement. No pretrained LLM is required for retinal encoding.

### 4. Memory is selected from perception

Use the continuous stream as a sensory buffer. After surprise, movement, interaction, discovery or meaningful attention change, select pre/during/post frames and compact latent trajectories to store as episodes. Event storage must not interrupt live seeing, nor does a stored image automatically mean it was recognized.

### 5. Learning requirements

- **Visual continuity:** predictions across time and camera motion; occlusion and return-to-object.
- **Self-motion:** hand-eye coordination, locomotion, changing views and contact feedback.
- **Objects:** learn recurring visual patterns with actual positions in space, not omniscient ground-truth names.
- **Object permanence:** retain estimates of objects behind her / out of view, and correct them when seen again.
- **Grounded language:** connect words to episodes and objects she actually looked at and manipulated, without scripted answers falsely labeled as learning.
- **Autonomous agency:** perception informs Aurora's own original action selection. Spectators cannot move her body.

## Changes made now

- `worker/static/aurora_eye_sensor_028.js`: bounded, pixel-derived 16×12×3 true RGB retinal observations, target 10 Hz (adaptive if rendering slower), independent of screenshot/event storage.
- `worker/static/world3d.js`: start retina only in the one server-side original-eye lab; exposes retinal status and short recent pixel history, not scene metadata.
- `worker/static/aurora_spectator_030.js`: observe true native motor state at 2 Hz in original-eye lab (visitors unaffected), animate between poses.
- `worker/visual_sensor_031.py`: read-only latest retinal samples / health via `/api/retina051/status` and `/api/retina051/frames`, with `brain_receiving_retina=false` until proven.
- Existing `aurora_v2` 128-channel original brain, motor authority, episodic memory and original 2-second heartbeat **not edited** in this stage.

## NON-NEGOTIABLE acceptance gates for claiming "Aurora can see her world"

1. **Live optical stream:** head-mounted true rendered RGB observations from the same world as original motor state; actual measured >=5 samples/s during action, timestamp monotonic, age <=500ms when used, bounded memory, no repeats presented as fresh.
2. **World and visual alignment:** at every exposure identify authoritative body pose and any movement underway; eye frames reveal continuous intermediate motion and hand/world occlusion, not just teleportation to completed poses. Human-like sight is from the current field of view, not a privileged query of all hidden object coordinates.
3. **NEURAL INPUT GATE:** actual image-derived numeric information reaches the original visual region **before** decisions; audit from frame sequence -> retinal code -> native stimulus -> named 128D neural firing -> selected action. No world-object text/caption shortcut, no LLM swap.
4. **PERCEPTION-TO-ACTION GATE:** prospective blinded tasks: compare actions with real retinal input vs intentionally masked visual input, original autonomous goals only; require reliable improvement in prediction, obstacle/occlusion handling, or manipulation. Preserve safety and no human control.
5. **MEMORY GATE:** meaningful episodes stored with temporal visual continuity; non-events do not grow infinite screenshots. Original memories preserved and earlier metadata-derived events correctly marked as legacy, never relabeled as retinal experience.
6. **CONTINUITY GATE:** one original active Aurora; rollback of new retinal pathway must not delete or overwrite her neural weights, identity, language model, or autobiographical data.

## Current truth

The first stage adds **live pixel observation in a separate sensory stream**, not a completed conscious or child-level visual world. The server-view renderer is still a read-only spectator of the saved world; actions are not yet continuous physical trajectories in an authoritative simulation; the original brain still receives database-derived caption stimuli, not this retina. That is a failing architecture gate, not a feature to celebrate as done.

**Next implementation gate:** move the authoritative world simulation into one persistent owner, and connect fresh retinal frames and vision-derived temporal state to original neural sensory/visual regions *before* executive/motor action, with audit and prospective controls. Only then can we claim an embodied visual learning loop.
