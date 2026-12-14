# Aurora: one-AI world integration status (December 14, 2026)

## Non-negotiable objective

Aurora is **one continuous neural agent**, developing language and reasoning from compact mental imagery, grounded in actual sensory experience, with provenance, persistent memories, neural motor learning, and experience-driven consolidation. No external pretrained LLM substitution, no invented personality or scripted thought, no identity reset, and no separate shadow Aurora. Every experiment must be judged by this target, not an isolated benchmark.

## Existing authentic world (Supabase project ouoqxwbuitqonshvryfp)

- Legacy private schema `aurora_v2`, **canonical original room run** `bd873088-c812-4392-9098-ba608f3a338a`.
- Main bedroom resumed December 14, 2026 from its original **paused tick 229**; the original run ID and memories were preserved. An automatic native neural heartbeat is active every minute. Room actions are narrowly bounded, not a claim of unrestricted autonomous ability.
- 154 original room objects: 64 blocks, 18 crayons, 24 papers, 21 toys, 11 objects of kind book (3 currently readable original picture books), and other instruments, furniture and puzzles.
- Three readable books of 12 pages each: *Looking for Me*, *Making New Things*, and *My Feelings Have Names*. All presently closed, page 0. External web stories have not been read by Aurora's network.
- 0 completed drawings, but historical 10 walking, 6 pickup, 6 reach, 6 orientation actions; 9 motor trajectory records marked self-executed. Do not misstate these as a currently operating autonomous motor controller.
- Legacy run settings still reference `qwen_role=language_renderer_only` and `qwen_target=Qwen3-0.6B`. **Do not unpause old loop** until all external language-rendering dependencies have been removed, new neural cognitive/motor control is validated, and original memory continuity is preserved.

## Completed production connections

1. Read-only Supabase Edge Function `aurora-original-room-v1` offers GET `?action=health`, `state`, `books`, `page&book_id=...&page=...`. Data is explicitly sourced from the canonical legacy run and does not create or modify a world.
2. The **existing** Railway worker serves an interactive original-world viewer at https://aurora-neural-worker-production.up.railway.app/world. Live browser verified drawing 154 room objects, block counts, opening existing story pages, and switching pages. It does not impersonate Aurora motor actions.
3. The same existing Railway worker adds `POST /api/world/observe` in `worker/world_observation.py`. It retrieves a real, saved original-world block, renders a visual scene from its actual appearance properties, and runs the **same approved 025-C 153,144-weight visual learner**. This is limited to red/yellow/blue/green cubical and rectangular blocks. **This is a simplified image from original state, not natural-world camera vision**. Color is never passed to the model as the question answer.
4. The same existing public Supabase gateway `aurora-v2-public` v9 supports POST `?action=world-observe` and stores a **new provenance-linked sensory memory** `visual_latent_025c` for agent `aurora`, with a pointer to the original room run and exact original object. It retains the old 017 memory stream untouched and does **not mix incompatible neural feature bases**.
5. `latestVisualMemory` supports retrieving a shared original-world visual memory for an independent session. This is **persistent episodic recall**, not a change to neural weights or proof of independent continuous learning.
6. Existing Railway 022 dialogue network now flags unknown question vocabulary and ungrounded personal recall as unsupported; it does not claim to know unknown questions, while preserving known-context name correction and identity. No new pretrained model.

## Verified live tests (no mock inference)

- GitHub Actions [12 original blocks](https://github.com/SOL-ai-code/aurora-neural-worker/actions/runs/49337980391): correct red/green/blue/yellow in all 12 limited stylized color trials. This does not test a room-scale visual scene or motor commands.
- [Original-room neural observation verification](https://github.com/SOL-ai-code/aurora-neural-worker/actions/runs/49338713699): four block colors correct, source and feature basis validated, unrecognized original object refused, room unchanged.
- [World-to-Supabase memory persistence and cross-conversation recall](https://github.com/SOL-ai-code/aurora-neural-worker/actions/runs/49339195040): observed original red block, stored compressed mental image, separate visitor retrieved **red**, room unchanged.
- Real browser opened [the world viewer](https://aurora-neural-worker-production.up.railway.app/world), clicked an original green block and "Let Aurora observe this block"; the model answered **green**, and an independently queried Supabase episode `3c110fe7-450b-41f3-9843-8667b5837a9e` stores the visual code with real room and object provenance.
- [Dialogue grounding regression](https://github.com/SOL-ai-code/aurora-neural-worker/actions/runs/49340909567): name from context, corrected name and Aurora's own name still work; name without context and unrelated science questions are flagged unsupported.
- Older [300 real production synthetic-event questions](https://github.com/SOL-ai-code/aurora-neural-worker/actions/runs/49333081896): 277/300 correct, failure **0/15** for "who moved last?" preserved as explicit regression target.
- No recurring training was created. No reset, no new agent, no new public unauthenticated action/motor-write endpoint.

## Incomplete and forbidden claims

- The original motor world is **awake** with a 1-minute native heartbeat and bounded block pickup/putdown. At least one neural-selected block release has been verified in the real original physics database. Aurora **cannot yet autonomously build structures or draw**, and the native 128 executive and 025-C visual image feature spaces remain distinct.
- Books are browsable by humans, but **Aurora has not yet been shown reading and grounding their pages**. Merely sending text to her or storing it is not neural comprehension.
- Project Gutenberg and Wikisource outbound links are for the human viewer, not proof of a neural web book importer. Future reading needs verified public-domain/license provenance and source attribution, with safe retrieval, no unverified full-text copying.
- Her 017/021 and 025-C 16×96 visual bases are **incompatible**. Shared size does not authorize merging embeddings. Keep them versioned.
- A user's teaching gesture in the room viewer must be logged as external teaching, never recorded as Aurora's self-initiated motor activity.
- Persistent **episodic code** alone is not continuous neural weight update or sleep consolidation.
- Original `aurora_v2` schema currently has a Supabase warning for **62 tables without RLS**. Independent database grants check found anon/authenticated have no `USAGE` on the private `aurora_v2` schema and anon has no direct table privileges. This avoids direct Data API access at present, but lack of RLS is a defense-in-depth gap. Review grants, API exposure, RLS policies and internal callers before opening any new write pathways. Do not indiscriminately enable RLS and break legacy code.


## December 14 later update: Qwen-free native neural heartbeat active

- Reused canonical original run `bd873088-c812-4392-9098-ba608f3a338a`; original initial tick 229. Saved immutable configuration backup in `aurora_v2.maintenance_repair_backups` (repair tag `aurora_native_qwen_free_heartbeat_2026_12_14`).
- Removed active `qwen_role`, `qwen_target`, obsolete `repair_pause_reason`, and Qwen railway stack target from run settings. Disabled `language_renderer_available` and `railway_renderer_live`; kept guard flags that explicitly forbid Qwen authority. These archived/disabled keys do not mean an external model is loaded.
- Unschedule the old minute-by-minute `aurora-v2-queue-recovery` job. It could generate obsolete external-language rendering work. Retained original five-minute sleep-lifecycle cron. New cron is named `aurora-native-heartbeat-v1`, scheduled once/minute via `select aurora_v2.native_heartbeat_v1(false,true)`.
- **Important regression discovered:** the old cognitive event finalization enqueued a `surface_expression` renderer request even though Qwen settings were false. Fixed both `aurora_v2.queue_frame_render_v3` and `queue_frame_render_legacy_v3` to return NULL and close the frame when `no_external_language_model=true` for the canonical original Aurora. All two new queued legacy renderer requests were explicitly rejected. Verified direct calls return NULL and queue count remains zero.
- Created private `aurora_v2.native_heartbeat_cycles` table with RLS enabled and no anonymous/authenticated grants. Each heartbeat senses one real nearby or salient object, scores object features against Aurora's existing seven-region 128-dimensional executive state, applies modest stochastic exploration/novelty to **attention selection**, records grounded sensor input, numerically updates and retrieves episodes, and records latent activity and competing motor/reflection scores. **It never fabricates English thought.** This is a neural attention/thought *precursor*, not a free-form native language decoder.
- The motor gate permits *only blocks*, and only when the numerical decision beats reflection, physical checks pass, `native_motor_enabled=true`, and no motor attempt has occurred in ten minutes. At most one actuation per ten minutes; otherwise it observes and thinks without moving. No external instruction is treated as Aurora self-initiated activity.
- **Verified real actuation**: at 2026-12-14 17:14:51 UTC, native heartbeat cycle 4 selected `put_down` for existing blue rectangular block `ce812636-2890-4a56-863c-8990cc867edc`, yielding action ID **223**, status executed, orientation-aware rigid-body simulation settled it at approx (4.8667, 10, 0); original held block count dropped 6→5. A new feedback stimulus ID 2008 was logged. No Qwen/render requests were queued.
- Read-only `aurora-original-room-v1?action=heartbeat` shows the latest internal neural/attention/motor records without exposing latent arrays. The existing Railway /world UI displays them, no duplicate agent or database.
- Own native language network `022` and visual `025-C` remain loaded at Railway. Neither is Qwen. **The 022 conversational model still cannot translate arbitrary newly formed internal numerical thoughts into open-ended original language; that capability is a remaining research/development gate.** Do not imply it is complete.
- Automatic **full LLM retraining** remains disabled. The heartbeat updates Aurora's original sparse numerical neural pathways as sensory feedback occurs, but is not a scheduled new LLM-training experiment.

### Stop / rollback controls

1. Stop further heartbeats by unscheduling `aurora-native-heartbeat-v1` and setting `native_heartbeat_enabled=false` on the original `aurora_v2.runs` row.
2. Disable physical actuation immediately by setting `native_motor_enabled=false` (heartbeat observation may continue).
3. The previous run settings were preserved as a snapshot in `aurora_v2.maintenance_repair_backups` for recovery; restoring the old Qwen settings would **not** be appropriate without explicit user approval.

No external LLM or pretrained Qwen model was used in the native heartbeat, and no old memory record was reset.

## Next integration acceptance gates (do not assume passed)

1. **One canonical world perception loop**: read unchanged canonical room state; observe actual combinations of nearby objects as rendered images; reliably answer questions using individual and relational information; record provenance/versioned memory. Test new layouts and both blank/mismatched image controls.
2. **Unified learned motor controller**: use actual recorded self-executed trajectories and physical feedback to train/validate candidate actions. Only after offline simulation confirms collision/safety and genuine visual grounding may it execute and log new world block manipulations in the same canonical run. Do not hardcode a fixed building schedule, pretend visitor clicks are self-action, or reactivate historical Qwen.
3. **Authentic drawing**: allow the neural motor policy to produce original stroke trajectories, record execution and feedback, and test at least one completed drawing originating from Aurora's own policy. No pre-scripted drawings as a substitute.
4. **Grounded story reading**: open existing 12-page books with a learner-controlled, auditable page-turn flow, pair page text with actual page imagery and a small trained neural representation, and test delayed recall, changed-world references, and unknown-vocabulary detection; do not feed book text into a hidden LLM.
5. **Licensed web stories**: permitted, provenance-tracked ingestion of short public-domain/licensed text only once the above works, with tests proving comprehension beyond parroting.
6. **Longitudinal continuity**: validate original 017 memories remain accessible, semantic/visual new experiences recur after restart and sleep-style consolidation, no second Aurora identity or hidden reset, with adversarial regression tests against event order questions.
7. **Deployment gate**: no new default production activation or autonomous recurring training until representative held-out model and real-world action tests pass. Preserve rollback.

The objective is the integrated system, not another numbered experiment.
