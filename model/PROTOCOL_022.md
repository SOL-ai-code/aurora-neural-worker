# Aurora Experiment 022 — Conversation-memory research

The objective is to expand the *existing* Aurora, not replace it with a pretrained assistant or scripted chat responses. Experiment 017's frozen visual encoder and 021's trained visual QA remain. A new autoregressive neural dialogue decoder is trained separately to form sentences from the current utterance and the previous conversation turns.

## Data and supervision

The training examples are **synthetic, human-written grammar patterns assembled into new dialogues**, not user conversations. They include user facts about names, interests, places, pets, games, materials and objects built; greetings and identity; distractors; and corrections ("I used to say X; actually Y"). The model receives the previous turns, then a question, and learns to generate every output token.

Nothing in the inference method consults a hard-coded question-to-response table. The model is still small and narrow; training templates and a fixed vocabulary constrain what it can learn. It is not a general LLM or child-equivalent language learner.

## Evaluation before activation

1. Separate training, validation, and blind-test dialogue generations.
2. Withheld question wording to check generalization outside trained templates.
3. Empty-context ablation to see whether the answers depend on the recorded history.
4. Counterfactual test: change one prior fact and measure whether Aurora changes the answer.
5. Separate accuracy for greeting and identity, plus all eight fact types.
6. Full autoregressive exact-match, rather than teacher-forced token accuracy alone.
7. No changing the live model unless the trained checkpoint loads correctly and the acceptance gates pass.

## Continuity

Supabase persists Aurora's chat records; the worker is stateless about storage. The bridge supplies a bounded, visitor-scoped recent dialogue history. The full history is not automatically a training dataset. Public messages are not allowed to silently rewrite the neural model. Existing visual codes remain intact.

After passing the gate, Experiment 022 may be attached as a *second trained neural subsystem of the same Aurora process*, not a cloned second Aurora. Visual-scene questions continue through the validated 021 visual network. Other short conversational questions use the learned dialogue decoder.

Scheduled 15-minute cycles should eventually alternate or mix visual reasoning and conversation-memory training, with independent model-acceptance checks. The experimental system is not guaranteed to improve in every cycle; a failed candidate must not overwrite the active model.
