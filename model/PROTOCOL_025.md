# Experiment 025 — Fifty image lessons with Aurora herself

## Purpose

Train Aurora's *own* compact neural perception and language pathway using visual lessons, as originally proposed: Aurora depicted alongside colored objects, learning color, object identity, size, number, position, actions, and change. No third-party LLM or pretrained vision-language foundation.

## Actual lesson dataset

- 50 original lesson designs, with Aurora's consistent dark-silhouette avatar.
- Seven rendered PNG variants per lesson: one canonical, four training, two held-out: **350 lesson PNG images**.
- Teaching sentences and 112 Q&A pairs in the lesson manifest.
- Additional recolored examples, followed by random balanced counterfactual images, make the *same question* have different answers depending on the pixels.
- Phases: 1–10 colors and single objects, 11–20 comparisons, 21–30 counting, 31–40 spatial relationships, 41–50 self-related actions and scene changes.

## Neural design

The lesson reader is trained from scratch: image pixels -> 16 x 96 compressed image features -> attention from learned question embedding -> answer classes and a trainable recurrent word generator.

It uses approximately **153,144 trainable parameters** for the new lesson network. This is separate from (and does not replace) Aurora's Experiment 017 frozen visual encoder. **Matching 16 x 96 storage dimensions does NOT mean that the learned 025 feature axes are interchangeable with the 017 visual basis.** A separate validated integration step is required before inserting 025 mental vectors into Aurora's existing live memory stream.

## Training stages

- 025-A: all 50 lessons plus recolored variants. Evaluation on held-out renderings and blank/wrong-image controls.
- 025-B: more balanced object/color/count/position/holding scene variants, warm-started from 025-A. Explicitly report the drop in performance when image data is removed.
- 025-C: continue from 025-B with independent training, validation and final-test scene generators. Select an epoch only from validation and old lesson replay; do not inspect the final test for checkpoint selection. Target broad cross-concept generalization, not only memorized image/question combinations.

## Acceptance conditions

The research checkpoint needs >=65% on the truly untouched random-scene final test, >=25-point gap to blank images, >=23-point gap to deliberately wrong images, >=40% in every core task, >=80% original-lesson QA retention, and >=75% spoken-answer generation. Training/validation gains alone do not justify deployment.

## Safety of scientific claims

These images are stylized synthetic illustrations. The learning target is narrow visual language, not free conversation, genuine self-awareness, natural camera understanding or middle-school reading comprehension. Public training data is synthetic; existing Supabase user histories and visual memories are not reset, copied, or used as training data. The model must remain research-only until its original-017 compatibility and live regression checks pass.

No automatic recurring schedule should be added by this experiment.

## 025-D: Return to the exact Aurora 017 visual-feature basis

Recovered the complete original Experiment 017 trained neural worker archive and its frozen PyTorch checkpoint from the user's saved project files. Instead of equating identical [16,96] tensor shapes, use Aurora's **actual saved 017 action and state encoders** on a 4x4 grid of RGB patches from each new lesson image. Each patch passes through the original 017 encoder (48 action features + 48 state features) and produces 16x96 memory in the exact frozen basis. No gradient updates are allowed in the 017 encoders; only the small retrieval/question/speech head is fine-tuned from 025-C. Train/validation/untouched test sets are separated and repeat blank/wrong-image controls. This is a valid basis-compatibility test, although the new bright illustrations are out-of-distribution for the dark comic imagery seen in 017.

Passing 025-C alone cannot justify dropping new feature codes into an existing Supabase episode; integration requires passing 025-D and regression checks on original 017 episodes. This test still does **not** promote to production automatically.
