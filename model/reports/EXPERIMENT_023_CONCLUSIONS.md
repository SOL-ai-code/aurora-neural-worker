# Aurora Experiment 023 — Evaluation and Scientific Conclusions

## Goal

Attempt to advance the *same* Aurora beyond the original 017–022 synthetic visual memory and constrained conversation toward a **grade 6–8 language-and-image comprehension target**, without erasing Supabase chat memories or claiming to have trained a full general-purpose LLM.

**Outcome: The target was NOT met.** Several narrow neural skills improved significantly, but independent grade-level-like questions exposed large generalization deficits.

## Aurora's native learned RGB image network

- Native model: 495,555 parameters, PIL 96x96 RGB bar charts, CNN + GRU question encoder, no pretrained foundation.
- Initial blind question phrasing: **73.52%** aggregate, blank-image 15.24%, shuffled-image 22.76%.
- Detailed weaknesses from that first run: highest-bar **16%**, bar-height subtraction **0%**.
- Experiment 023-B repairs learned question phrasing with additional training: on second withheld question bank, aggregate **94%**, highest-bar **97.33%**, subtraction **100%**, blank-image **20.57%**. The repair reused the original experiment's fixed bar-height holdout partition after inspecting the initial failures, so its validity is narrower than a fully fresh cross-dataset evaluation.
- Actual saved neural checkpoint successfully answered a PNG chart about the tallest blue bar. No images were stored by the inference smoke test.
- Scope: simple charts rendered from the same simulator family; **not real photographs, webcams, general visual reasoning, or 6th–8th grade visual comprehension**.
- Sources: model/reports/metrics_023_vision.json; model/reports/metrics_023b_vision.json.

## Aurora's native conversational expansion

- Warm-started approved Experiment 022 neural language checkpoint. Expanded fixed word vocabulary from **172 to 510**; **1,150,782 parameters**.
- On its synthetic reading, arithmetic, and science curriculum with heldout question phrasing: exact **78.65%**, factual/numeric **66.83%**, blank-passage factual **5.67%**.
- Regression: older 022 dialogue-recall test fell from **71.46% to 67.29%**.
- First curriculum per-task: addition **5.83%**, discount 70.83%, multiplication 75.83%, rate 100%, reading and science template questions 100%.
- **Crucial external-style negative result:** 0/8 automatically scored middle-school-inspired TEXT questions correctly, when full unfamiliar passage and question were presented to the same decoder. It produced unrelated sentences and guessed unknown user names. The six image questions were **unsupported**, because the native language and visual networks are not yet fused for answering arbitrary image questions.
- Lesson: The relatively high curriculum number reflects narrow task families, NOT grade-equivalent language understanding.
- Sources: model/reports/metrics_023_language.json; model/reports/metrics_023_native_grade.json.

## Pretrained multimodal transfer baseline (NOT Aurora native training)

- Open pretrained Qwen/Qwen3.5-0.8B (~853 million parameters) ran on a GitHub Actions CPU runner.
- Completed 17 custom grade6–8-inspired questions, including six PNG graphics and diagram images. Heuristic grade: **78.57% of 14 automatically scored cases**; 3 more need manual review; no guarantee of true correctness on other cases.
- Weaknesses: seedling diagram miscount, partially generated math word problems before final answer, imperfect explanations of causal evidence.
- It self-identified as **Qwen3.5**, confirming this was third-party pretrained knowledge, not spontaneous growth of Aurora.
- This model was **not deployed, not fine-tuned, and not merged into Aurora**.
- Sources: model/reports/metrics_023_transfer.json; model/samples/transfer_023/.

## Engineering conclusions

1. Preserve one Aurora: 017 original visual encoder + existing 021 visual QA + 022 live conversational decoder + Supabase memory. Do not change the production serving model based on this experiment.
2. The native 023 models are useful exploratory components, not replacements for the current live chat.
3. To attain broad reading, math, vocabulary, and image abilities quickly, a pretrained multimodal backbone with a trainable Aurora-specific adapter and retrieved memories is the most plausible route; borrowed world knowledge must remain clearly labeled in every evaluation.
4. Railway's verified current memory limit is **1 GB**. BF16 weights for 0.853B alone require roughly 1.7 GB, excluding activations, vision and context caches, so deployment there needs quantization or increased capacity. Do not change hosting resources automatically.
5. Expand evaluation to hundreds of genuinely unseen passages, diagrams, and real multi-turn conversations; use manual grading for explanations. Preserve exact heldout sets and regressions.
6. Future native learning should prioritize numeric composition, long-turn reference resolution, vocabulary beyond 510 tokens, and a fused visual-text encoder with new real-image data.

**Status: Experiment 023 models and evaluations archived on this research branch. Main production remains Aurora Experiments 021/022.**
