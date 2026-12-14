# Experiment 025 — Aurora's first fifty visual lessons

This is a **one-time training experiment** on the existing Aurora codebase. No additional pretrained LLM or new Aurora identity is created. The previous Experiment 017/024 weights and Supabase memory remain untouched.

## The lesson set

**50 original illustrated scenes** show the same recognizable silhouette of Aurora (black preteen hoodie/jeans figure with rounded hair) with balls, cups, books, blocks, fruit, toy cars, and other objects. Scenes progress through colors, two-object comparisons, counting, positions, actions, self-in-scene, and change over time.

The exact illustrated scenes and labels are created by `model/visual_lessons_025.py`. The 50 lessons have 112 ground-truth teaching questions and multiple captions. Training material includes 50 canonical images, 200 varied training illustrations, and 100 withheld render variations. **No words or answer labels are printed into the image pixels.**

![One red ball and Aurora](lessons_025/images/aurora_01_canonical_00.png)
![Red ball and yellow cup](lessons_025/images/aurora_11_canonical_00.png)
![Counting green blocks](lessons_025/images/aurora_24_canonical_00.png)
![Aurora holding the red ball](lessons_025/images/aurora_41_canonical_00.png)

## Native lightweight mental imagery

`model/lesson_net_025.py` is a compact neural model trained from scratch. It compresses each RGB illustration to **16 × 96** visual codes, attends to those codes based on the user's question, and generates answer words from the selected visual representation. Its approximately **153,000 trainable parameters** are not the size of Aurora's entire brain. This 025 representation has the same storage shape as the 017 memory codes but **not yet a verified common feature basis**; direct mixing of the checkpoints would be incorrect.

The original Aurora 017/024 memories and production chat are **not replaced** by this research candidate.

## Scientific acceptance checks

`model/train_lessons_025.py` trains on those illustrations, but also tests questions against held-out renders, blank images, and mismatched images. Its results are archived in `model/reports/metrics_025.json`. A high accuracy score by itself is NOT proof of visual understanding when questions can be answered from text patterns.

`model/train_counterfactual_025.py` continues the **same** 025 model on 2,200 newly rendered image scenarios with genuinely different contents for otherwise identical questions (for example, a red ball versus a yellow ball). It independently tests 600 scenes and compares normal, blank and wrong-image accuracy. Its report is saved in `model/reports/metrics_025b.json` after completion.

The 025-B experimental acceptance gate requires both improved balanced-image answers and a clear drop with absent or mismatched images; otherwise the previous checkpoint remains the reliable research baseline. **Neither model becomes the production chat language model automatically.**

## Reproducibility

- [50-lesson generation and image files](visual_lessons_025.py)
- [Compact imagery-to-language neural architecture](lesson_net_025.py)
- [Initial visual training](train_lessons_025.py)
- [Counterfactual retraining](train_counterfactual_025.py)
- [First GitHub Actions run](../../actions/workflows/experiment-025-lessons.yml)
- [Visual grounding training](../../actions/workflows/experiment-025b-grounded.yml)

Only the 50 canonical PNGs and dataset manifest are versioned in GitHub; the full 350 renderings plus evaluated weights are also saved in each Action's downloadable artifact. No recurring schedule is added as part of Experiment 025.
