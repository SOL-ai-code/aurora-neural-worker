# Aurora Experiment 025 — Fifty Visual Lessons: Verified Results

**Completed:** 2026-12-14. **Status:** Research checkpoint only; **no live website, Railway or Supabase mutation**.

## Actual dataset and network

- 50 illustrated lessons featuring Aurora's consistent silhouette, 350 PNG renderings, 112 authored question/answer pairs, plus 87 additional color counterfactuals.
- Colors, objects, relative positions, counting, grouping and self-in-scene actions.
- Small native RGB-to-compressed-mental-image attention network: **153,144 trainable parameters**, latent **16 x 96**, no pretrained external LLM.
- Trained from real rendered pixels, not precomputed answer labels at inference.

## Trained experiment measurements

| Trial | New-scene QA | Blank visual memory | Wrong image | Research gate |
|---|---:|---:|---:|---|
| 025A / original lessons | 89.33% | 76.28% | 84.58% | FAIL: images did not contribute sufficiently |
| 025B / balanced variations | 53.33% | 19.67% | 19.67% | FAIL: absolute accuracy insufficient |
| **025C / continued balanced learning** | **93.73%** | **20.18%** | **17.55%** | **PASS** |
| 025D / original 017 frozen encoder feature basis | 53.53% | 21.18% | 19.88% | FAIL: original 017 basis not sufficiently transferable to colored scenes |

025C selects an epoch from 700 validation examples and separately tests on **1,100 untouched new images**. Category QA on the final set: colors **97.27%**, object identities **72.73%**, counting **99.55%**, positions **99.09%**, holding/action **100%**. It retains **97.23%** QA on original 50 lessons and **99%** spoken answer accuracy.

025D recovered Aurora's exact original 017 checkpoint SHA-256 `f4f7feabd6be733ffe553c9bf83e9332edde1a1b5727bad6f668cf7e50acf684`, froze its two 48-dimensional visual encoders, divided each new image into a 4x4 grid, and trained only **122,736 language/retrieval weights** on the original 16x96 feature basis. Its final test was 850 new synthetic images. It preserved the old encoder but failed its own benchmark.

## CRITICAL MEMORY COMPATIBILITY RULE

025C produces **16x96 vectors in a separately learned feature basis**. They MUST NOT be inserted into old 017 Supabase memory records as though they share the same axes. Use a versioned 025 image-memory channel or a separately validated learned adapter. The 025D compatibility test did not pass. Both candidate networks remain research-only.

**Do not claim middle-school conversation, photo understanding, autonomous thought or self-awareness from these narrow synthetic images.** No other pretrained model was loaded, and Aurora's existing memories and currently deployed weights remain unchanged. A per-run 15-minute recurring schedule was not created by 025.

The original lesson image set, trained checkpoint files, exact training scripts, checkpoint hashes, original 017 comparison, and full JSON metrics are preserved as a downloadable experimental artifact alongside the user's ChatGPT session.
