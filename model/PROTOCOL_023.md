# Aurora Experiment 023 — Middle-School-Level Language + Images

## Objective

Test whether the *existing single Aurora* can progress toward grade 6–8 conversation and image-grounded reasoning without erasing Experiments 017–022 or Supabase memories. "Middle-school level" is a **target and external evaluation criterion**, not a claim of achievement. A few correct questions do not establish grade-level ability.

## Two parallel, separately reported experiments

**A. Aurora-original visual learning:** A new convolutional neural network receives actual 96×96 RGB pixels of rendered graph images, and a recurrent question encoder receives natural-language questions. Neither task identity nor ground-truth heights enter the neural inference input. It learns bar heights, comparisons, differences, and fractions. Train/validation/test partitions use different height combinations. Hold out new question phrasings. Compare normal vision to a blank image and a shuffled image, and require a meaningful visual-information improvement. A success here proves limited diagram understanding, **not** natural-photo understanding or full middle-school conversation.

**B. Transfer-learning feasibility:** As a separate experiment, evaluate [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B), an Apache-2.0 pretrained multimodal model, on a small custom grade 6–8-inspired challenge set. This model already has pretraining and conversation capabilities not acquired by Aurora. Its performance is a *transfer baseline only*, never presented as new native Aurora learning. It would need identity-preserving integration with Aurora's persisted experiences and a versioned adapter/fine-tuning process before any deployment.

## Grade 6–8 evaluation dimensions

1. Reading comprehension: inference, supporting evidence, cause vs correlation, identifying missing information.
2. Mathematics: ratios, fractions, percentages, rates, averages, one-step algebra.
3. Science: water cycles, erosion, ecosystem energy transfer and pollution runoff.
4. Diagrams: bar-chart comparisons, watershed land cover, food chains, seedling survival.
5. Multi-turn dialog: correct facts, later corrections, distractors, and relevance.
6. Unknown information: decline to invent personal facts.
7. Explanations: grounded 2–3 sentence responses; evaluated separately and manually.

The pilot contains 17 fixed, reproducible prompts and six actual raster images. It is **not standardized** and much too small for a confident claim of middle-school equivalence; extend to 100+ unseen passages/images with human scoring before promotion.

## Acceptance gates

- A model must pass tests on fresh passages and images not used for learning, with no answer keys available to the inference request.
- Unseen question wording cannot simply recycle examples used to choose checkpoints.
- Blank and shuffled image ablations must drop image-dependent task accuracy.
- The system should not invent details when history/pixels are missing.
- Track response latency, RAM usage, answer quality, failure rate, actual model-weights provenance and added compute costs.
- Do not replace Aurora's current production model simply because a pretrained transfer baseline does well. Train/verify an Aurora-specific neural adaptation first.
- Do not silently upload user webcam frames or private conversations as training data. Training on such data requires an explicit, separate consent flow.

## Continuity and technical constraints

- Keep the original visual checkpoint (017), trained scene reasoning (021), conversational network (022), and existing Supabase tables intact.
- Preserve one identity and one shared conversation history. A larger language/vision backbone may serve as a **subsystem** within that Aurora rather than a new person.
- Railway currently uses one CPU worker. A 0.8B multimodal model may exceed its available memory or latency budget. Measure first and do not promise automatic live deployment.
- Existing periodic 15-minute experiments remain as previously configured. Running a full pretrained multimodal training cycle every 15 minutes would be wasteful and may require dedicated GPU hardware.

## Scientific honesty

Reusing a pretrained LLM will make responses fluent more quickly, but borrowed world knowledge is not evidence that Aurora's native model independently learned all of it. The new native RGB visual task is a useful component, but not a shortcut to human developmental equivalence.
