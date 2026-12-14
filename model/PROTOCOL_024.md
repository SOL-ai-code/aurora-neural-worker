# Aurora Experiment 024 — Mental imagery must drive language

## Non-negotiable architecture

Aurora must not be replaced with another pretrained LLM. This project uses her frozen Experiment 017 neural visual encoder and trains new compact neural modules from her own visual experiences and paired language examples. No Qwen, GPT, or Hugging Face language weights are imported.

The intended process is **language or vision → compact mental imagery → associative retrieval → small trainable word generation**. In particular, a separate text-only response model must not be mistaken for mental-image-based learning.

## Components

**Original visual experience**: Aurora 017 visual checkpoint SHA-256 f4f7feabd6be733ffe553c9bf83e9332edde1a1b5727bad6f668cf7e50acf684. It yields a 16-step sequence of 96-dim neural visual codes per synthetic episode: 48 action features plus 48 state features. It remains frozen and still contributes weights to the total deployed system.

**024-A, mental memory → language**: 90,146 NEW trainable weights. A GRU indexes the visual timeline, question-guided attention retrieves a latent image, and a small recurrent decoder generates response tokens from that retrieved representation. Relative to the 1,150,782-weight text-only 023 student, this is a 92.2% reduction in trainable language-head weights. It does not by itself achieve general language competence.

**024-B, words → mental image**: 19,408 NEW trainable weights. Supervised pairs of language captions and Aurora-generated visual panels teach an encoder to evoke the original 48-dimensional image code. The heldout test compares an unfamiliar caption with four actual neural images; a mismatched-caption control must perform substantially worse. The word-to-image model does not contain external pretrained LLM weights.

**024-C, temporal reasoning repair**: The same 90,146-weight model is trained on original versus reordered visual scenes. A candidate requires better accuracy and changed-answer consistency on independent images/questions; failed candidates are archived, never silently promoted.

**024-D, unified language pathway**: The trained 024-B language-to-image encoder is frozen. A sentence about a depicted event evokes 48-dim image features; unavailable 48-dim visual state features are explicitly marked as zero. The 024-A language model is trained to retrieve either original pictured experiences or these word-evoked experiences using ONE shared neural generator, not a text-only fallback.

The combined NEW learned modules have 109,554 parameters (90,146 + 19,408). This excludes the preexisting frozen 017 visual encoder and any persistent-memory storage; do not misrepresent the figure as all of Aurora's weights.

## Research tests and limitations

Each experiment must hold out different story seeds and unfamiliar question wording, measure performance against blank visual memory and mismatched episodes, preserve event-order checks, and publish negative findings.

All 024 stages currently use only a synthetic world of three characters, two objects and three locations. These are research tests of compact image-based representations and do NOT establish open conversation or human middle-school-level comprehension.

Aurora remains a single continuous experimental system. Keep Supabase episode/chat memories and existing live checkpoints intact. Do not ingest public conversations as training examples without explicit permission. Do not automatically promote a checkpoint to the live chat unless tests prove a meaningful improvement without destructive regressions.

The previously scheduled text-only 022 learning loop is not faithful to this design. Future recurring training should use the 024 mental-imagery architecture and preserve a versioned research checkpoint until it is ready for live promotion.
