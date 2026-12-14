# Aurora Experiment 020 — research protocol

**Objective.** Continue one Aurora visual-memory model from Experiment 019 without erasing or substituting the live 017 checkpoint. The hypothesis is that supervised recognition of event frames and a learned question-conditioned temporal retriever will improve recall of past requests, recipients, and object possession at a historical time. A character-aware word path and a classifier-conditioned neural word decoder are secondary hypotheses.

## Data separation

The synthetic 16-frame visual world remains unchanged: Ada, Ben, Cara; ball, book; home, park, school. Every new experiment seed is different from Experiment 018 and Experiment 019's previously sampled seeds. Train, validation and test seeds are disjoint. Simulator events and state arrays are ground-truth **training targets only**, never model inference inputs. Test uses only stored-style learned visual codes and text tokens.

The **new** Experiment 020 blind prompt list is not sampled for training or checkpoint selection. The Experiment 019 baseline is tested on the **same** new stories and prompt list. This is a 20-question closed-world evaluation, not third-grade or general-language testing.

## Precommitted comparison

We will report without cherry-picking:

- Exact answer-label accuracy for all 20 tasks, and separately for the 19 nonconstant tasks.
- Mean accuracy on three previously weak questions: last requester of ball (task 3), last recipient of book question (task 4), and who held ball at Ben's last request (task 8).
- Both answers correct for original/reversed event pairs **only** where the true answer changes.
- Performance when memory is blank, last-frame only, or history is reversed.
- Agreement between generated sentence and predicted class, as well as sentence truth accuracy.
- Out-of-vocabulary fraction for the 20 novel blind questions.
- Original source checkpoint digest, new checkpoint digest, selected validation epoch, and all learning-curve values.

The model is a meaningful advancement only if it improves task 3/4/8 and event-order reasoning on the identical blind test without losing overall accuracy. A win on memorized templates alone is not sufficient.

## Honest constraints

This trains a small neural language system against a synthetic simulator. It is **not** learning by webcam observation, not continuously updating production weights from public chats, and not a general-purpose LLM. Existing observations in Supabase are persistent episodic records but are not automatically replayed as labeled gradients. Public web actions cannot directly overwrite Aurora's experiment weights.

The permanent main/live production worker should remain unchanged unless a separate versioned deployment is explicitly verified.
