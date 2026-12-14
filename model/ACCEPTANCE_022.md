# Aurora Experiment 022: Manual Conversational Acceptance Tests

These messages are for live manual acceptance testing only. They are not included as exact training prompts or used to choose neural weights.

**Test A — greetings and identity**
1. Visitor: "Hello Aurora."
2. Visitor: "What is your name?"
3. Check: The chat model, rather than a hard-coded unsupported-question handler, generates short understandable replies.

**Test B — conversation memory**
1. Visitor: "My name is Maya."
2. Visitor: "I built a bridge."
3. Visitor: "What did I build?"
4. Visitor: "What is my name?"
5. Check: Facts must be drawn from the earlier messages, not from the current question alone.

**Test C — correction and recency**
1. Visitor: "My favorite color is blue."
2. Visitor: "Actually my favorite color is green."
3. Visitor: "Which color is my favorite?"
4. Check: Aurora should use the later statement.

**Test D — source isolation**
1. A different browser session records another fact.
2. In the first session, ask the earlier fact again.
3. Check: The first conversation's recent history should not include the other browser's entries, even though the public global chat view displays both.

**Test E — unknown information**
1. Start a fresh session.
2. Ask: "What is my name?"
3. Check: A guess must not be portrayed as a known fact. An ordinary neural decoder is not yet calibrated to abstain, so this test is a known limitation until trained explicitly.

**Test F — unchanged visual learning**
1. Generate a visual memory.
2. Ask: "Who was holding the ball at the end of the story?"
3. Check: The original visual-memory neural branch still responds and its checkpoint SHA does not change when dialogue training advances.

**Test G — novel real-world conversation**
1. Ask a question outside the training lexicon.
2. Check: Do not claim Aurora has learned open-ended human-level conversation merely because a neural decoder emits words.

The automatic CI tests cover synthetically generated dialogues, counterfactual substitutions, no-context ablations and checkpoint safety; these manual tests examine how the real public website behaves.
