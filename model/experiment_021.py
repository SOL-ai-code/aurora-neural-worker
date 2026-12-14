"""Aurora Experiment 021: recurring visual-grounded paraphrase curriculum.

No question-to-answer lookup is used during neural inference. These are
supervised question variants for the same 20 synthetic visual-world tasks.
BLIND wording must never be sampled during gradient training or weight
selection. Fresh unseen visual episodes are generated independently each run.
"""
import experiment_020 as previous

TRAIN_MORE = [
 ["identify who kept the ball after all sixteen events ?", "at the last moment who had possession of the ball ?"],
 ["after the events who possessed the book ?", "at the final moment whose book was it ?"],
 ["tell me the earliest character who took the ball ?", "which character first collected the ball ?"],
 ["name the last person who asked about the ball ?", "who most recently inquired about the ball ?"],
 ["name who was asked about the book most recently ?", "which person last received a book inquiry ?"],
 ["at the last event where was the ball resting ?", "name the ball s destination at story end ?"],
 ["what was the book s eventual location ?", "name the spot where the book finished ?"],
 ["which location did cara visit last ?", "where had cara gone most recently ?"],
 ["at ben s last ball question who possessed the ball ?", "who had the ball at the moment ben requested it ?"],
 ["did ada ask for the ball before ben s ball pickup ?", "was ada s ball inquiry earlier than ben taking it ?"],
 ["which item did cara pick up most recently ?", "what was the final thing cara took ?"],
 ["can the pictures show ben s private motivation ?", "does the memory reveal why ben traveled ?"],
 ["what event explains the ball arriving at its last location ?", "what did we observe before the ball reached that place ?"],
 ["who last acquired the ball ?", "at the latest time which character held the ball after taking it ?"],
 ["who took the book most recently ?", "which person was the last book collector ?"],
 ["tell me ada s final location ?", "where did ada end up at the conclusion ?"],
 ["what is ben s location at the last event ?", "where was ben when the story ended ?"],
 ["did ben collect the book at some point ?", "was the book ever taken by ben ?"],
 ["did cara ever collect the ball ?", "was a ball picked up by cara ?"],
 ["who last traveled to another place ?", "who performed the latest movement ?"],
]
BLIND = [
 "after everything who wound up possessing the ball ?",
 "at the finish which character was in possession of the book ?",
 "who was the earliest individual to acquire the ball ?",
 "identify the final speaker requesting the ball ?",
 "who was addressed in the final inquiry about the book ?",
 "where was the ball situated when everything finished ?",
 "which site was the book situated at the end ?",
 "which site did cara visit latest ?",
 "during ben s last inquiry who was carrying the ball ?",
 "was ada s request earlier than the time ben collected the ball ?",
 "which possession did cara acquire latest ?",
 "what unseen desire prompted ben to move ?",
 "explain the observed event that brought the ball to its final site ?",
 "who took possession of the ball at the latest moment ?",
 "who was the latest character to collect the book ?",
 "what place was ada situated in at conclusion ?",
 "which place did ben occupy at completion ?",
 "during the narrative did ben ever acquire the book ?",
 "was the ball at any moment acquired by cara ?",
 "name the individual who relocated most recently ?",
]
TASKS=previous.TASKS
assert len(TRAIN_MORE)==len(BLIND)==TASKS
TRAIN=[list(dict.fromkeys([*previous.TRAIN[t],*TRAIN_MORE[t]])) for t in range(TASKS)]
assert all(BLIND[t] not in TRAIN[t] for t in range(TASKS))
FOCUS=(0,3,4,12,16)
