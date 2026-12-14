-- A nonverbal neural executive frame is an authentic motor-intent source.
-- English thoughts must NOT be fabricated just to meet a relational schema.
-- Keep all legacy thought-linked motor goals intact.
ALTER TABLE aurora_v2.motor_goals
  ALTER COLUMN source_thought_id DROP NOT NULL;
ALTER TABLE aurora_v2.motor_goals
  ADD CONSTRAINT motor_goal_requires_neural_or_thought_source
  CHECK (
    source_thought_id IS NOT NULL OR (
      source_stimulus_id IS NOT NULL
      AND outcome->>'controller_version'='neural_body_gate_v2'
      AND nullif(outcome->>'source_cognitive_frame_id','') IS NOT NULL
      AND coalesce((outcome->>'neural_nonverbal_decision')::boolean,false)=true
      AND coalesce((outcome->>'viewer_has_motor_authority')::boolean,true)=false
    )
  );
