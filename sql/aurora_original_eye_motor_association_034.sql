-- Experiment 034. Read-only association: actual 3D eye pixels captured
-- after Aurora's OWN verified original 128-channel orient_to action.
-- Diagnostic target/geometry is for evaluation only: NEVER give it to
-- visual encoder or change her original autobiographical or motor memory.
CREATE TABLE IF NOT EXISTS aurora_v2.visual_attention_events_034 (
  id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  run_id uuid NOT NULL REFERENCES aurora_v2.runs(id),
  source_action_id bigint NOT NULL REFERENCES aurora_v2.actions(id),
  motor_goal_id bigint NOT NULL REFERENCES aurora_v2.motor_goals(id),
  neural_cycle_id bigint NOT NULL REFERENCES aurora_v2.native_heartbeat_cycles(id),
  neural_frame_id bigint NOT NULL REFERENCES aurora_v2.cognitive_frames(id),
  original_eye_observation_id bigint NOT NULL REFERENCES aurora_v2.visual_observations_031(id),
  eval_only_target_object_id uuid NOT NULL REFERENCES aurora_v2.world_objects(id),
  captured_at timestamptz NOT NULL,
  motor_action_at timestamptz NOT NULL,
  optical_probe jsonb NOT NULL,
  eye_frame_sha256 text NOT NULL CHECK(eye_frame_sha256 ~ '^[a-f0-9]{64}$'),
  has_target_in_frustum boolean NOT NULL,
  recognized_object boolean NOT NULL DEFAULT false CHECK(recognized_object=false),
  neural_learning_promoted boolean NOT NULL DEFAULT false CHECK(neural_learning_promoted=false),
  cognitive_or_motor_state_mutated boolean NOT NULL DEFAULT false CHECK(cognitive_or_motor_state_mutated=false),
  provenance text NOT NULL DEFAULT 'same_original_neural_action_before_after_eye_capture'
    CHECK(provenance='same_original_neural_action_before_after_eye_capture'),
  created_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE(run_id,source_action_id),
  UNIQUE(original_eye_observation_id),
  CONSTRAINT recorded_after_action CHECK(captured_at>=motor_action_at),
  CONSTRAINT recorded_near_action CHECK(captured_at<=motor_action_at+interval '16 minutes')
);
CREATE INDEX IF NOT EXISTS attention_034_recent
 ON aurora_v2.visual_attention_events_034(run_id,captured_at DESC);
ALTER TABLE aurora_v2.visual_attention_events_034 ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON aurora_v2.visual_attention_events_034 FROM PUBLIC,anon,authenticated;
