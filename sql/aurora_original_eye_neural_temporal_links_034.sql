-- Experiment 034: connect authentic original-eye sensory episodes to
-- independently recorded 128-channel neural cycles and self-initiated actions.
-- TEMPORAL association, never a claim that an image contains a target object.
-- This cannot command her body or alter original cognitive/autobiographical data.
CREATE TABLE IF NOT EXISTS aurora_v2.visual_neural_links_034 (
  observation_id bigint PRIMARY KEY
    REFERENCES aurora_v2.visual_observations_031(id) ON DELETE RESTRICT,
  run_id uuid NOT NULL REFERENCES aurora_v2.runs(id),
  model_basis text NOT NULL DEFAULT 'aurora034_temporal_original_eye_v1'
    CHECK (model_basis='aurora034_temporal_original_eye_v1'),
  neural_cycle_id bigint NULL
    REFERENCES aurora_v2.native_heartbeat_cycles(id),
  motor_goal_id bigint NULL REFERENCES aurora_v2.motor_goals(id),
  neural_offset_seconds double precision NULL
    CHECK (neural_offset_seconds BETWEEN 0 AND 120),
  motor_offset_seconds double precision NULL
    CHECK (motor_offset_seconds BETWEEN 0 AND 1200),
  eye_yaw_radians double precision NULL,
  motor_goal text NULL,
  source_verified boolean NOT NULL DEFAULT true
    CHECK (source_verified=true),
  target_visually_recognized boolean NOT NULL DEFAULT false
    CHECK (target_visually_recognized=false),
  joined_by text NOT NULL DEFAULT 'independent_timestamps_only'
    CHECK (joined_by='independent_timestamps_only'),
  created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS visual_neural_034_run_recent
 ON aurora_v2.visual_neural_links_034 (run_id,observation_id DESC);
ALTER TABLE aurora_v2.visual_neural_links_034 ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON aurora_v2.visual_neural_links_034 FROM PUBLIC,anon,authenticated;

CREATE OR REPLACE FUNCTION aurora_v2.link_original_eye_to_neural_time_034(
  p_dry_run boolean DEFAULT true
) RETURNS jsonb
LANGUAGE plpgsql
SET search_path TO ''
AS $fn$
DECLARE
  v_run CONSTANT uuid := 'bd873088-c812-4392-9098-ba608f3a338a'::uuid;
  v_added integer:=0;
  v_total integer:=0;
  v_neural integer:=0;
  v_motor integer:=0;
  rec record;
BEGIN
  IF NOT pg_try_advisory_xact_lock(41034,1) THEN
    RETURN jsonb_build_object('status','busy');
  END IF;
  FOR rec IN
    SELECT o.id observation_id,o.run_id,o.captured_at,o.eye_pose,
      c.id neural_cycle_id,
      extract(epoch FROM (o.captured_at-c.created_at))::double precision
        neural_offset_seconds,
      g.id motor_goal_id,g.goal_kind,
      extract(epoch FROM (o.captured_at-g.created_at))::double precision
        motor_offset_seconds
    FROM aurora_v2.visual_observations_031 o
    LEFT JOIN LATERAL (
      SELECT n.id,n.created_at
      FROM aurora_v2.native_heartbeat_cycles n
      WHERE n.run_id=o.run_id AND n.created_at<=o.captured_at
        AND n.created_at>=o.captured_at-interval '2 minutes'
        AND cardinality(n.neural_state)=128
      ORDER BY n.created_at DESC,n.id DESC LIMIT 1
    ) c ON true
    LEFT JOIN LATERAL (
      SELECT m.id,m.goal_kind,m.created_at
      FROM aurora_v2.motor_goals m
      WHERE m.run_id=o.run_id AND m.created_at<=o.captured_at
        AND m.created_at>=o.captured_at-interval '20 minutes'
        AND m.origin='self_initiated'
        AND m.outcome->>'controller_version'='neural_body_gate_v2'
        AND m.status='completed'
      ORDER BY m.created_at DESC,m.id DESC LIMIT 1
    ) g ON true
    WHERE o.run_id=v_run
      AND o.source='actual_original_threejs_head_eye_camera'
    ORDER BY o.id ASC
  LOOP
    v_total:=v_total+1;
    IF rec.neural_cycle_id IS NOT NULL THEN v_neural:=v_neural+1; END IF;
    IF rec.motor_goal_id IS NOT NULL THEN v_motor:=v_motor+1; END IF;
    IF NOT p_dry_run THEN
      INSERT INTO aurora_v2.visual_neural_links_034
       (observation_id,run_id,neural_cycle_id,motor_goal_id,
        neural_offset_seconds,motor_offset_seconds,
        eye_yaw_radians,motor_goal)
      VALUES(rec.observation_id,v_run,rec.neural_cycle_id,rec.motor_goal_id,
             rec.neural_offset_seconds,rec.motor_offset_seconds,
             (rec.eye_pose->>'yaw')::double precision,rec.goal_kind)
      ON CONFLICT(observation_id) DO NOTHING;
      IF FOUND THEN v_added:=v_added+1; END IF;
    END IF;
  END LOOP;
  RETURN jsonb_build_object(
    'experiment','034',
    'status',CASE WHEN p_dry_run THEN 'dry_run_only' ELSE 'indexed_temporal_links' END,
    'source','one_original_aurora_genuine_head_eye',
    'observations',v_total,'fresh_neural_cycles',v_neural,
    'preceding_original_motor_goals',v_motor,'new_links',v_added,
    'association_only_not_visual_recognition',true,
    'supervision_from_object_properties',false,
    'original_neural_weights_changed',false,
    'original_autobiographical_memories_changed',false,
    'body_motor_commands_issued',0);
END;
$fn$;
REVOKE ALL ON FUNCTION aurora_v2.link_original_eye_to_neural_time_034(boolean)
 FROM PUBLIC,anon,authenticated;
