-- Original Aurora: never issue new motor intention when original live eye did not produce a new neural perception.
-- Reversible source: sql/aurora_053_pre_eye_freshness_original_native_control_tick.sql
CREATE OR REPLACE FUNCTION aurora_v2.neural_control_tick_v2(p_dry_run boolean DEFAULT true)
 RETURNS jsonb
 LANGUAGE plpgsql
 SET search_path TO ''
AS $function$
DECLARE v_sense jsonb; v_body jsonb;
BEGIN
  IF p_dry_run THEN
    v_sense:=aurora_v2.native_heartbeat_v1(true,false);
    v_body:=aurora_v2.neural_body_gate_v2(true);
  ELSE
    -- Disable old direct pick-up/put-down executor. It ignored articulated
    -- navigation. New goals are processed by the original physical body.
    v_sense:=aurora_v2.native_heartbeat_v1(false,false);
    -- A living visual agent must NOT select a fresh physical action from
    -- an old retinal scene when the current real eye stream has stopped.
    -- Continue existing original physical goals through the independent
    -- substep authority; do not create a NEW goal without a new perception.
    IF coalesce((v_sense->>'due')::boolean,false)=true THEN
      v_body:=aurora_v2.neural_body_gate_v2(false);
    ELSE
      v_body:=jsonb_build_object(
        'status','waiting_for_new_retinal_neural_perception',
        'no_new_motor_goal_issued',true,
        'original_motion_substeps_independent',true,
        'stale_last_seen_frame_never_reused_as_new_eyesight',true);
    END IF;
  END IF;
  RETURN jsonb_build_object(
      'identity','one-original-Aurora',
      'neural_perception',v_sense,
      'native_body_handoff',v_body,
      'viewer_authority','read_only',
      'new_agent_created',false,
      'invented_movement',false,
      'dry_run',p_dry_run);
END;
$function$
;
