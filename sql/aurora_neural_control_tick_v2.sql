-- The only scheduled Aurora brain/body loop. No extra run or clock-driven
-- animation. The old neural heartbeat supplies 128-channel sensory state;
-- this handoff physically executes only a winning neural motor intention.
CREATE OR REPLACE FUNCTION aurora_v2.neural_control_tick_v2(
  p_dry_run boolean DEFAULT true
) RETURNS jsonb
LANGUAGE plpgsql
SET search_path TO ''
AS $fn$
DECLARE v_sense jsonb; v_body jsonb;
BEGIN
  IF p_dry_run THEN
    v_sense:=aurora_v2.native_heartbeat_v1(true,false);
    v_body:=aurora_v2.neural_body_gate_v2(true);
  ELSE
    -- Disable old direct pick-up/put-down executor. It ignored articulated
    -- navigation. New goals are processed by the original physical body.
    v_sense:=aurora_v2.native_heartbeat_v1(false,false);
    v_body:=aurora_v2.neural_body_gate_v2(false);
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
$fn$;
REVOKE ALL ON FUNCTION aurora_v2.neural_control_tick_v2(boolean)
  FROM PUBLIC, anon, authenticated;
