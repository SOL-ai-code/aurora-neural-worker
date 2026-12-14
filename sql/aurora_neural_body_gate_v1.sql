-- One Aurora: neural executive -> original articulated body and physics.
-- This controller does not invent intentions, apply viewer commands, or use
-- an external LLM. It accepts only recorded 128-channel original neural
-- competitions and writes native motor goals into the SAME original run.
CREATE OR REPLACE FUNCTION aurora_v2.neural_body_gate_v1(
    p_dry_run boolean DEFAULT true
) RETURNS jsonb
LANGUAGE plpgsql
SET search_path TO ''
AS $fn$
DECLARE
  v_id constant uuid := 'bd873088-c812-4392-9098-ba608f3a338a'::uuid;
  v_run aurora_v2.runs%rowtype;
  v_cycle aurora_v2.native_heartbeat_cycles%rowtype;
  v_frame aurora_v2.cognitive_frames%rowtype;
  v_object aurora_v2.world_objects%rowtype;
  v_decision jsonb;
  v_candidate text;
  v_score double precision;
  v_reflect double precision;
  v_plan jsonb;
  v_bound jsonb;
  v_valid jsonb;
  v_goals bigint;
  v_held bigint;
  v_previous timestamptz;
  v_goal_id bigint;
  v_advance jsonb;
  v_authorized boolean;
BEGIN
  IF NOT pg_try_advisory_xact_lock(41028, 2502) THEN
     RETURN jsonb_build_object('status','busy','no_action_forced',true);
  END IF;
  SELECT * INTO v_run FROM aurora_v2.runs WHERE id=v_id FOR UPDATE;
  IF NOT FOUND THEN
    RAISE EXCEPTION 'Original Aurora does not exist: do not create another run';
  END IF;
  IF v_run.phase<>'awake' OR v_run.current_world<>'bedroom'
     OR coalesce((v_run.settings->>'live_room')::boolean,false)=false
     OR coalesce((v_run.settings->>'native_heartbeat_enabled')::boolean,false)=false
  THEN
    RETURN jsonb_build_object('status','inactive','phase',v_run.phase,
       'no_action_forced',true);
  END IF;

  SELECT * INTO v_cycle
  FROM aurora_v2.native_heartbeat_cycles
  WHERE run_id=v_id
  ORDER BY id DESC LIMIT 1;
  IF NOT FOUND OR v_cycle.created_at < clock_timestamp()-interval '3 minutes' THEN
     RETURN jsonb_build_object('status','no_fresh_neural_cycle',
       'no_action_forced',true);
  END IF;
  IF v_cycle.motor_action_id IS NOT NULL THEN
     RETURN jsonb_build_object('status','cycle_previously_executed',
       'cycle_id',v_cycle.id,'no_duplicate_action',true);
  END IF;
  IF cardinality(v_cycle.neural_state) IS DISTINCT FROM 128 THEN
    RETURN jsonb_build_object('status','missing_128_channel_neural_output',
       'no_action_forced',true);
  END IF;
  SELECT * INTO v_frame FROM aurora_v2.cognitive_frames
  WHERE id=v_cycle.cognitive_frame_id AND run_id=v_id
    AND trigger_stimulus_id=v_cycle.stimulus_id;
  IF NOT FOUND THEN
    RETURN jsonb_build_object('status','neural_frame_provenance_missing',
       'no_action_forced',true);
  END IF;
  v_decision:=coalesce(v_cycle.neural_decision,'{}'::jsonb);
  IF v_decision->>'decision_type'<>'neural_candidate_competition'
      OR v_decision->>'origin'<>'original_aurora_executive_neural_state'
      OR v_decision->>'representation'<>'native_128_channel_neural_state'
      OR coalesce((v_decision->>'no_external_llm')::boolean,false) IS DISTINCT FROM true
  THEN
    RETURN jsonb_build_object('status','not_original_neural_decision',
       'no_action_forced',true);
  END IF;

  v_candidate:=v_decision->>'candidate_motor';
  IF v_candidate NOT IN ('pick_up','put_down') THEN
    RETURN jsonb_build_object('status','unlearned_motor_intent','requested',v_candidate,
       'no_scripted_substitute',true);
  END IF;
  v_score:=coalesce((v_decision->>'motor_score')::double precision,0);
  v_reflect:=coalesce((v_decision->>'reflect_score')::double precision,0);
  IF v_score <= greatest(v_reflect+0.015,0.10) THEN
    RETURN jsonb_build_object('status','neural_decision_to_remain_still',
       'motor_score',v_score,'reflect_score',v_reflect,'no_action_forced',true);
  END IF;

  SELECT * INTO v_object FROM aurora_v2.world_objects
  WHERE id=v_cycle.world_object_id AND run_id=v_id AND world_name='bedroom';
  IF NOT FOUND OR v_object.kind NOT IN ('block','toy','book','puzzle','instrument','crayon') THEN
    RETURN jsonb_build_object('status','visual_target_missing_or_unsupported',
       'no_action_forced',true);
  END IF;
  SELECT count(*) INTO v_held FROM aurora_v2.world_objects
    WHERE run_id=v_id AND physical_state->>'held_by'='aurora';
  IF v_candidate='pick_up' AND
     (v_held>0 OR coalesce(v_object.physical_state->>'held_by','')<>''
       OR coalesce((v_object.physical_state->>'fixed')::boolean,false))
  THEN
    RETURN jsonb_build_object('status','grasp_physically_unavailable',
       'existing_held_count',v_held,'no_action_forced',true);
  END IF;
  IF v_candidate='put_down' AND
     (v_held<>1 OR v_object.physical_state->>'held_by'<>'aurora') THEN
     RETURN jsonb_build_object('status','release_physically_unavailable',
       'existing_held_count',v_held,'no_action_forced',true);
  END IF;
  SELECT count(*) INTO v_goals FROM aurora_v2.motor_goals
    WHERE run_id=v_id AND status IN ('active','pending');
  IF v_goals>0 THEN
    RETURN jsonb_build_object('status','waiting_for_previous_motor_goal',
       'pending_goals',v_goals,'no_action_forced',true);
  END IF;
  SELECT max(created_at) INTO v_previous
    FROM aurora_v2.motor_goals
    WHERE run_id=v_id AND outcome->>'controller_version'='neural_body_gate_v1';
  IF v_previous > clock_timestamp()-interval '10 minutes' THEN
    RETURN jsonb_build_object('status','neural_motor_refractory_window',
       'no_action_forced',true);
  END IF;

  -- The brain chooses the intention. The existing body executor provides
  -- navigation, inverse kinematics, grip, collision and sensory feedback.
  IF v_candidate='pick_up' THEN
    v_plan:=jsonb_build_array(
       jsonb_build_object('primitive','navigate','object_id',v_object.id),
       jsonb_build_object('primitive','orient','object_id',v_object.id),
       jsonb_build_object('primitive','reach','object_id',v_object.id),
       jsonb_build_object('primitive','grasp','object_id',v_object.id)
    );
  ELSE
    v_plan:=jsonb_build_array(
       jsonb_build_object('primitive','release','object_id',v_object.id,
          'destination_ref','avatar_position')
    );
  END IF;

  v_plan:=aurora_v2.normalize_motor_program_v6(v_plan);
  v_valid:=aurora_v2.resolve_motor_program_step_v6(v_id,v_plan->0);
  IF coalesce((v_valid->>'valid')::boolean,false) IS NOT TRUE THEN
    RETURN jsonb_build_object('status','motor_program_not_physically_resolvable',
       'reason',v_valid,'no_action_forced',true);
  END IF;

  v_authorized:=coalesce((v_run.settings->>'native_motor_enabled')::boolean,false)
      AND coalesce((v_run.settings->>'subconscious_motor_enabled')::boolean,false);
  IF p_dry_run OR NOT v_authorized THEN
    RETURN jsonb_build_object('status','dry_run_or_motor_not_enabled',
       'dry_run',p_dry_run,'motor_enabled',v_authorized,
       'cycle_id',v_cycle.id,'cognitive_frame_id',v_frame.id,
       'source_stimulus_id',v_cycle.stimulus_id,'source_neural_channels',128,
       'goal_kind',v_candidate,'target_object_id',v_object.id,
       'primitive_plan',v_plan,
       'motor_score',v_score,'reflect_score',v_reflect,
       'neural_action_selected',true,'motor_executed',false);
  END IF;

  IF EXISTS(SELECT 1 FROM aurora_v2.motor_goals
       WHERE run_id=v_id AND source_stimulus_id=v_cycle.stimulus_id
         AND outcome->>'controller_version'='neural_body_gate_v1') THEN
     RETURN jsonb_build_object('status','neural_cycle_already_consumed',
       'cycle_id',v_cycle.id,'no_duplicate_action',true);
  END IF;

  v_bound:=jsonb_build_object(
       'target_object_id',v_object.id,'motor_program_version','general_v6',
       'primitive_plan',v_plan,'source','original_native_neural_cycle',
       'source_frame_id',v_frame.id,'neural_cycle_id',v_cycle.id);
  INSERT INTO aurora_v2.motor_goals
       (run_id,source_thought_id,source_stimulus_id,
        goal_kind,target_kind,origin,status,outcome)
  VALUES(v_id,null,v_cycle.stimulus_id,
       v_candidate,v_object.kind,'self_initiated','active',
       jsonb_build_object('controller_version','neural_body_gate_v1',
          'intent_binding',v_bound,
          'motor_program_version','general_v6',
          'source_neural_channels',128,'source_cognitive_frame_id',v_frame.id,
          'source_native_cycle_id',v_cycle.id,
          'motor_score',v_score,'reflect_score',v_reflect,
          'neural_nonverbal_decision',true,
          'viewer_has_motor_authority',false,
          'no_second_aurora',true))
  RETURNING id INTO v_goal_id;

  v_advance:=aurora_v2.advance_motor_goal(v_goal_id);
  RETURN jsonb_build_object('status','neural_motor_goal_handed_to_original_body',
       'goal_id',v_goal_id,'cycle_id',v_cycle.id,
       'source_cognitive_frame_id',v_frame.id,
       'goal_kind',v_candidate,'source_neural_channels',128,
       'motor_executor_result',v_advance,
       'no_external_llm',true,'viewer_has_motor_authority',false);
END;
$fn$;

-- New mutating functions are callable only by trusted database schedulers.
REVOKE ALL ON FUNCTION aurora_v2.neural_body_gate_v1(boolean)
  FROM PUBLIC, anon, authenticated;
