-- Aurora 052: avoid duplicate no-op turns, and do not use metadata
-- color and shape names in neural action scoring under real retina.
-- Physics goal registry remains an unlearned target scaffold.
-- Previous original code: sql/aurora_052_pre_native_retina_original_functions_rollback.sql
CREATE OR REPLACE FUNCTION aurora_v2.neural_body_gate_v2(p_dry_run boolean DEFAULT true)
 RETURNS jsonb
 LANGUAGE plpgsql
 SET search_path TO ''
AS $function$
DECLARE
  v_id constant uuid := 'bd873088-c812-4392-9098-ba608f3a338a'::uuid;
  v_run aurora_v2.runs%rowtype;
  v_cycle aurora_v2.native_heartbeat_cycles%rowtype;
  v_frame aurora_v2.cognitive_frames%rowtype;
  v_object aurora_v2.world_objects%rowtype;
  v_decision jsonb;
  v_candidate text;
  v_kind text;
  v_trial double precision;
  v_dx double precision;
  v_dy double precision;
  v_yaw_error double precision;
  v_current_yaw double precision;
  v_desired_yaw double precision;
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

  -- The 128-channel executive competes over physically possible actions.
  -- A grasp is not feasible while holding an object; evaluate the learned
  -- release candidate against internal reflection on that SAME firing state.
  SELECT count(*) INTO v_held FROM aurora_v2.world_objects
    WHERE run_id=v_id AND physical_state->>'held_by'='aurora';
  IF v_held>1 THEN
     RETURN jsonb_build_object('status','multiple_legacy_objects_held',
        'no_action_forced',true);
  END IF;
  IF v_held=1 THEN
     SELECT * INTO v_object FROM aurora_v2.world_objects
      WHERE run_id=v_id AND physical_state->>'held_by'='aurora'
      ORDER BY id LIMIT 1;
     v_candidate:='put_down';
  ELSE
     SELECT * INTO v_object FROM aurora_v2.world_objects
      WHERE id=v_cycle.world_object_id AND run_id=v_id AND world_name='bedroom';
     v_candidate:='pick_up';
  END IF;
  IF NOT FOUND OR v_object.kind NOT IN ('block','toy','book','puzzle','instrument','crayon') THEN
     RETURN jsonb_build_object('status','visually_grounded_motor_target_missing',
        'no_action_forced',true);
  END IF;
  IF v_candidate='pick_up' AND (
     coalesce(v_object.physical_state->>'held_by','')<>''
     OR coalesce((v_object.physical_state->>'fixed')::boolean,false)) THEN
     RETURN jsonb_build_object('status','grasp_physically_unavailable',
        'no_action_forced',true);
  END IF;
  IF v_candidate='put_down' AND v_object.physical_state->>'held_by'<>'aurora' THEN
     RETURN jsonb_build_object('status','release_physically_unavailable',
        'no_action_forced',true);
  END IF;

  IF v_decision->>'candidate_motor' NOT IN ('pick_up','put_down') THEN
     RETURN jsonb_build_object('status','unlearned_motor_intent',
        'no_scripted_substitute',true);
  END IF;
  -- Every candidate is scored against Aurora's SAME original 128-channel
  -- executive firing. When not carrying an object, her brain may select
  -- approach, orient, reach or grasp; no visitor action or fixed walk script.
  -- Bone/joint coordinates remain the concern of the original IK executor.
  v_dx:=(v_object.position->>'x')::double precision
        -coalesce((v_run.settings->'avatar_position'->>'x')::double precision,5);
  v_dy:=(v_object.position->>'y')::double precision
        -coalesce((v_run.settings->'avatar_position'->>'y')::double precision,10);
  v_current_yaw:=coalesce((v_run.settings->'avatar_orientation'->>'yaw')::double precision,0);
  v_desired_yaw:=degrees(atan2(v_dy,v_dx));
  v_yaw_error:=abs(degrees(atan2(sin(radians(v_desired_yaw-v_current_yaw)),cos(radians(v_desired_yaw-v_current_yaw)))));
  IF v_held=0 THEN
    v_score:=-1e9;
    FOR v_kind IN SELECT unnest(ARRAY['pick_up','walk_to','orient_to','reach_to']::text[])
    LOOP
      IF v_kind='reach_to' AND sqrt(v_dx*v_dx+v_dy*v_dy)>1.65 THEN
        CONTINUE;
      END IF;
      IF v_kind='walk_to' AND sqrt(v_dx*v_dx+v_dy*v_dy)<0.85 THEN
        CONTINUE;
      END IF;
      IF v_kind='orient_to' AND (sqrt(v_dx*v_dx+v_dy*v_dy)<0.1 OR v_yaw_error<7.0)
        THEN CONTINUE; END IF;
      -- Do not mark an in-place turn as valid visual attention when the
      -- target is beneath the real head-camera's achievable viewing cone.
      -- Only applies to physically modeled blocks. This is a mechanical
      -- affordance, not a scripted goal or override of the neural ranking.
      IF v_kind='orient_to' AND v_object.kind='block'
         AND coalesce((aurora_v2.estimate_eye_frustum_033(
                v_id,v_object.id)->>'possible_with_original_bounded_head_joint')::boolean,false)
                IS DISTINCT FROM true
      THEN
        CONTINUE;
      END IF;
      v_trial:=aurora_v2.action_coherence_v3(v_id,v_cycle.stimulus_id,
      CASE WHEN v_decision->>'retinal_source'='original_head_eye_pixel_rgb128_052'
       THEN jsonb_build_object('goal_kind',v_kind,'count','one')
       ELSE jsonb_build_object('goal_kind',v_kind,
        'color',v_object.properties->>'color',
        'shape',v_object.properties->>'shape','count','one') END);
      IF v_trial>v_score THEN
        v_score:=v_trial;
        v_candidate:=v_kind;
      END IF;
    END LOOP;
  ELSE
    v_score:=aurora_v2.action_coherence_v3(v_id,v_cycle.stimulus_id,
      CASE WHEN v_decision->>'retinal_source'='original_head_eye_pixel_rgb128_052'
       THEN jsonb_build_object('goal_kind','put_down','count','one')
       ELSE jsonb_build_object('goal_kind','put_down',
         'color',v_object.properties->>'color',
         'shape',v_object.properties->>'shape','count','one') END);
  END IF;
  v_reflect:=aurora_v2.action_coherence_v3(
     v_id,v_cycle.stimulus_id,
     '{"goal_kind":"continue thinking reflect internally"}'::jsonb);
  IF v_score<=greatest(v_reflect+0.015,0.10) THEN
    RETURN jsonb_build_object('status','neural_decision_to_remain_still',
       'motor_score',v_score,'reflect_score',v_reflect,'no_action_forced',true);
  END IF;
  SELECT count(*) INTO v_goals FROM aurora_v2.motor_goals
    WHERE run_id=v_id AND status IN ('active','pending');
  IF v_goals>0 THEN
    RETURN jsonb_build_object('status','waiting_for_previous_motor_goal',
       'pending_goals',v_goals,'no_action_forced',true);
  END IF;
  SELECT max(created_at) INTO v_previous
    FROM aurora_v2.motor_goals
    WHERE run_id=v_id AND outcome->>'controller_version'='neural_body_gate_v2'
      AND status IN ('active','completed');
  IF v_previous > clock_timestamp()-interval '2 seconds' THEN
    RETURN jsonb_build_object('status','neural_motor_refractory_window',
       'no_action_forced',true);
  END IF;
  -- Do not let a transient physics/IK error trap her motor intent for
  -- ten minutes; retain a short failure backoff instead of forcing a retry.
  SELECT max(created_at) INTO v_previous
    FROM aurora_v2.motor_goals
    WHERE run_id=v_id AND outcome->>'controller_version'='neural_body_gate_v2'
      AND status='failed';
  IF v_previous > clock_timestamp()-interval '90 seconds' THEN
    RETURN jsonb_build_object('status','recent_motor_failure_backoff',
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
  ELSIF v_candidate='put_down' THEN
    v_plan:=jsonb_build_array(
       jsonb_build_object('primitive','release','object_id',v_object.id,
          'destination_ref','avatar_position')
    );
  ELSIF v_candidate='walk_to' THEN
    v_plan:=jsonb_build_array(
       jsonb_build_object('primitive','navigate','object_id',v_object.id)
    );
  ELSIF v_candidate='orient_to' THEN
    v_plan:=jsonb_build_array(
       jsonb_build_object('primitive','orient','object_id',v_object.id)
    );
  ELSIF v_candidate='reach_to' THEN
    v_plan:=jsonb_build_array(
       jsonb_build_object('primitive','reach','object_id',v_object.id)
    );
  ELSE
    RETURN jsonb_build_object('status','motor_not_yet_learned',
       'no_scripted_substitute',true);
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
         AND outcome->>'controller_version'='neural_body_gate_v2') THEN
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
       jsonb_build_object('controller_version','neural_body_gate_v2',
          'intent_binding',v_bound,
          'motor_program_version','general_v6',
          'source_neural_channels',128,'source_cognitive_frame_id',v_frame.id,
          'source_native_cycle_id',v_cycle.id,
          'motor_score',v_score,'reflect_score',v_reflect,
          'neural_nonverbal_decision',true,
           'retinal_input_source',coalesce(v_decision->>'retinal_source','unavailable'),
           'motor_goal_physics_catalog_not_learned_visual_identification',true,
           'visible_object_recognition_demonstrated',false,
          'viewer_has_motor_authority',false,
          'no_second_aurora',true,
          'candidate_motor_set','physical_affordances_neural_scored_v3'))
  RETURNING id INTO v_goal_id;

  UPDATE aurora_v2.cognitive_frames
    SET decision=decision||jsonb_build_object(
      'neural_body_handoff',jsonb_build_object(
        'goal_id',v_goal_id,'goal_kind',v_candidate,
        'physically_feasible',true,
        'motor_score',v_score,'reflect_score',v_reflect,
        'source_original_neural_cycle_id',v_cycle.id,
        'nonverbal_motor_intention',true,
        'viewer_has_motor_authority',false))
  WHERE id=v_frame.id AND run_id=v_id;
  v_advance:=aurora_v2.advance_motor_goal(v_goal_id);
  RETURN jsonb_build_object('status','neural_motor_goal_handed_to_original_body',
       'goal_id',v_goal_id,'cycle_id',v_cycle.id,
       'source_cognitive_frame_id',v_frame.id,
       'goal_kind',v_candidate,'source_neural_channels',128,
       'motor_executor_result',v_advance,
       'no_external_llm',true,'viewer_has_motor_authority',false);
END;
$function$
;
