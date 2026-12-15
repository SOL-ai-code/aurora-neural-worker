-- Experiment 053: reproducible proof that the SAME original neural
-- agent's body occupied distinct physical places over time and real eye
-- exposures entered original neural cognition WHILE those changes occurred.
CREATE OR REPLACE FUNCTION aurora_v2.evaluate_true_embodied_walk_053(
 p_goal bigint)
RETURNS jsonb LANGUAGE plpgsql STABLE SECURITY INVOKER
SET search_path TO ''
AS $body$
DECLARE
 m aurora_v2.native_motion_053%rowtype;
 g aurora_v2.motor_goals%rowtype;
 a aurora_v2.actions%rowtype;
 v_count integer:=0;
 v_translations integer:=0;
 v_neural integer:=0;
 v_distinct_frames integer:=0;
 v_eye_locations integer:=0;
 v_visible_changes integer:=0;
 v_db_labels integer:=0;
 v_valid_preframes integer:=0;
 v_span double precision:=0;
 v_original_regions integer:=0;
 v_result boolean:=false;
BEGIN
 SELECT * INTO m FROM aurora_v2.native_motion_053 WHERE goal_id=p_goal;
 IF NOT FOUND THEN
    RETURN jsonb_build_object('status','no_original_authoritative_motion_record');
 END IF;
 SELECT * INTO g FROM aurora_v2.motor_goals WHERE id=p_goal;
 SELECT * INTO a FROM aurora_v2.actions WHERE id=m.final_action_id;
 SELECT count(*),
        count(*) filter(where x.value->>'kind'='physical_translation'),
        count(*) filter(where x.value ? 'captured_eye_before_step'
          AND (x.value->>'captured_eye_time')::timestamptz
              <=(x.value->>'actual_original_room_move_at')::timestamptz)
 INTO v_count,v_translations,v_valid_preframes
 FROM jsonb_array_elements(m.actual_position_steps) x(value);
 SELECT count(*),
  count(distinct s.data->>'source_seq'),
  count(distinct CONCAT(
   round((s.data->'optical_pose'->>'eye_x')::numeric,3),'|',
   round((s.data->'optical_pose'->>'eye_z')::numeric,3))),
  count(*) filter(where coalesce((s.data->>'visual_change_mad')::double precision,0)>.01),
  count(*) filter(where s.observed_text<>'' OR s.data ? 'observed_objects'),
  greatest(max((s.data->'optical_pose'->>'eye_x')::double precision)
    -min((s.data->'optical_pose'->>'eye_x')::double precision),0)
 INTO v_neural,v_distinct_frames,v_eye_locations,v_visible_changes,v_db_labels,v_span
 FROM aurora_v2.native_heartbeat_cycles c
 JOIN aurora_v2.stimuli s ON s.id=c.stimulus_id AND s.modality='retinal'
 WHERE c.run_id=m.run_id AND c.created_at BETWEEN m.created_at AND m.finished_at
  AND s.data->>'source'='original_live_retina_052'
  AND s.data->>'input_class'='real_pixels_no_object_labels';
 SELECT count(*) INTO v_original_regions
 FROM aurora_v2.neural_regions
 WHERE run_id=m.run_id AND cardinality(activation)=128;
 v_result:=m.run_id='bd873088-c812-4392-9098-ba608f3a338a'::uuid
  AND g.origin='self_initiated'
  AND g.outcome->>'controller_version'='neural_body_gate_v2'
  AND g.outcome->>'source_neural_channels'='128'
  AND g.status='completed' AND m.status='completed'
  AND a.kind='walk_to'
  AND a.world_result->>'visual_input_was_interleaved_with_actual_physical_motion'='true'
  AND v_count=m.step_count+1 AND m.step_count>=5
  AND v_valid_preframes=m.step_count AND v_translations>=3
  AND v_neural>=5 AND v_distinct_frames>=5 AND v_eye_locations>=3
  AND v_visible_changes>=3 AND v_db_labels=0 AND v_span>.2
  AND v_original_regions=7
  AND (a.world_result->>'original_live_eye_after_final_step')::bigint >
      coalesce((m.actual_position_steps->(jsonb_array_length(m.actual_position_steps)-1)->>'captured_eye_before_step')::bigint,-1);
 RETURN jsonb_build_object(
  'experiment','053',
  'passed_authentic_self_initiated_physical_walk_with_original_eye_feedback',v_result,
  'one_original_aurora',m.run_id,
  'native_goal_id',p_goal,'native_goal_status',g.status,
  'physical_motion_status',m.status,
  'first_real_position',m.from_position,
  'last_real_position',m.current_position,
  'actual_body_and_head_steps',m.step_count,
  'physical_translation_steps',v_translations,
  'camera_exposure_before_every_physical_step',v_valid_preframes,
  'native_neural_perceptions_during_activity',v_neural,
  'distinct_head_eye_exposure_sequences',v_distinct_frames,
  'distinct_actual_eye_positions',v_eye_locations,
  'frames_with_real_pixel_change',v_visible_changes,
  'distinct_eye_x_span_metres',round(v_span::numeric,4),
  'oracle_object_names_in_retinal_neural_input',v_db_labels,
  'native_128_channel_regions_preserved',v_original_regions,
  'original_action_id',a.id,
  'real_last_eye_after_endpoint',a.world_result->'original_live_eye_after_final_step',
  'memory_jpegs_saved_every_eye_frame',false,
  'object_recognition_learned_from_pixels_proven',false,
  'other_limbs_physical_smoothing_finished',false,
  'all_human_childlike_visual_learning_complete',false);
END
$body$;
REVOKE ALL ON FUNCTION aurora_v2.evaluate_true_embodied_walk_053(bigint)
 FROM PUBLIC,anon,authenticated;
SELECT aurora_v2.evaluate_true_embodied_walk_053(2148) proof_of_original_walk;
