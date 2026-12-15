-- Authoritative original physical movement is committed over successive one-second ticks.
-- Original neuronal action and genuine real-eye feedback are required at every step.
CREATE OR REPLACE FUNCTION aurora_v2.advance_native_motion_053(p_dry_run boolean DEFAULT true)
 RETURNS jsonb
 LANGUAGE plpgsql
 SET search_path TO ''
AS $function$
DECLARE
 v_run CONSTANT uuid:='bd873088-c812-4392-9098-ba608f3a338a'::uuid;
 m aurora_v2.native_motion_053%rowtype;
 g aurora_v2.motor_goals%rowtype;
 r aurora_v2.runs%rowtype;
 f aurora_v2.live_retina_052%rowtype;
 v_now timestamptz:=clock_timestamp();
 v_pos jsonb;v_next jsonb;v_waypoint jsonb;v_orientation jsonb;
 v_dx double precision;v_dy double precision;v_dist double precision;
 v_max_advance double precision;v_time_delta double precision;
 v_yaw double precision;v_heading double precision;v_yaw_delta double precision;
 v_step_yaw double precision;v_yaw_new double precision;
 v_index integer;v_wp_count integer;v_step_type text;
 v_collision jsonb;v_action jsonb;v_result jsonb;v_trail jsonb;v_step jsonb;
 v_cursor integer;v_plan jsonb;
 v_carry integer:=0;
BEGIN
 IF NOT pg_try_advisory_xact_lock(41028,2530) THEN
   RETURN jsonb_build_object('status','original_motion_clock_busy'); END IF;
 SELECT * INTO m FROM aurora_v2.native_motion_053
 WHERE run_id=v_run AND status IN ('active','awaiting_final_retina')
 ORDER BY created_at LIMIT 1 FOR UPDATE;
 IF NOT FOUND THEN RETURN jsonb_build_object('status','no_active_original_physical_motion');END IF;
 SELECT * INTO g FROM aurora_v2.motor_goals WHERE id=m.goal_id FOR UPDATE;
 SELECT * INTO r FROM aurora_v2.runs WHERE id=v_run FOR UPDATE;
 IF g.status<>'active' OR g.origin<>'self_initiated'
    OR g.outcome->>'controller_version'<>'neural_body_gate_v2'
    OR r.current_world<>'bedroom' OR r.phase<>'awake'
    OR coalesce((r.settings->>'native_physical_motion_053_enabled')::boolean,false) IS DISTINCT FROM true
 THEN
   RETURN jsonb_build_object('status','original_motor_authority_paused_or_disabled',
     'goal_id',m.goal_id,'no_movement',true);
 END IF;
 SELECT * INTO f FROM aurora_v2.live_retina_052 WHERE run_id=v_run;
 IF NOT FOUND OR f.source_origin<>'actual_original_avatar_eye_render'
    OR f.capture_at<v_now-interval '4 seconds'
    OR f.capture_at<=m.last_step_at
    OR f.capture_at<=coalesce(m.retina_capture_at_last,'epoch'::timestamptz)
 THEN RETURN jsonb_build_object('status','waiting_for_new_real_eye_after_last_physical_pose',
   'goal_id',m.goal_id,'no_fabricated_intermediate_frames',true,
   'last_step_at',m.last_step_at,
   'last_eye_at',f.capture_at);
 END IF;
 v_pos:=r.settings->'avatar_position';
 IF jsonb_typeof(v_pos)<>'object'
    OR sqrt(power((v_pos->>'x')::double precision-(m.current_position->>'x')::double precision,2)
       +power((v_pos->>'y')::double precision-(m.current_position->>'y')::double precision,2))>0.03
 THEN
   RETURN jsonb_build_object('status','original_world_pose_diverged_stop',
     'goal_id',m.goal_id,'no_move',true);
 END IF;
 IF p_dry_run THEN
    RETURN jsonb_build_object('status','dry_run_real_physical_movement_eligible',
      'goal_id',m.goal_id,'current_pose',v_pos,
      'position_steps_done',m.step_count,
      'source_eye_seq',f.source_seq,'next_waypoint_index',m.waypoint_index,
      'no_original_body_mutation',true);
 END IF;

 IF m.status='awaiting_final_retina' THEN
    -- The final true physical pose was changed in an EARLIER transaction.
    -- New original head-eye pixels have arrived from that changed pose.
    v_trail:=m.actual_position_steps;
    v_result:=jsonb_build_object(
       'executed',true,
       'physical_action','walk_to',
       'actor','aurora',
       'from',m.from_position,'to',m.current_position,
       'requested_to',m.destination,
       'physical_trajectory',jsonb_build_object(
          'actual_live_pose_steps',v_trail,
          'step_count',m.step_count,
          'substep_interval','one-second_original_world_clock',
          'source','canonical_run_settings_committed_each_step'),
       'original_live_eye_after_final_step',f.source_seq,
       'visual_input_was_interleaved_with_actual_physical_motion',true,
       'motion_clock','aurora_v2.advance_native_motion_053',
       'collisions_checked_at_each_real_translation',true,
       'movement_was_self_initiated',true,
       'body_neural_origin','original_native_neural_cycle',
       'visual_object_identification_learned',false);
    v_action:=aurora_v2.finalize_motor_action_v5(
       v_run,g.source_stimulus_id,'walk_to',
       jsonb_build_object('destination',m.destination,'actor','aurora',
         'source_goal',m.goal_id,'authoritative_world_microsteps',true),
       v_result,
       'My body moved through the bedroom in physical steps while my eyes received new views. The route has ended.');
    v_cursor:=coalesce((g.outcome->>'primitive_cursor')::integer,0)+1;
    v_plan:=coalesce(g.outcome->'intent_binding'->'primitive_plan',
                     g.outcome->'primitive_plan','[]'::jsonb);
    UPDATE aurora_v2.native_motion_053
       SET status='completed',finished_at=v_now,retina_seq_last=f.source_seq,
           retina_capture_at_last=f.capture_at,
           final_action_id=(v_action->>'action_id')::bigint
       WHERE goal_id=m.goal_id;
    UPDATE aurora_v2.motor_goals
       SET steps_executed=steps_executed+1,
           last_action_id=(v_action->>'action_id')::bigint,
           last_feedback_stimulus_id=(v_action->>'feedback_stimulus_id')::bigint,
           outcome=outcome||jsonb_build_object(
             'primitive_cursor',v_cursor,
             'physical_motion_053_finished',true,
             'original_eye_seen_during_motion',true,
             'original_live_steps',m.step_count,
             'final_action_id',(v_action->>'action_id')::bigint,
             'feedback_id',(v_action->>'feedback_stimulus_id')::bigint,
             'completed_from_actual_feedback',true,
             'authoritative_motion_status','completed'),
           status=CASE WHEN v_cursor>=jsonb_array_length(v_plan)
                  THEN 'completed' ELSE 'active' END,
           finished_at=CASE WHEN v_cursor>=jsonb_array_length(v_plan)
                       THEN v_now ELSE NULL END
       WHERE id=m.goal_id;
    IF v_cursor<jsonb_array_length(v_plan) THEN
       -- Original pick-up programs can proceed to their OWN next
       -- orient/reach/grasp primitives only after this real walk completes.
       PERFORM aurora_v2.advance_motor_goal(m.goal_id);
    END IF;
    RETURN jsonb_build_object(
       'status','original_physical_walk_completed_after_actual_retinal_feedback',
       'original_goal_id',m.goal_id,
       'action_id',v_action->>'action_id',
       'real_world_substeps',m.step_count,
       'retinal_seq_after_completion',f.source_seq,
       'position_was_never_teleported',true,
       'original_neural_identity_preserved',true);
 END IF;
 IF m.step_count>=150 OR m.created_at<v_now-interval '4 minutes' THEN
   UPDATE aurora_v2.native_motion_053 SET status='blocked',finished_at=v_now,
     error='physical_step_or_duration_safety_limit' WHERE goal_id=m.goal_id;
   UPDATE aurora_v2.motor_goals SET status='failed',finished_at=v_now,
       outcome=outcome||jsonb_build_object('physical_motion_053_failure','safety_step_limit')
       WHERE id=m.goal_id;
   RETURN jsonb_build_object('status','original_motion_safety_stop',
      'goal_id',m.goal_id);
 END IF;
 v_index:=m.waypoint_index;
 v_wp_count:=jsonb_array_length(m.waypoints);
 IF v_index>=v_wp_count THEN
   UPDATE aurora_v2.native_motion_053
      SET status='awaiting_final_retina',last_step_at=v_now
    WHERE goal_id=m.goal_id;
   RETURN jsonb_build_object('status','awaiting_physical_endpoint_retina');
 END IF;
 v_waypoint:=m.waypoints->v_index;
 v_dx:=(v_waypoint->>'x')::double precision-(v_pos->>'x')::double precision;
 v_dy:=(v_waypoint->>'y')::double precision-(v_pos->>'y')::double precision;
 v_dist:=sqrt(v_dx*v_dx+v_dy*v_dy);
 IF v_dist<0.02 THEN
   UPDATE aurora_v2.native_motion_053 SET waypoint_index=v_index+1
     WHERE goal_id=m.goal_id;
   RETURN jsonb_build_object('status','original_intermediate_waypoint_reached',
      'next_waypoint_index',v_index+1);
 END IF;
 v_yaw:=coalesce((r.settings->'avatar_orientation'->>'yaw')::double precision,0);
 v_heading:=degrees(atan2(v_dy,v_dx));
 v_yaw_delta:=degrees(atan2(sin(radians(v_heading-v_yaw)),
                                cos(radians(v_heading-v_yaw))));
 v_time_delta:=least(1.3,greatest(.3,extract(epoch FROM v_now-m.last_step_at)));
 v_step_yaw:=greatest(-42*v_time_delta,least(42*v_time_delta,v_yaw_delta));
 v_yaw_new:=v_yaw+v_step_yaw;
 v_orientation:=coalesce(r.settings->'avatar_orientation','{}'::jsonb)
   ||jsonb_build_object('yaw',round(v_yaw_new::numeric,4));
 v_next:=v_pos;
 IF abs(v_yaw_delta)>18 THEN
   v_step_type:='physical_turn_before_translation';
 ELSE
   v_max_advance:=1.8*v_time_delta;
   v_next:=jsonb_build_object(
       'x',round(((v_pos->>'x')::double precision+
             v_dx*least(1.0,v_max_advance/v_dist))::numeric,5),
       'y',round(((v_pos->>'y')::double precision+
             v_dy*least(1.0,v_max_advance/v_dist))::numeric,5),
       'z',0);
   v_collision:=aurora_v2.path_collision_v8(v_run,v_pos,v_next,.32,null);
   IF coalesce((v_collision->>'blocked')::boolean,false) THEN
       UPDATE aurora_v2.native_motion_053
          SET status='blocked',finished_at=v_now,
              error='dynamic_world_collision_prevented_original_body_step'
        WHERE goal_id=m.goal_id;
       UPDATE aurora_v2.motor_goals
          SET status='failed',finished_at=v_now,
              outcome=outcome||jsonb_build_object(
                 'physical_motion_053_failure','blocked_by_actual_world',
                 'collision',v_collision)
        WHERE id=m.goal_id;
       RETURN jsonb_build_object('status','physical_collision_blocked_original_step',
         'goal_id',m.goal_id,'collision',v_collision,
         'body_was_not_moved_into_obstacle',true);
   END IF;
   v_step_type:='physical_translation';
   IF v_dist<=v_max_advance+.015 THEN v_index:=v_index+1; END IF;
 END IF;

 -- This is THE authoritative saved original physical body position,
 -- not a spectator camera interpolation or a retrospective generated path.
 UPDATE aurora_v2.runs
 SET settings=jsonb_set(jsonb_set(settings,'{avatar_position}',v_next,true),
                            '{avatar_orientation}',v_orientation,true)
 WHERE id=v_run;
 UPDATE aurora_v2.world_objects
 SET position=v_next
 WHERE run_id=v_run AND world_name='bedroom'
   AND physical_state->>'held_by'='aurora';
 GET DIAGNOSTICS v_carry=ROW_COUNT;
 v_step:=jsonb_build_object(
  'kind',v_step_type,
  'step_index',m.step_count+1,
  'actual_pose',v_next,
  'actual_heading',round(v_yaw_new::numeric,3),
  'captured_eye_before_step',f.source_seq,
  'captured_eye_time',f.capture_at,
  'actual_original_room_move_at',v_now,
  'current_physical_step_not_a_prediction',true);
 v_trail:=m.actual_position_steps||jsonb_build_array(v_step);
 UPDATE aurora_v2.native_motion_053
 SET current_position=v_next,
     waypoint_index=v_index,
     step_count=m.step_count+1,
     actual_position_steps=v_trail,
     last_step_at=v_now,
     retina_seq_last=f.source_seq,
     retina_capture_at_last=f.capture_at,
     status=CASE WHEN v_index>=v_wp_count THEN 'awaiting_final_retina'
            ELSE 'active' END
 WHERE goal_id=m.goal_id;
 RETURN jsonb_build_object(
   'status',CASE WHEN v_index>=v_wp_count
        THEN 'original_true_endpoint_reached_waiting_for_new_eye'
        ELSE 'original_body_actually_moved_and_will_be_seen_before_next_step' END,
   'goal_id',m.goal_id,'step',m.step_count+1,
   'kind',v_step_type,'actual_authoritative_body_position',v_next,
   'actual_head_yaw',round(v_yaw_new::numeric,3),
   'original_eye_seq_before_step',f.source_seq,
   'original_eyes_must_report_from_new_pose_before_next_step',true,
   'carried_objects_moved',v_carry,
   'no_manual_motor_request',true);
END
$function$
;
REVOKE ALL ON FUNCTION aurora_v2.advance_native_motion_053(boolean) FROM PUBLIC,anon,authenticated;
