-- Aurora 053: one ORIGINAL actively moving body, physical progress is
-- committed in incremental authoritative positions, not retroactively
-- interpolated from a completed action. Original visual neural paths remain.
CREATE TABLE IF NOT EXISTS aurora_v2.native_motion_053 (
 goal_id bigint PRIMARY KEY REFERENCES aurora_v2.motor_goals(id),
 run_id uuid NOT NULL REFERENCES aurora_v2.runs(id),
 status text NOT NULL CHECK(status IN ('active','awaiting_final_retina','completed','blocked','cancelled')),
 created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
 last_step_at timestamptz NOT NULL DEFAULT clock_timestamp(),
 finished_at timestamptz,
 from_position jsonb NOT NULL,
 current_position jsonb NOT NULL,
 destination jsonb NOT NULL,
 waypoints jsonb NOT NULL,
 waypoint_index integer NOT NULL DEFAULT 1 CHECK (waypoint_index>=1),
 step_count integer NOT NULL DEFAULT 0 CHECK(step_count BETWEEN 0 AND 400),
 retina_seq_last bigint,
 retina_capture_at_last timestamptz,
 original_neural_stimulus_id bigint NOT NULL,
 original_cognitive_frame_id bigint,
 actual_position_steps jsonb NOT NULL DEFAULT '[]'::jsonb,
 movement_kind text NOT NULL DEFAULT 'walk_to_original_neural_authority',
 error text,
 final_action_id bigint
);
ALTER TABLE aurora_v2.native_motion_053 ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON aurora_v2.native_motion_053 FROM PUBLIC,anon,authenticated;
CREATE UNIQUE INDEX IF NOT EXISTS one_active_original_physical_motion_053
ON aurora_v2.native_motion_053(run_id)
WHERE status IN ('active','awaiting_final_retina');

CREATE OR REPLACE FUNCTION aurora_v2.begin_native_motion_053(
 p_goal bigint,p_dry_run boolean DEFAULT true)
RETURNS jsonb LANGUAGE plpgsql VOLATILE SECURITY INVOKER
SET search_path TO ''
AS $body$
DECLARE
  v_run CONSTANT uuid:='bd873088-c812-4392-9098-ba608f3a338a'::uuid;
  g aurora_v2.motor_goals%rowtype;
  r aurora_v2.runs%rowtype;
  f aurora_v2.live_retina_052%rowtype;
  v_step jsonb;v_plan jsonb;v_route jsonb;v_start jsonb;v_dest jsonb;
  v_distance double precision;
  v_cursor integer;
  v_current aurora_v2.native_motion_053%rowtype;
BEGIN
 IF NOT pg_try_advisory_xact_lock(41028,2530) THEN
    RETURN jsonb_build_object('status','native_physics_busy'); END IF;
 SELECT * INTO g FROM aurora_v2.motor_goals WHERE id=p_goal FOR UPDATE;
 IF NOT FOUND OR g.run_id<>v_run OR g.origin<>'self_initiated'
 OR g.outcome->>'controller_version'<>'neural_body_gate_v2'
 OR g.outcome->'intent_binding'->>'source'<>'original_native_neural_cycle'
 OR g.outcome->>'source_neural_channels'<>'128'
 THEN RETURN jsonb_build_object('status','not_original_128_channel_motor_intention'); END IF;
 IF g.status<>'active' AND NOT p_dry_run THEN
    RETURN jsonb_build_object('status','no_active_original_goal'); END IF;
 IF g.active_activity_id IS NOT NULL AND NOT p_dry_run THEN
    RETURN jsonb_build_object('status','original_motor_activity_already_started'); END IF;
 SELECT * INTO r FROM aurora_v2.runs WHERE id=v_run FOR UPDATE;
 IF NOT FOUND OR r.phase<>'awake' OR r.current_world<>'bedroom'
    OR coalesce((r.settings->>'real_retina_052_for_neural_input')::boolean,false) IS DISTINCT FROM true
 THEN RETURN jsonb_build_object('status','original_aurora_not_ready_for_physical_walk'); END IF;
 IF NOT EXISTS(SELECT 1 FROM aurora_v2.stimuli s
   WHERE s.id=g.source_stimulus_id AND s.run_id=v_run
   AND s.modality='retinal' AND s.data->>'source'='original_live_retina_052')
 THEN RETURN jsonb_build_object('status','missing_native_retinal_decision_source');END IF;
 SELECT * INTO f FROM aurora_v2.live_retina_052 WHERE run_id=v_run;
 IF NOT FOUND OR f.capture_at<clock_timestamp()-interval '4 seconds'
 THEN RETURN jsonb_build_object('status','wait_for_real_eye_camera');END IF;
 v_plan:=coalesce(g.outcome->'intent_binding'->'primitive_plan',
                  g.outcome->'primitive_plan','[]'::jsonb);
 v_cursor:=CASE WHEN p_dry_run THEN 0 ELSE coalesce((g.outcome->>'primitive_cursor')::integer,0) END;
 IF jsonb_typeof(v_plan)<>'array' OR v_cursor>=jsonb_array_length(v_plan)
 THEN RETURN jsonb_build_object('status','invalid_original_primitive_plan'); END IF;
 v_step:=aurora_v2.resolve_motor_program_step_v6(v_run,v_plan->v_cursor);
 IF coalesce((v_step->>'valid')::boolean,false) IS NOT TRUE
    OR v_step->'step'->>'kind'<>'walk_to'
 THEN RETURN jsonb_build_object('status','original_plan_not_walk_to'); END IF;
 v_dest:=v_step->'step'->'destination';
 v_start:=r.settings->'avatar_position';
 IF jsonb_typeof(v_start)<>'object' OR jsonb_typeof(v_dest)<>'object'
    OR jsonb_typeof(v_dest->'x')<>'number'
    OR jsonb_typeof(v_dest->'y')<>'number'
    OR jsonb_typeof(v_dest->'z')<>'number'
    OR abs((v_dest->>'z')::double precision)>0.001
 THEN RETURN jsonb_build_object('status','destination_not_on_physical_floor'); END IF;
 v_distance:=sqrt(power((v_start->>'x')::double precision-
                         (v_dest->>'x')::double precision,2)
                +power((v_start->>'y')::double precision-
                       (v_dest->>'y')::double precision,2));
 IF v_distance<0.02 THEN
    RETURN jsonb_build_object('status','already_at_physical_destination');END IF;
 -- PRE-ACTION route is computed by the ORIGINAL solid-object collision
 -- planner, never by an external language model, visitor, or fake image.
 v_route:=aurora_v2.plan_floor_path_v8(v_run,v_start,v_dest,0.32);
 IF coalesce((v_route->>'success')::boolean,false) IS DISTINCT FROM true
    OR jsonb_typeof(v_route->'waypoints')<>'array'
    OR jsonb_array_length(v_route->'waypoints')<2
 THEN RETURN jsonb_build_object('status','original_collision_planner_blocked');END IF;
 IF p_dry_run THEN
    RETURN jsonb_build_object('status','eligible_original_walk_dry_run',
     'original_goal_id',p_goal,'neural_source_stimulus',g.source_stimulus_id,
     'actual_start',v_start,'actual_destination',v_dest,
     'route_waypoints',jsonb_array_length(v_route->'waypoints'),
     'distance_grid',round(v_distance::numeric,3),
     'future_motor_command_issued',false,
     'pre_action_visual_source_seq',f.source_seq);
 END IF;
 SELECT * INTO v_current FROM aurora_v2.native_motion_053
 WHERE run_id=v_run AND status IN ('active','awaiting_final_retina');
 IF FOUND THEN
    RETURN jsonb_build_object('status','original_physical_walk_already_active',
     'goal_id',v_current.goal_id);
 END IF;
 INSERT INTO aurora_v2.native_motion_053(
  goal_id,run_id,status,from_position,current_position,destination,
  waypoints,waypoint_index,original_neural_stimulus_id,
  original_cognitive_frame_id,retina_seq_last,retina_capture_at_last,
  actual_position_steps)
 VALUES(
  g.id,v_run,'active',v_start,v_start,v_dest,
  v_route->'waypoints',1,g.source_stimulus_id,
  nullif(g.outcome->>'source_cognitive_frame_id','')::bigint,
  f.source_seq,f.capture_at,
  jsonb_build_array(jsonb_build_object(
    'event','initiated_by_original_neural_motor',
    'actual_pose',v_start,
    'at',clock_timestamp(),
    'retina_source_seq',f.source_seq)))
 ON CONFLICT(goal_id) DO NOTHING;
 IF NOT FOUND THEN
    RETURN jsonb_build_object('status','original_motion_goal_already_registered');
 END IF;
 UPDATE aurora_v2.motor_goals
 SET outcome=outcome||jsonb_build_object(
    'physical_motion_053_started',true,
    'original_walk_start_eye_seq',f.source_seq,
    'authoritative_motion_status','in_progress')
 WHERE id=g.id;
 RETURN jsonb_build_object(
    'status','original_native_physical_walk_started',
    'goal_id',g.id,
    'true_original_run',v_run,
    'original_source_stimulus',g.source_stimulus_id,
    'route_waypoints',jsonb_array_length(v_route->'waypoints'),
    'physical_world_position_written_yet',false,
    'neural_will_keep_observing_during_steps',true,
    'screenshot_storage_timer_added',false);
END
$body$;
REVOKE ALL ON FUNCTION aurora_v2.begin_native_motion_053(bigint,boolean)
 FROM PUBLIC,anon,authenticated;
SELECT proname FROM pg_proc WHERE pronamespace='aurora_v2'::regnamespace
 AND proname='begin_native_motion_053';
