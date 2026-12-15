-- Aurora experiment 050: event-anchored TRUE eye / native neural temporal pairing.
-- One original Aurora. No motor commands, no generated object labels, no external LLM.
-- The event that REQUESTED the image and the neural state at EXPOSURE are
-- separate times; measured latency prevents mistaking a later view for an immediate outcome.
ALTER TABLE aurora_v2.visual_neural_links_034
 ADD COLUMN IF NOT EXISTS triggering_action_id bigint REFERENCES aurora_v2.actions(id),
 ADD COLUMN IF NOT EXISTS triggering_action_to_exposure_seconds double precision;
ALTER TABLE aurora_v2.visual_neural_links_034
 DROP CONSTRAINT IF EXISTS visual_neural_links_034_joined_by_check;
ALTER TABLE aurora_v2.visual_neural_links_034
 ADD CONSTRAINT visual_neural_links_034_joined_by_check
 CHECK(joined_by IN ('independent_timestamps_only','verified_action_event_and_exposure_neural_050'));
ALTER TABLE aurora_v2.visual_neural_links_034
 DROP CONSTRAINT IF EXISTS visual_neural_links_050_event_lag_check;
ALTER TABLE aurora_v2.visual_neural_links_034
 ADD CONSTRAINT visual_neural_links_050_event_lag_check
 CHECK(triggering_action_to_exposure_seconds IS NULL OR triggering_action_to_exposure_seconds>=0);

CREATE OR REPLACE FUNCTION aurora_v2.pair_verified_eye_event_to_neural_050(p_observation_id bigint)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE SECURITY INVOKER
SET search_path TO ''
AS $aurora$
DECLARE
 v_run CONSTANT uuid:='bd873088-c812-4392-9098-ba608f3a338a'::uuid;
 o aurora_v2.visual_observations_031%rowtype;
 a aurora_v2.actions%rowtype;
 g aurora_v2.motor_goals%rowtype;
 n aurora_v2.native_heartbeat_cycles%rowtype;
 v_action text;
 v_event_lag double precision;
 v_neural_lag double precision;
 v_motor_lag double precision;
 v_count integer;
BEGIN
 SELECT * INTO o FROM aurora_v2.visual_observations_031 WHERE id=p_observation_id AND run_id=v_run;
 IF NOT FOUND THEN RETURN jsonb_build_object('status','not_original_eye'); END IF;
 IF o.source<>'actual_original_threejs_head_eye_camera'
   OR o.eye_pose->>'visual_capture_trigger'<>'verified_original_native_motor_event'
   OR o.eye_pose->>'motor_authority_pose_sync_verified'<>'true'
   OR NOT ((o.eye_pose->>'sensor_pose_sync_version'='original_saved_motor_snapshot_v049'
         AND o.eye_pose->>'motor_authority_snapshot_verified'='true')
        OR (o.eye_pose->>'sensor_pose_sync_version'='original_body_authority_settled_v042'))
 THEN RETURN jsonb_build_object('status','eye_authority_not_verified','observation_id',o.id); END IF;

 v_action:=o.eye_pose->>'original_motor_action_event_id';
 IF v_action IS NULL OR v_action !~ '^[0-9]{1,18}$'
 THEN RETURN jsonb_build_object('status','invalid_original_motor_action_id','observation_id',o.id); END IF;
 SELECT * INTO a FROM aurora_v2.actions
 WHERE id=v_action::bigint AND run_id=v_run AND world_result->>'executed'='true';
 IF NOT FOUND THEN RETURN jsonb_build_object('status','original_motor_action_missing','observation_id',o.id); END IF;
 SELECT * INTO g FROM aurora_v2.motor_goals
 WHERE run_id=v_run AND last_action_id=a.id AND origin='self_initiated'
   AND status='completed' AND outcome->>'controller_version'='neural_body_gate_v2'
   AND outcome->>'source_neural_channels'='128'
 ORDER BY id DESC LIMIT 1;
 IF NOT FOUND THEN RETURN jsonb_build_object('status','motor_event_not_native','observation_id',o.id); END IF;

 v_event_lag:=extract(epoch FROM (o.captured_at-a.created_at));
 v_motor_lag:=extract(epoch FROM (o.captured_at-g.created_at));
 IF v_event_lag<0 OR v_motor_lag<0 OR v_motor_lag>1200
 THEN RETURN jsonb_build_object('status','invalid_exposure_timeline','observation_id',o.id); END IF;

 -- Exact neural activity NEAREST the camera exposure, not a state at the
 -- initiating motor event 42-83 seconds earlier. No false immediacy.
 SELECT * INTO n FROM aurora_v2.native_heartbeat_cycles
 WHERE run_id=v_run AND created_at<=o.captured_at
   AND created_at>=o.captured_at-interval '5 seconds'
   AND cardinality(neural_state)=128
 ORDER BY created_at DESC,id DESC LIMIT 1;
 IF NOT FOUND THEN RETURN jsonb_build_object('status','no_native_neural_cycle_at_exposure',
   'observation_id',o.id,'trigger_delay_seconds',v_event_lag); END IF;
 v_neural_lag:=extract(epoch FROM (o.captured_at-n.created_at));

 INSERT INTO aurora_v2.visual_neural_links_034 (
   observation_id,run_id,neural_cycle_id,motor_goal_id,
   neural_offset_seconds,motor_offset_seconds,eye_yaw_radians,motor_goal,
   model_basis,source_verified,target_visually_recognized,joined_by,
   triggering_action_id,triggering_action_to_exposure_seconds)
 VALUES(
   o.id,v_run,n.id,g.id,
   v_neural_lag,v_motor_lag,(o.eye_pose->>'yaw')::double precision,g.goal_kind,
   'aurora034_temporal_original_eye_v1',true,false,
   'verified_action_event_and_exposure_neural_050',
   a.id,v_event_lag)
 ON CONFLICT(observation_id) DO UPDATE SET
   neural_cycle_id=EXCLUDED.neural_cycle_id,
   motor_goal_id=EXCLUDED.motor_goal_id,
   neural_offset_seconds=EXCLUDED.neural_offset_seconds,
   motor_offset_seconds=EXCLUDED.motor_offset_seconds,
   eye_yaw_radians=EXCLUDED.eye_yaw_radians,
   motor_goal=EXCLUDED.motor_goal,
   joined_by=EXCLUDED.joined_by,
   triggering_action_id=EXCLUDED.triggering_action_id,
   triggering_action_to_exposure_seconds=EXCLUDED.triggering_action_to_exposure_seconds
 WHERE visual_neural_links_034.joined_by='independent_timestamps_only'
   AND visual_neural_links_034.triggering_action_id IS NULL;
 GET DIAGNOSTICS v_count=ROW_COUNT;
 RETURN jsonb_build_object(
   'status',CASE WHEN v_count=1 THEN 'linked_genuine_original_neural_eye' ELSE 'already_linked' END,
   'observation_id',o.id,'triggering_original_action_id',a.id,'original_motor_goal_id',g.id,
   'native_128_channel_cycle_at_exposure',n.id,
   'neural_offset_seconds',v_neural_lag,
   'event_to_eye_lag_seconds',v_event_lag,
   'event_is_not_assumed_immediately_previous',true,
   'visual_object_recognition_proven',false,
   'original_neural_weights_changed',false,
   'original_motor_authority_changed',false);
END
$aurora$;

REVOKE ALL ON FUNCTION aurora_v2.pair_verified_eye_event_to_neural_050(bigint) FROM PUBLIC,anon,authenticated;

CREATE OR REPLACE FUNCTION aurora_v2.auto_link_verified_eye_insert_050()
RETURNS trigger
LANGUAGE plpgsql SECURITY INVOKER
SET search_path TO ''
AS $aurora$
BEGIN
 -- Never sacrifice a genuine original eye image because a neural pairing
 -- could not be constructed. Diagnostic failures must remain visible in logs.
 PERFORM aurora_v2.pair_verified_eye_event_to_neural_050(NEW.id);
 RETURN NEW;
EXCEPTION WHEN OTHERS THEN
 RAISE WARNING 'Aurora original eye/neural 050 pair skipped, eye id %, SQLSTATE %',NEW.id,SQLSTATE;
 RETURN NEW;
END
$aurora$;
REVOKE ALL ON FUNCTION aurora_v2.auto_link_verified_eye_insert_050() FROM PUBLIC,anon,authenticated;

DROP TRIGGER IF EXISTS aurora_event_eye_native_neural_pair_050 ON aurora_v2.visual_observations_031;
CREATE TRIGGER aurora_event_eye_native_neural_pair_050
AFTER INSERT ON aurora_v2.visual_observations_031
FOR EACH ROW
WHEN (NEW.source='actual_original_threejs_head_eye_camera'
      AND NEW.eye_pose->>'visual_capture_trigger'='verified_original_native_motor_event')
EXECUTE FUNCTION aurora_v2.auto_link_verified_eye_insert_050();
-- Backfill only the already-known authentic Event 049 eye samples.
SELECT aurora_v2.pair_verified_eye_event_to_neural_050(id)
FROM aurora_v2.visual_observations_031
WHERE run_id='bd873088-c812-4392-9098-ba608f3a338a'::uuid
 AND eye_pose->>'visual_capture_trigger'='verified_original_native_motor_event'
ORDER BY id;

-- Superseded hourly temporal inference is unsafe for new event-driven eyes:
-- the exact action event plus exposure-time native cycle is now paired on INSERT.
-- Disable the former periodic association job; continue ordinary native heartbeats.
SELECT cron.alter_job(6, active:=false);
