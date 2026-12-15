-- Aurora 049: event-triggered original RGB memory (no fixed image timer)
-- Supabase pg_net dispatches authentic neural motor outcome events asynchronously.
-- Exactly one pending/active image request per original run. Original 128-channel
-- motor controller and autobiographical memories remain unchanged.
CREATE EXTENSION IF NOT EXISTS pg_net;
CREATE TABLE IF NOT EXISTS aurora_v2.visual_event_capture_state_049(
 run_id uuid PRIMARY KEY,
 pending_action_id bigint,pending_action_kind text,pending_object_id text,
 active_action_id bigint,active_action_kind text,active_object_id text,
 in_flight boolean NOT NULL DEFAULT false,
 processing_started_at timestamptz,
 events_received bigint NOT NULL DEFAULT 0,
 events_coalesced bigint NOT NULL DEFAULT 0,
 captures_stored bigint NOT NULL DEFAULT 0,
 captures_skipped bigint NOT NULL DEFAULT 0,
 captures_failed bigint NOT NULL DEFAULT 0,
 last_observation_id bigint,last_status text,last_error text,
 last_finished_at timestamptz,updated_at timestamptz NOT NULL DEFAULT now(),
 last_processed_object_id text
);
ALTER TABLE aurora_v2.visual_event_capture_state_049 ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON aurora_v2.visual_event_capture_state_049 FROM PUBLIC,anon,authenticated;
INSERT INTO aurora_v2.visual_event_capture_state_049(run_id)
 VALUES('bd873088-c812-4392-9098-ba608f3a338a'::uuid)
 ON CONFLICT(run_id) DO NOTHING;
CREATE OR REPLACE FUNCTION aurora_v2.queue_native_visual_event_049()
 RETURNS trigger
 LANGUAGE plpgsql
 SET search_path TO ''
AS $function$
DECLARE
 v_run CONSTANT uuid:='bd873088-c812-4392-9098-ba608f3a338a'::uuid;
 v_target text; v_old_yaw double precision; v_new_yaw double precision;
 v_delta double precision;
 v_meaningful boolean:=false;
BEGIN
 IF new.run_id<>v_run OR new.outcome_stimulus_id IS NULL OR
    old.outcome_stimulus_id IS NOT DISTINCT FROM new.outcome_stimulus_id OR
    new.world_result->>'executed'<>'true' THEN RETURN new; END IF;
 IF new.kind='orient_to' THEN
   v_old_yaw:=(new.world_result->'from_orientation'->>'yaw')::float8;
   v_new_yaw:=(new.world_result->'to_orientation'->>'yaw')::float8;
   v_target:=new.parameters->>'object_id';
   v_delta:=abs(atan2(sin(radians(v_new_yaw-v_old_yaw)),
                       cos(radians(v_new_yaw-v_old_yaw))));
   v_meaningful:=coalesce(v_delta>=0.18,false);
   IF NOT v_meaningful THEN
     SELECT coalesce(v_target IS NOT NULL AND
       v_target IS DISTINCT FROM s.last_processed_object_id AND
       v_target IS DISTINCT FROM s.active_object_id AND
       v_target IS DISTINCT FROM s.pending_object_id,false)
     INTO v_meaningful
     FROM aurora_v2.visual_event_capture_state_049 s
     WHERE s.run_id=v_run;
   END IF;
 ELSIF new.kind IN ('walk_to','move') THEN
   IF new.world_result->'from' IS NOT NULL AND new.world_result->'to' IS NOT NULL THEN
    v_meaningful:=coalesce(
      sqrt(power((new.world_result->'to'->>'x')::float8-
                 (new.world_result->'from'->>'x')::float8,2)+
           power((new.world_result->'to'->>'y')::float8-
                 (new.world_result->'from'->>'y')::float8,2))>=.20,false);
   ELSE v_meaningful:=true; END IF;
 ELSIF new.kind IN ('pick_up','put_down','draw_stroke','reach_to','grasp') THEN
   v_meaningful:=true;
 END IF;
 IF NOT v_meaningful THEN RETURN new; END IF;
 INSERT INTO aurora_v2.visual_event_capture_state_049
  (run_id,pending_action_id,pending_action_kind,pending_object_id,events_received,updated_at)
 VALUES(v_run,new.id,new.kind,new.parameters->>'object_id',1,now())
 ON CONFLICT(run_id) DO UPDATE
 SET pending_action_id=EXCLUDED.pending_action_id,
     pending_action_kind=EXCLUDED.pending_action_kind,
     pending_object_id=EXCLUDED.pending_object_id,
     events_received=aurora_v2.visual_event_capture_state_049.events_received+1,
     events_coalesced=aurora_v2.visual_event_capture_state_049.events_coalesced+
       CASE WHEN aurora_v2.visual_event_capture_state_049.pending_action_id IS NOT NULL THEN 1 ELSE 0 END,
     updated_at=now();
 PERFORM aurora_v2.visual_dispatch_event_049();
 RETURN new;
END $function$
;
REVOKE ALL ON FUNCTION aurora_v2.queue_native_visual_event_049() FROM PUBLIC,anon,authenticated;

CREATE OR REPLACE FUNCTION aurora_v2.visual_dispatch_event_049()
 RETURNS boolean
 LANGUAGE plpgsql
 SET search_path TO ''
AS $function$
DECLARE
 v_run CONSTANT uuid:='bd873088-c812-4392-9098-ba608f3a338a'::uuid;
 v_signal aurora_v2.visual_event_capture_state_049%rowtype;
 v_req bigint;
BEGIN
 -- One concurrent image renderer; if an HTTP process crashed, allow a
 -- later genuine motor event to recover the stale claim, not a cron timer.
 UPDATE aurora_v2.visual_event_capture_state_049
 SET in_flight=true,processing_started_at=now(),updated_at=now()
 WHERE run_id=v_run AND pending_action_id IS NOT NULL
   AND (NOT in_flight OR processing_started_at<now()-interval '245 seconds')
 RETURNING * INTO v_signal;
 IF NOT FOUND THEN RETURN false; END IF;
 v_req:=net.http_post(
  url:='https://ouoqxwbuitqonshvryfp.supabase.co/functions/v1/aurora-visual-memory-031/event',
  body:=jsonb_build_object('original_run_id',v_run,'event_source','aurora_original_native_motor_outcome'),
  headers:='{"Content-Type":"application/json"}'::jsonb,
  timeout_milliseconds:=215000
 );
 IF v_req IS NULL THEN RAISE EXCEPTION 'Original visual event dispatch did not enqueue HTTP'; END IF;
 RETURN true;
END $function$
;
REVOKE ALL ON FUNCTION aurora_v2.visual_dispatch_event_049() FROM PUBLIC,anon,authenticated;
DROP TRIGGER IF EXISTS aurora_original_event_visual_storage_049 ON aurora_v2.actions;
CREATE TRIGGER aurora_original_event_visual_storage_049
AFTER UPDATE OF outcome_stimulus_id ON aurora_v2.actions
FOR EACH ROW
WHEN (NEW.outcome_stimulus_id IS NOT NULL AND NEW.world_result->>'executed'='true')
EXECUTE FUNCTION aurora_v2.queue_native_visual_event_049();
-- All saved images must still pass full original-eye image checksum,
-- verified root/optical pose and visual perceptual novelty checks.
-- See supabase/functions/aurora-visual-memory-031/index.ts.
