-- Aurora 052: verified REAL photoreceptor event enters original 7 x 128 brain.
-- No world-object text, scene-coordinate oracle, Qwen or new motor command.
-- Unlike observe_experience, routine seeing is SHORT-TERM perception;
-- no permanent episodic memory is created merely because a frame exists.
CREATE OR REPLACE FUNCTION aurora_v2.observe_live_retina_052(p_dry_run boolean DEFAULT true)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE SECURITY INVOKER
SET search_path TO ''
AS $body$
DECLARE
 v_run CONSTANT uuid:='bd873088-c812-4392-9098-ba608f3a338a'::uuid;
 v_eye aurora_v2.live_retina_052%rowtype;
 v_age double precision;
 v_tick bigint;
 v_id bigint;
 v_visual double precision[];
 v_sensory double precision[];
 v_energy double precision;
 v_prior bigint;
BEGIN
 IF NOT pg_try_advisory_xact_lock(41028,2521) THEN
   RETURN jsonb_build_object('status','visual_sensory_cycle_busy');
 END IF;
 SELECT * INTO v_eye FROM aurora_v2.live_retina_052 WHERE run_id=v_run;
 IF NOT FOUND THEN
  RETURN jsonb_build_object('status','no_original_head_eye_samples');
 END IF;
 v_age:=extract(epoch FROM (clock_timestamp()-v_eye.capture_at));
 IF v_age>6 OR v_age< -3 OR cardinality(v_eye.input128)<>128 OR
   cardinality(v_eye.rgb576)<>576 OR
   v_eye.source_origin<>'actual_original_avatar_eye_render' THEN
  RETURN jsonb_build_object('status','no_recent_verified_retinal_input',
    'source_age_seconds',v_age,'no_fabricated_visual_memory',true);
 END IF;
 IF p_dry_run THEN
   RETURN jsonb_build_object(
    'status','ready_live_original_visual_sensory_input',
    'source_seq',v_eye.source_seq,'source_age_seconds',round(v_age::numeric,3),
    'numeric_input_channels',128,'source_rgb_cells',576,
    'world_object_names_encoded',false,'ephemeral_only',true,
    'original_neural_weights_changed',false);
 END IF;
 -- Same image never becomes multiple separate lived experiences;
 -- repeated frame sampling remains in RAM, not permanent "new" memory.
 SELECT id INTO v_prior FROM aurora_v2.stimuli
 WHERE run_id=v_run AND modality='retinal'
   AND data->>'source'='original_live_retina_052'
   AND data->>'exposure_time'=to_char(v_eye.capture_at AT TIME ZONE 'UTC','YYYY-MM-DD"T"HH24:MI:SS.MS"Z"')
 ORDER BY id DESC LIMIT 1;
 IF FOUND THEN
  RETURN jsonb_build_object('status','retinal_sample_already_perceived',
   'stimulus_id',v_prior,'source_seq',v_eye.source_seq);
 END IF;
 UPDATE aurora_v2.runs SET tick=tick+1,simulation_seconds=simulation_seconds+1
 WHERE id=v_run AND phase='awake' AND current_world='bedroom'
 RETURNING tick INTO v_tick;
 IF v_tick IS NULL THEN RETURN jsonb_build_object('status','original_neural_sleep_or_room_unavailable');END IF;
 INSERT INTO aurora_v2.stimuli(run_id,tick,origin,modality,observed_text,data)
 VALUES(v_run,v_tick,'environment','retinal','',
   jsonb_build_object(
     'source','original_live_retina_052',
     'retinal128',to_jsonb(v_eye.input128),
     'exposure_time',to_char(v_eye.capture_at AT TIME ZONE 'UTC','YYYY-MM-DD"T"HH24:MI:SS.MS"Z"'),
     'source_seq',v_eye.source_seq,
     'sample_age_seconds',v_age,
     'visual_change_mad',v_eye.visual_change_mad,
     'optical_pose',v_eye.optical_pose,
     'input_class','real_pixels_no_object_labels',
     'fake_visible_objects',false,
     'source_world','original_bedroom',
     'memory_storage','live_sense_only_no_episode_created'
   ))
 RETURNING id INTO v_id;
 PERFORM aurora_v2.process_neural_stimulus(v_run,v_id);
 SELECT firing_state,change_energy INTO v_visual,v_energy
 FROM aurora_v2.neural_firings
 WHERE run_id=v_run AND stimulus_id=v_id AND region='visual';
 SELECT firing_state INTO v_sensory FROM aurora_v2.neural_firings
 WHERE run_id=v_run AND stimulus_id=v_id AND region='sensory';
 IF cardinality(v_visual)<>128 OR cardinality(v_sensory)<>128
 THEN RAISE EXCEPTION 'Retinal input did not reach original sensory and visual neural regions';END IF;
 RETURN jsonb_build_object(
  'status','actual_retinal_pixels_processed_by_original_neural_regions',
  'stimulus_id',v_id,
  'source_seq',v_eye.source_seq,
  'source_age_seconds',round(v_age::numeric,3),
  'sensory_neural_channels',cardinality(v_sensory),
  'visual_neural_channels',cardinality(v_visual),
  'visual_activation_change',v_energy,
  'created_autobiographical_episode',false,
  'original_run_preserved',true,
  'external_motor_command_issued',false);
END
$body$;
REVOKE ALL ON FUNCTION aurora_v2.observe_live_retina_052(boolean) FROM PUBLIC,anon,authenticated;
SELECT aurora_v2.observe_live_retina_052(true) as admission_test;
