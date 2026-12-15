-- Aurora 052: live retinal signal register. This function does NOT
-- issue actions, create another agent or write to 128D native regions.
CREATE OR REPLACE FUNCTION aurora_v2.ingest_verified_retina_052(
 p_run uuid,p_seq bigint,p_capture timestamptz,p_rgb smallint[],p_pose jsonb)
RETURNS jsonb LANGUAGE plpgsql VOLATILE SECURITY INVOKER
SET search_path TO ''
AS $body$
DECLARE
 v_original CONSTANT uuid:='bd873088-c812-4392-9098-ba608f3a338a'::uuid;
 v_old aurora_v2.live_retina_052%rowtype;
 v_input double precision[];
 v_delta double precision:=0;
 v_i integer;
 v_rows int;
 v_recent_audit timestamptz;
 v_now timestamptz:=clock_timestamp();
BEGIN
 IF p_run<>v_original THEN
   RETURN jsonb_build_object('status','reject_nonoriginal_neural_identity');
 END IF;
 IF p_seq<1 OR p_capture>v_now+interval '3 seconds'
    OR p_capture<v_now-interval '8 seconds'
    OR cardinality(p_rgb)<>576
    OR jsonb_typeof(p_pose)<>'object'
    OR jsonb_typeof(p_pose->'quaternion')<>'array'
    OR jsonb_array_length(p_pose->'quaternion')<>4
    OR (p_pose->>'eye_x') IS NULL
    OR (p_pose->>'eye_y') IS NULL
    OR (p_pose->>'eye_z') IS NULL
 THEN RETURN jsonb_build_object('status','reject_stale_or_unverified_camera_frame'); END IF;
 SELECT * INTO v_old FROM aurora_v2.live_retina_052
 WHERE run_id=v_original FOR UPDATE;
 IF FOUND AND p_capture<=v_old.capture_at THEN
   RETURN jsonb_build_object('status','no_new_retinal_exposure',
    'sequence',p_seq,'original_run',v_original);
 END IF;
 -- Raw RGB validation and bounded temporal novelty. 576 true 8-bit cells.
 FOR v_i IN 1..576 LOOP
  IF p_rgb[v_i] IS NULL OR p_rgb[v_i]<0 OR p_rgb[v_i]>255 THEN
   RETURN jsonb_build_object('status','reject_invalid_retinal_rgb');
  END IF;
  IF v_old.run_id IS NOT NULL THEN
   v_delta:=v_delta+abs(p_rgb[v_i]-v_old.rgb576[v_i])/(576.0*255.0);
  END IF;
 END LOOP;
 v_input:=aurora_v2.retina_encode_128_052(p_rgb,
   CASE WHEN v_old.run_id IS NULL THEN NULL ELSE v_old.rgb576 END);
 IF cardinality(v_input)<>128 THEN RAISE EXCEPTION 'Live eye code dimension mismatch'; END IF;
 INSERT INTO aurora_v2.live_retina_052
  (run_id,capture_at,source_seq,source_origin,rgb576,input128,optical_pose,
   visual_change_mad,last_status,ingested_at)
 VALUES(v_original,p_capture,p_seq,'actual_original_avatar_eye_render',
    p_rgb,v_input,p_pose,v_delta,'live_eye_shadow_until_neural_gate_passes',v_now)
 ON CONFLICT(run_id) DO UPDATE
  SET capture_at=EXCLUDED.capture_at,source_seq=EXCLUDED.source_seq,
      rgb576=EXCLUDED.rgb576,input128=EXCLUDED.input128,
      optical_pose=EXCLUDED.optical_pose,visual_change_mad=EXCLUDED.visual_change_mad,
      ingested_at=EXCLUDED.ingested_at,last_status=EXCLUDED.last_status
 WHERE aurora_v2.live_retina_052.capture_at<EXCLUDED.capture_at;
 GET DIAGNOSTICS v_rows=ROW_COUNT;
 IF v_rows<>1 THEN RETURN jsonb_build_object('status','no_new_retinal_exposure');END IF;
 SELECT max(ingested_at) INTO v_recent_audit
 FROM aurora_v2.retina_reception_audit_052 WHERE run_id=v_original;
 -- Audit only major image changes OR occasionally; no long-term video storage.
 IF v_delta>=0.018 OR v_recent_audit IS NULL
   OR v_recent_audit<v_now-interval '3 minutes' THEN
  INSERT INTO aurora_v2.retina_reception_audit_052
     (run_id,source_seq,capture_at,rgb_change,input_energy,original_motor_position)
  VALUES (v_original,p_seq,p_capture,v_delta,
          (SELECT sqrt(sum(f*f)) FROM unnest(v_input) f),
          jsonb_build_object('eye_pose',p_pose))
  ON CONFLICT(run_id,capture_at) DO NOTHING;
 END IF;
 RETURN jsonb_build_object(
  'status','accepted_authentic_retinal_pixels',
  'original_run_id',v_original,
  'sample_seq',p_seq,'capture_at',p_capture,
  'sensory_dimensions',128,
  'rgb_cells',576,
  'mean_absolute_temporal_change',round(v_delta::numeric,6),
  'native_neural_executive_modified',false,
  'object_labels_provided',false);
END
$body$;
REVOKE ALL ON FUNCTION aurora_v2.ingest_verified_retina_052(uuid,bigint,timestamptz,smallint[],jsonb)
 FROM PUBLIC,anon,authenticated;
SELECT proname,prosecdef FROM pg_proc WHERE pronamespace='aurora_v2'::regnamespace
 AND proname='ingest_verified_retina_052';
