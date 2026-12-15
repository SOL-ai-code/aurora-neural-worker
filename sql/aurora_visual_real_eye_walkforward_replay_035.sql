-- Experiment 035 REPRODUCIBILITY: reconstruct authentic original 48-RGB
-- sensory observations with a miniature visual subspace fit ONLY on earlier
-- eye frames. No original brain/motor/memory mutations and no stored imagery
-- leaves the private database. Measured MSE is NOT image prediction.
CREATE OR REPLACE FUNCTION aurora_v2.replay_real_eye_holdout_035(
 p_test_observation_id bigint
) RETURNS jsonb
LANGUAGE plpgsql STABLE
SET search_path TO ''
AS $fn$
DECLARE
 v_run CONSTANT uuid:='bd873088-c812-4392-9098-ba608f3a338a'::uuid;
 v_test real[];
 v_prev real[];
 v_n integer:=0; v_rank integer:=0;
 v_mean double precision[]:=array_fill(0.0::double precision,ARRAY[48]);
 v_basis double precision[]:=array_fill(0.0::double precision,ARRAY[384]);
 v_temp double precision[]:=array_fill(0.0::double precision,ARRAY[48]);
 v_recon double precision[]:=array_fill(0.0::double precision,ARRAY[48]);
 v_proj double precision; v_norm double precision; v_error double precision:=0;
 v_last double precision:=0; v_average double precision:=0;
 rec record;j integer;k integer;ix integer;
BEGIN
 SELECT f.patch_rgb INTO v_test
 FROM aurora_v2.visual_features_032 f
 JOIN aurora_v2.visual_observations_031 o ON o.id=f.observation_id
 WHERE f.run_id=v_run AND f.observation_id=p_test_observation_id
   AND f.basis='rgb48_patches_4x4_untrained_v1'
   AND o.source='actual_original_threejs_head_eye_camera';
 IF v_test IS NULL THEN
   RETURN jsonb_build_object('status','unknown_original_eye_frame');
 END IF;
 SELECT count(*)::integer INTO v_n
 FROM aurora_v2.visual_features_032
 WHERE run_id=v_run AND observation_id<p_test_observation_id
   AND basis='rgb48_patches_4x4_untrained_v1';
 IF v_n<2 THEN
   RETURN jsonb_build_object('status','insufficient_earlier_real_eye_frames',
      'train_frames',v_n);
 END IF;
 SELECT patch_rgb INTO v_prev
 FROM aurora_v2.visual_features_032
 WHERE run_id=v_run AND observation_id<p_test_observation_id
   AND basis='rgb48_patches_4x4_untrained_v1'
 ORDER BY observation_id DESC LIMIT 1;
 FOR rec IN
   SELECT patch_rgb FROM aurora_v2.visual_features_032
   WHERE run_id=v_run AND observation_id<p_test_observation_id
     AND basis='rgb48_patches_4x4_untrained_v1'
   ORDER BY observation_id
 LOOP
   FOR j IN 1..48 LOOP
     v_mean[j]:=v_mean[j]+rec.patch_rgb[j]::double precision;
   END LOOP;
 END LOOP;
 FOR j IN 1..48 LOOP v_mean[j]:=v_mean[j]/v_n; END LOOP;
 FOR rec IN
   SELECT patch_rgb FROM aurora_v2.visual_features_032
   WHERE run_id=v_run AND observation_id<p_test_observation_id
     AND basis='rgb48_patches_4x4_untrained_v1'
   ORDER BY observation_id
 LOOP
   EXIT WHEN v_rank>=8;
   FOR j IN 1..48 LOOP
     v_temp[j]:=rec.patch_rgb[j]::double precision-v_mean[j];
   END LOOP;
   FOR k IN 1..v_rank LOOP
     v_proj:=0;
     FOR j IN 1..48 LOOP
       ix:=(k-1)*48+j;
       v_proj:=v_proj+v_temp[j]*v_basis[ix];
     END LOOP;
     FOR j IN 1..48 LOOP
       ix:=(k-1)*48+j;
       v_temp[j]:=v_temp[j]-v_proj*v_basis[ix];
     END LOOP;
   END LOOP;
   v_norm:=0;
   FOR j IN 1..48 LOOP
     v_norm:=v_norm+v_temp[j]*v_temp[j];
   END LOOP;
   v_norm:=sqrt(v_norm);
   IF v_norm>0.015 THEN
     v_rank:=v_rank+1;
     FOR j IN 1..48 LOOP
       v_basis[(v_rank-1)*48+j]:=v_temp[j]/v_norm;
     END LOOP;
   END IF;
 END LOOP;
 FOR j IN 1..48 LOOP v_recon[j]:=v_mean[j]; END LOOP;
 FOR k IN 1..v_rank LOOP
   v_proj:=0;
   FOR j IN 1..48 LOOP
     ix:=(k-1)*48+j;
     v_proj:=v_proj+(v_test[j]::double precision-v_mean[j])*v_basis[ix];
   END LOOP;
   FOR j IN 1..48 LOOP
     ix:=(k-1)*48+j;
     v_recon[j]:=v_recon[j]+v_proj*v_basis[ix];
   END LOOP;
 END LOOP;
 FOR j IN 1..48 LOOP
   v_error:=v_error+(v_test[j]::double precision-v_recon[j])^2;
   v_last:=v_last+(v_test[j]::double precision-v_prev[j]::double precision)^2;
   v_average:=v_average+(v_test[j]::double precision-v_mean[j])^2;
 END LOOP;
 RETURN jsonb_build_object(
   'experiment','035','status','historical_strict_walkforward',
   'heldout_observation_id',p_test_observation_id,
   'earlier_training_frames',v_n,'learned_active_rank',v_rank,
   'source','true_original_3d_head_eye_rgb_only',
   'visual_reconstruction_mse',v_error/48,
   'previous_eyeframe_mse',v_last/48,
   'mean_training_eye_mse',v_average/48,
   'visual_subspace_beats_previous',v_error<v_last,
   'heldout_not_used_to_fit_model',true,
   'uses_test_image_as_reconstruction_input',true,
   'is_not_future_visual_prediction',true,
   'model_promoted',false,
   'original_neural_state_modified',false);
END;
$fn$;
REVOKE ALL ON FUNCTION aurora_v2.replay_real_eye_holdout_035(bigint)
 FROM PUBLIC,anon,authenticated;
