-- Aurora Experiment 037: genuine-eye compact episodic retrieval (read-only).
-- Source: one original 3D head-eye stream. Frozen learned snapshots precede
-- every heldout query. No LLM, manual motor commands, object oracle, native
-- neural weight updates, autobiographical memory writes, or model promotion.
-- A visual match can retrieve previously timestamp-associated motor context;
-- this does NOT prove pixel-grounded language or neural causal influence.

CREATE OR REPLACE FUNCTION aurora_v2.evaluate_original_eye_retrieval_037()
 RETURNS jsonb
 LANGUAGE plpgsql
 STABLE
 SET search_path TO ''
AS $function$
DECLARE
 v_run CONSTANT uuid := 'bd873088-c812-4392-9098-ba608f3a338a'::uuid;
 t record;
 m record;
 c record;
 v_query_code double precision[];
 v_candidate_code double precision[];
 v_raw_distance double precision;
 v_latent_distance double precision;
 v_best_raw_distance double precision;
 v_best_latent_distance double precision;
 v_raw_id bigint;
 v_latent_id bigint;
 v_last_id bigint;
 v_raw_hash text;
 v_latent_hash text;
 v_last_hash text;
 v_model_hamming integer;
 v_raw_hamming integer;
 v_last_hamming integer;
 v_tests integer := 0;
 v_matches integer := 0;
 v_sum_model integer := 0;
 v_sum_raw integer := 0;
 v_sum_last integer := 0;
 v_trials jsonb := '[]'::jsonb;
 k integer;
 j integer;
BEGIN
 -- Always choose the last training snapshot finalized BEFORE each test image.
 -- No test-frame data may determine weights, ranks, thresholds or candidates.
 FOR t IN
   SELECT f.observation_id,f.patch_rgb,o.image_phash_64
   FROM aurora_v2.visual_features_032 f
   JOIN aurora_v2.visual_observations_031 o ON o.id=f.observation_id
   WHERE f.run_id=v_run
     AND o.source='actual_original_threejs_head_eye_camera'
     AND f.basis='rgb48_patches_4x4_untrained_v1'
     AND f.observation_id>=7
     AND o.image_phash_64 IS NOT NULL
   ORDER BY f.observation_id
 LOOP
   SELECT model_revision,train_through_observation_id,active_rank,
          input_mean,learned_weights
   INTO m
   FROM aurora_v2.visual_model_snapshots_035
   WHERE run_id=v_run AND train_through_observation_id<t.observation_id
   ORDER BY train_through_observation_id DESC,model_revision DESC
   LIMIT 1;
   IF NOT FOUND OR array_length(t.patch_rgb,1) IS DISTINCT FROM 48
      OR m.active_rank NOT BETWEEN 1 AND 8
      OR array_length(m.input_mean,1) IS DISTINCT FROM 48
      OR array_length(m.learned_weights,1) IS DISTINCT FROM 384
      OR trim(t.image_phash_64) !~ '^[0-9a-f]{16}$'
   THEN CONTINUE; END IF;
   v_query_code:=array_fill(0.0::double precision,ARRAY[8]);
   FOR k IN 1..m.active_rank LOOP
     FOR j IN 1..48 LOOP
       v_query_code[k]:=v_query_code[k]+
         (t.patch_rgb[j]::double precision-m.input_mean[j]::double precision)
          *m.learned_weights[(k-1)*48+j]::double precision;
     END LOOP;
   END LOOP;
   v_raw_id:=null;v_latent_id:=null;v_last_id:=null;
   v_raw_hash:=null;v_latent_hash:=null;v_last_hash:=null;
   v_best_raw_distance:='Infinity'::double precision;
   v_best_latent_distance:='Infinity'::double precision;
   -- Previous *captured* genuine eye memories are eligible, including ones
   -- acquired after the frozen model weights were last trained. No future memory.
   FOR c IN
     SELECT f.observation_id,f.patch_rgb,o.image_phash_64
     FROM aurora_v2.visual_features_032 f
     JOIN aurora_v2.visual_observations_031 o ON o.id=f.observation_id
     WHERE f.run_id=v_run AND f.observation_id<t.observation_id
       AND f.basis='rgb48_patches_4x4_untrained_v1'
       AND o.source='actual_original_threejs_head_eye_camera'
     ORDER BY f.observation_id
   LOOP
     IF array_length(c.patch_rgb,1) IS DISTINCT FROM 48
        OR c.image_phash_64 IS NULL
        OR trim(c.image_phash_64) !~ '^[0-9a-f]{16}$'
     THEN CONTINUE; END IF;
     v_raw_distance:=0;
     FOR j IN 1..48 LOOP
       v_raw_distance:=v_raw_distance+
         power(t.patch_rgb[j]::double precision-c.patch_rgb[j]::double precision,2);
     END LOOP;
     v_candidate_code:=array_fill(0.0::double precision,ARRAY[8]);
     FOR k IN 1..m.active_rank LOOP
       FOR j IN 1..48 LOOP
         v_candidate_code[k]:=v_candidate_code[k]+
           (c.patch_rgb[j]::double precision-m.input_mean[j]::double precision)
           *m.learned_weights[(k-1)*48+j]::double precision;
       END LOOP;
     END LOOP;
     v_latent_distance:=0;
     FOR k IN 1..m.active_rank LOOP
       v_latent_distance:=v_latent_distance+
         power(v_query_code[k]-v_candidate_code[k],2);
     END LOOP;
     IF v_raw_distance<v_best_raw_distance THEN
       v_best_raw_distance:=v_raw_distance;
       v_raw_id:=c.observation_id;
       v_raw_hash:=trim(c.image_phash_64);
     END IF;
     IF v_latent_distance<v_best_latent_distance THEN
       v_best_latent_distance:=v_latent_distance;
       v_latent_id:=c.observation_id;
       v_latent_hash:=trim(c.image_phash_64);
     END IF;
     v_last_id:=c.observation_id;
     v_last_hash:=trim(c.image_phash_64);
   END LOOP;
   IF v_latent_id IS NULL OR v_raw_id IS NULL OR v_last_id IS NULL THEN
     CONTINUE;
   END IF;
   -- Hamming error is an independent full-resolution perceptual fingerprint.
   -- NEVER use it to select the remembered frame or fit the visual model.
   v_model_hamming:=bit_count(
      (('x'||trim(t.image_phash_64))::bit(64)) #
      (('x'||v_latent_hash)::bit(64)))::integer;
   v_raw_hamming:=bit_count(
      (('x'||trim(t.image_phash_64))::bit(64)) #
      (('x'||v_raw_hash)::bit(64)))::integer;
   v_last_hamming:=bit_count(
      (('x'||trim(t.image_phash_64))::bit(64)) #
      (('x'||v_last_hash)::bit(64)))::integer;
   v_tests:=v_tests+1;
   IF v_latent_id=v_raw_id THEN v_matches:=v_matches+1; END IF;
   v_sum_model:=v_sum_model+v_model_hamming;
   v_sum_raw:=v_sum_raw+v_raw_hamming;
   v_sum_last:=v_sum_last+v_last_hamming;
   v_trials:=v_trials||jsonb_build_array(jsonb_build_object(
     'test_eye_id',t.observation_id,
     'frozen_model_revision',m.model_revision,
     'weights_trained_through_eye_id',m.train_through_observation_id,
     'learned_8d_retrieval_id',v_latent_id,
     'raw_48d_retrieval_id',v_raw_id,
     'previous_eye_id',v_last_id,
     'learned_phash_distance',v_model_hamming,
     'raw_phash_distance',v_raw_hamming,
     'previous_eye_phash_distance',v_last_hamming));
 END LOOP;
 RETURN jsonb_build_object(
   'experiment','037',
   'identity','one_original_aurora',
   'status',CASE WHEN v_tests=0 THEN 'no_eligible_heldouts'
      ELSE 'frozen_mental_image_retrieval_scored' END,
   'chronological_holdouts',v_tests,
   'learned_top1_agrees_with_raw_top1',v_matches,
   'mean_learned_8d_phash_distance',CASE WHEN v_tests>0
      THEN round(v_sum_model::numeric/v_tests,6) ELSE null END,
   'mean_raw_48d_phash_distance',CASE WHEN v_tests>0
      THEN round(v_sum_raw::numeric/v_tests,6) ELSE null END,
   'mean_immediate_previous_phash_distance',CASE WHEN v_tests>0
      THEN round(v_sum_last::numeric/v_tests,6) ELSE null END,
   'trials',v_trials,
   'visual_knowledge_changes_original_thinking',false,
   'object_identity_recognition_proven',false,
   'native_language_uses_recalled_eye_memory',false,
   'true_future_movement_prediction_proven',false,
   'images_held_out_from_model_training',true,
   'perceptual_hash_not_used_in_retrieval',true,
   'autobiographical_memory_unchanged',true,
   'neural_motor_controller_unchanged',true,
   'pretrained_llm_used',false);
END;
$function$
;

CREATE OR REPLACE FUNCTION aurora_v2.recall_original_eye_episode_037(p_test_eye_id bigint)
 RETURNS jsonb
 LANGUAGE sql
 STABLE
 SET search_path TO ''
AS $function$
 WITH test AS (
   SELECT trial.value AS evidence
   FROM jsonb_array_elements(
     aurora_v2.evaluate_original_eye_retrieval_037()->'trials'
   ) trial
   WHERE (trial.value->>'test_eye_id')::bigint=p_test_eye_id
   LIMIT 1
 )
 SELECT COALESCE(
   (SELECT jsonb_build_object(
      'experiment','037',
      'status','provisional_vision_to_existing_episode_retrieval',
      'current_eye_id',p_test_eye_id,
      'retrieved_prior_eye_id',(test.evidence->>'learned_8d_retrieval_id')::bigint,
      'frozen_model_revision',(test.evidence->>'frozen_model_revision')::integer,
      'retrieved_prior_neural_cycle_id',v.neural_cycle_id,
      'retrieved_prior_motor_goal_id',v.motor_goal_id,
      'retrieved_prior_motor_goal',v.motor_goal,
      'seconds_between_prior_eye_and_neural_cycle',v.neural_offset_seconds,
      'seconds_between_prior_eye_and_motor_goal',v.motor_offset_seconds,
      'temporal_link_basis',v.joined_by,
      'source_verified',v.source_verified,
      'visual_object_recognition_proven',false,
      'causal_link_to_native_executive_proven',false,
      'native_language_generated_from_this',false,
      'new_original_autobiographical_memory_created',false,
      'original_neural_weights_changed',false)
    FROM test
    LEFT JOIN aurora_v2.visual_neural_links_034 v
      ON v.observation_id=(test.evidence->>'learned_8d_retrieval_id')::bigint
   ),jsonb_build_object('experiment','037','status','no_chronological_visual_recall_for_eye',
      'current_eye_id',p_test_eye_id));
$function$
;

REVOKE ALL ON FUNCTION aurora_v2.evaluate_original_eye_retrieval_037() FROM PUBLIC,anon,authenticated;
REVOKE ALL ON FUNCTION aurora_v2.recall_original_eye_episode_037(bigint) FROM PUBLIC,anon,authenticated;
-- Validation: select aurora_v2.evaluate_original_eye_retrieval_037();
-- Validation: select aurora_v2.recall_original_eye_episode_037(13);
