-- Aurora Experiment 038. Read-only native visual-neural association benchmark.
-- No original controller, memories, or language weights are changed.
-- The selection of recalled images is frozen/chronological (Experiment 037),
-- native neural states are only evaluated afterward as held-out targets.
CREATE OR REPLACE FUNCTION aurora_v2.evaluate_visual_neural_transfer_038(p_region text DEFAULT 'visual'::text)
 RETURNS jsonb
 LANGUAGE plpgsql
 STABLE
 SET search_path TO ''
AS $function$
DECLARE
 v_run constant uuid := 'bd873088-c812-4392-9098-ba608f3a338a'::uuid;
 t jsonb;
 v_test_id bigint;
 v_retrieved_id bigint;
 v_actual real[];
 v_retrieved real[];
 v_last real[];
 v_mean double precision[];
 v_candidate record;
 v_n integer;
 v_j integer;
 v_sumsq double precision;
 v_expected_random double precision;
 v_selected_rmse double precision;
 v_last_rmse double precision;
 v_mean_rmse double precision;
 v_total_selected double precision := 0;
 v_total_last double precision := 0;
 v_total_mean double precision := 0;
 v_total_random double precision := 0;
 v_tests integer := 0;
 v_wins_last integer := 0;
 v_wins_mean integer := 0;
 v_wins_random integer := 0;
 v_trials jsonb := '[]'::jsonb;
BEGIN
 IF p_region NOT IN ('visual','spatial','hippocampus','executive') THEN
    RAISE EXCEPTION 'Unknown neural region';
 END IF;
 -- No training or mutation. 037 chooses the frozen model and recalled image
 -- using genuine pixel features only, without neural targets.
 FOR t IN SELECT value FROM jsonb_array_elements(
      aurora_v2.evaluate_original_eye_retrieval_037()->'trials')
 LOOP
   v_test_id := (t->>'test_eye_id')::bigint;
   v_retrieved_id := (t->>'learned_8d_retrieval_id')::bigint;
   v_actual:=null;
   v_retrieved:=null;
   v_last:=null;
   SELECT nf.firing_state INTO v_actual
   FROM aurora_v2.visual_neural_links_034 l
   JOIN aurora_v2.native_heartbeat_cycles n ON n.id=l.neural_cycle_id
   JOIN aurora_v2.neural_firings nf ON nf.run_id=n.run_id
     AND nf.stimulus_id=n.stimulus_id AND nf.region=p_region
   WHERE l.run_id=v_run AND l.observation_id=v_test_id
   ORDER BY nf.id DESC LIMIT 1;
   IF array_length(v_actual,1) IS DISTINCT FROM 128 THEN CONTINUE; END IF;
   v_mean:=array_fill(0.0::double precision,ARRAY[128]);
   v_expected_random:=0;
   v_n:=0;
   FOR v_candidate IN
     SELECT l.observation_id,nf.firing_state
     FROM aurora_v2.visual_neural_links_034 l
     JOIN aurora_v2.native_heartbeat_cycles n ON n.id=l.neural_cycle_id
     JOIN aurora_v2.neural_firings nf ON nf.run_id=n.run_id
       AND nf.stimulus_id=n.stimulus_id AND nf.region=p_region
     WHERE l.run_id=v_run AND l.observation_id<v_test_id
     ORDER BY l.observation_id
   LOOP
     IF array_length(v_candidate.firing_state,1) IS DISTINCT FROM 128
       THEN CONTINUE; END IF;
     v_n:=v_n+1;
     v_sumsq:=0;
     FOR v_j IN 1..128 LOOP
       v_mean[v_j]:=v_mean[v_j]+v_candidate.firing_state[v_j]::double precision;
       v_sumsq:=v_sumsq+power(v_actual[v_j]::double precision
              -v_candidate.firing_state[v_j]::double precision,2);
     END LOOP;
     v_expected_random:=v_expected_random+sqrt(v_sumsq/128);
     IF v_candidate.observation_id=v_retrieved_id THEN
       v_retrieved:=v_candidate.firing_state;
     END IF;
     v_last:=v_candidate.firing_state;
   END LOOP;
   IF v_n=0 OR array_length(v_retrieved,1) IS DISTINCT FROM 128
     OR array_length(v_last,1) IS DISTINCT FROM 128 THEN CONTINUE; END IF;
   v_sumsq:=0;
   v_selected_rmse:=0;
   v_last_rmse:=0;
   FOR v_j IN 1..128 LOOP
     v_mean[v_j]:=v_mean[v_j]/v_n;
     v_sumsq:=v_sumsq+power(v_actual[v_j]::double precision-v_mean[v_j],2);
     v_selected_rmse:=v_selected_rmse+
          power(v_actual[v_j]::double precision-v_retrieved[v_j]::double precision,2);
     v_last_rmse:=v_last_rmse+
          power(v_actual[v_j]::double precision-v_last[v_j]::double precision,2);
   END LOOP;
   v_mean_rmse:=sqrt(v_sumsq/128);
   v_selected_rmse:=sqrt(v_selected_rmse/128);
   v_last_rmse:=sqrt(v_last_rmse/128);
   v_expected_random:=v_expected_random/v_n;
   v_tests:=v_tests+1;
   v_total_selected:=v_total_selected+v_selected_rmse;
   v_total_last:=v_total_last+v_last_rmse;
   v_total_mean:=v_total_mean+v_mean_rmse;
   v_total_random:=v_total_random+v_expected_random;
   IF v_selected_rmse<v_last_rmse-1e-12 THEN v_wins_last:=v_wins_last+1; END IF;
   IF v_selected_rmse<v_mean_rmse-1e-12 THEN v_wins_mean:=v_wins_mean+1; END IF;
   IF v_selected_rmse<v_expected_random-1e-12 THEN v_wins_random:=v_wins_random+1; END IF;
   v_trials:=v_trials||jsonb_build_array(jsonb_build_object(
     'test_eye',v_test_id,'recalled_eye',v_retrieved_id,
     'prediction_from_recalled_neural_state_rmse',round(v_selected_rmse::numeric,8),
     'previous_eye_neural_state_rmse',round(v_last_rmse::numeric,8),
     'mean_prior_neural_state_rmse',round(v_mean_rmse::numeric,8),
     'expected_random_prior_neural_rmse',round(v_expected_random::numeric,8),
     'eligible_prior_eye_samples',v_n));
 END LOOP;
 RETURN jsonb_build_object(
  'experiment','038','one_original_aurora',true,'region',p_region,
  'status',CASE WHEN v_tests>0 THEN 'visual_recall_vs_native_neural_state_benchmarked'
    ELSE 'insufficient_neural_eye_pairs' END,
  'chronological_tests',v_tests,
  'learned_recall_win_vs_previous',v_wins_last,
  'learned_recall_win_vs_mean',v_wins_mean,
  'learned_recall_win_vs_expected_random',v_wins_random,
  'mean_recalled_neural_rmse',CASE WHEN v_tests>0 THEN round((v_total_selected/v_tests)::numeric,8) ELSE null END,
  'mean_previous_neural_rmse',CASE WHEN v_tests>0 THEN round((v_total_last/v_tests)::numeric,8) ELSE null END,
  'mean_prior_average_neural_rmse',CASE WHEN v_tests>0 THEN round((v_total_mean/v_tests)::numeric,8) ELSE null END,
  'mean_random_prior_neural_rmse',CASE WHEN v_tests>0 THEN round((v_total_random/v_tests)::numeric,8) ELSE null END,
  'trials',v_trials,
  'not_a_causal_visual_to_neural_test',true,
  'not_training_on_test_images',true,
  'neural_state_used_to_select_image',false,
  'original_controller_or_memories_modified',false,
  'model_promoted',false
 );
END;
$function$
;
REVOKE ALL ON FUNCTION aurora_v2.evaluate_visual_neural_transfer_038(text) FROM PUBLIC,anon,authenticated;
