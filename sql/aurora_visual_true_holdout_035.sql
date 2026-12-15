-- Experiment 035: score TRUE UNSEEN original-eye frames BEFORE training
-- the existing Aurora 032 visual lobe on them. This measures out-of-time
-- compact-image RECONSTRUCTION, not future prediction or object recognition.
-- It never touches native neural weights, motor decisions, or old memories.
CREATE TABLE IF NOT EXISTS aurora_v2.visual_model_snapshots_035 (
  run_id uuid NOT NULL REFERENCES aurora_v2.runs(id),
  model_revision integer NOT NULL,
  source_basis text NOT NULL,
  model_basis text NOT NULL,
  active_rank integer NOT NULL CHECK(active_rank BETWEEN 1 AND 8),
  training_observations integer NOT NULL,
  train_through_observation_id bigint NOT NULL,
  input_mean real[] NOT NULL CHECK(array_length(input_mean,1)=48),
  learned_weights real[] NOT NULL CHECK(array_length(learned_weights,1)=384),
  original_training_at timestamptz NOT NULL,
  archived_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY(run_id,model_revision)
);
CREATE TABLE IF NOT EXISTS aurora_v2.visual_holdout_scores_035 (
  observation_id bigint PRIMARY KEY
    REFERENCES aurora_v2.visual_observations_031(id) ON DELETE RESTRICT,
  run_id uuid NOT NULL REFERENCES aurora_v2.runs(id),
  model_revision integer NOT NULL,
  training_through_observation_id bigint NOT NULL,
  training_observations integer NOT NULL CHECK(training_observations>=2),
  effective_rank integer NOT NULL CHECK(effective_rank BETWEEN 1 AND 8),
  source_basis text NOT NULL CHECK(source_basis='rgb48_patches_4x4_untrained_v1'),
  evaluation_kind text NOT NULL DEFAULT 'chronological_unseen_eye_reconstruction'
    CHECK(evaluation_kind='chronological_unseen_eye_reconstruction'),
  reconstruction_mse double precision NOT NULL CHECK(reconstruction_mse>=0),
  prior_eye_mse double precision NOT NULL CHECK(prior_eye_mse>=0),
  training_mean_mse double precision NOT NULL CHECK(training_mean_mse>=0),
  reconstruction_beats_previous boolean NOT NULL,
  reconstruction_beats_mean boolean NOT NULL,
  scored_at timestamptz NOT NULL DEFAULT now(),
  target_recognized boolean NOT NULL DEFAULT false CHECK(target_recognized=false),
  promoted_to_brain boolean NOT NULL DEFAULT false CHECK(promoted_to_brain=false)
);
CREATE INDEX IF NOT EXISTS visual_holdout_035_recent
 ON aurora_v2.visual_holdout_scores_035(run_id,scored_at DESC);
ALTER TABLE aurora_v2.visual_model_snapshots_035 ENABLE ROW LEVEL SECURITY;
ALTER TABLE aurora_v2.visual_holdout_scores_035 ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON aurora_v2.visual_model_snapshots_035 FROM PUBLIC,anon,authenticated;
REVOKE ALL ON aurora_v2.visual_holdout_scores_035 FROM PUBLIC,anon,authenticated;

CREATE OR REPLACE FUNCTION aurora_v2.archive_visual_model_035(
  p_dry_run boolean DEFAULT true
) RETURNS jsonb
LANGUAGE plpgsql SET search_path TO ''
AS $fn$
DECLARE v_model aurora_v2.visual_subspace_model_032%rowtype;
        v_added integer:=0;
BEGIN
 SELECT * INTO v_model FROM aurora_v2.visual_subspace_model_032
 WHERE run_id='bd873088-c812-4392-9098-ba608f3a338a'::uuid;
 IF NOT FOUND THEN RETURN jsonb_build_object('status','no_original_visual_model'); END IF;
 IF NOT p_dry_run THEN
  INSERT INTO aurora_v2.visual_model_snapshots_035
   (run_id,model_revision,source_basis,model_basis,active_rank,
    training_observations,train_through_observation_id,
    input_mean,learned_weights,original_training_at)
  VALUES (v_model.run_id,v_model.model_revision,v_model.source_basis,
    v_model.model_basis,v_model.active_rank,v_model.training_observations,
    v_model.last_observation_id,v_model.input_mean,v_model.learned_weights,
    v_model.trained_at)
  ON CONFLICT (run_id,model_revision) DO NOTHING;
  IF FOUND THEN v_added:=1; END IF;
 END IF;
 RETURN jsonb_build_object('model_revision',v_model.model_revision,
    'status',CASE WHEN p_dry_run THEN 'dry_run' ELSE 'snapshot_checked' END,
    'new_immutable_snapshots',v_added,'original_brain_mutations',0);
END;
$fn$;

CREATE OR REPLACE FUNCTION aurora_v2.score_genuine_eye_holdout_035(
  p_dry_run boolean DEFAULT true
) RETURNS jsonb
LANGUAGE plpgsql SET search_path TO ''
AS $fn$
DECLARE
 v_run CONSTANT uuid:='bd873088-c812-4392-9098-ba608f3a338a'::uuid;
 v_model aurora_v2.visual_subspace_model_032%rowtype;
 v_prev real[];
 v_recon double precision[];
 v_target double precision;
 v_projection double precision;
 v_mse double precision;
 v_previous_mse double precision;
 v_mean_mse double precision;
 v_n integer:=0;
 v_wins_prev integer:=0;
 v_wins_mean integer:=0;
 v_new integer:=0;
 v_total_mse double precision:=0;
 v_total_prev double precision:=0;
 v_total_mean double precision:=0;
 rec record; j integer; k integer; ix integer;
BEGIN
 IF NOT pg_try_advisory_xact_lock(41035,1) THEN
   RETURN jsonb_build_object('status','visual_holdout_busy');
 END IF;
 SELECT * INTO v_model FROM aurora_v2.visual_subspace_model_032
  WHERE run_id=v_run;
 IF NOT FOUND OR v_model.training_observations<2 THEN
   RETURN jsonb_build_object('status','needs_earlier_real_eye_training');
 END IF;
 IF v_model.source_basis IS DISTINCT FROM 'rgb48_patches_4x4_untrained_v1'
     OR array_length(v_model.input_mean,1)<>48
     OR array_length(v_model.learned_weights,1)<>384
     OR v_model.active_rank NOT BETWEEN 1 AND 8 THEN
   RETURN jsonb_build_object('status','feature_basis_mismatch_no_scoring');
 END IF;
 SELECT f.patch_rgb INTO v_prev
   FROM aurora_v2.visual_features_032 f
   WHERE f.run_id=v_run
     AND f.observation_id<=v_model.last_observation_id
     AND f.basis=v_model.source_basis
   ORDER BY f.observation_id DESC LIMIT 1;
 IF array_length(v_prev,1) IS DISTINCT FROM 48 THEN
   RETURN jsonb_build_object('status','missing_last_training_image');
 END IF;
 FOR rec IN
   SELECT f.observation_id,f.patch_rgb
   FROM aurora_v2.visual_features_032 f
   JOIN aurora_v2.visual_observations_031 o ON o.id=f.observation_id
   WHERE f.run_id=v_run AND f.observation_id>v_model.last_observation_id
     AND f.basis=v_model.source_basis
     AND o.source='actual_original_threejs_head_eye_camera'
     AND NOT EXISTS
       (SELECT 1 FROM aurora_v2.visual_holdout_scores_035 h
        WHERE h.observation_id=f.observation_id)
   ORDER BY f.observation_id
 LOOP
   v_recon:=array_fill(0.0::double precision,ARRAY[48]);
   FOR j IN 1..48 LOOP
     v_recon[j]:=v_model.input_mean[j]::double precision;
   END LOOP;
   FOR k IN 1..v_model.active_rank LOOP
     v_projection:=0;
     FOR j IN 1..48 LOOP
       ix:=(k-1)*48+j;
       v_projection:=v_projection+
        (rec.patch_rgb[j]::double precision-v_model.input_mean[j]::double precision)*
        v_model.learned_weights[ix]::double precision;
     END LOOP;
     FOR j IN 1..48 LOOP
       ix:=(k-1)*48+j;
       v_recon[j]:=v_recon[j]+v_projection*v_model.learned_weights[ix];
     END LOOP;
   END LOOP;
   v_mse:=0;v_previous_mse:=0;v_mean_mse:=0;
   FOR j IN 1..48 LOOP
     v_target:=rec.patch_rgb[j]::double precision;
     v_mse:=v_mse+(v_target-v_recon[j])^2;
     v_previous_mse:=v_previous_mse+(v_target-v_prev[j]::double precision)^2;
     v_mean_mse:=v_mean_mse+
       (v_target-v_model.input_mean[j]::double precision)^2;
   END LOOP;
   v_mse:=v_mse/48;v_previous_mse:=v_previous_mse/48;v_mean_mse:=v_mean_mse/48;
   v_n:=v_n+1;
   v_total_mse:=v_total_mse+v_mse;
   v_total_prev:=v_total_prev+v_previous_mse;
   v_total_mean:=v_total_mean+v_mean_mse;
   IF v_mse<v_previous_mse THEN v_wins_prev:=v_wins_prev+1; END IF;
   IF v_mse<v_mean_mse THEN v_wins_mean:=v_wins_mean+1; END IF;
   IF NOT p_dry_run THEN
     INSERT INTO aurora_v2.visual_holdout_scores_035
      (observation_id,run_id,model_revision,training_through_observation_id,
       training_observations,effective_rank,source_basis,reconstruction_mse,
       prior_eye_mse,training_mean_mse,reconstruction_beats_previous,
       reconstruction_beats_mean)
     VALUES(rec.observation_id,v_run,v_model.model_revision,
       v_model.last_observation_id,v_model.training_observations,
       v_model.active_rank,v_model.source_basis,
       v_mse,v_previous_mse,v_mean_mse,
       v_mse<v_previous_mse,v_mse<v_mean_mse)
     ON CONFLICT(observation_id) DO NOTHING;
     IF FOUND THEN v_new:=v_new+1; END IF;
   END IF;
   -- If several authentic eye observations arrived since training,
   -- the persistence comparator may use the immediately preceding
   -- observed image; the learned model remains frozen throughout.
   v_prev:=rec.patch_rgb;
 END LOOP;
 RETURN jsonb_build_object(
   'status',CASE WHEN p_dry_run THEN 'dry_run_only'
                 ELSE 'chronological_holdouts_scored' END,
   'source','one_original_aurora_real_eye_images_only',
   'model_revision_before_update',v_model.model_revision,
   'trained_through_observation_id',v_model.last_observation_id,
   'genuinely_unseen_observations',v_n,
   'new_persisted_scores',v_new,
   'wins_vs_last_image',v_wins_prev,
   'wins_vs_training_mean',v_wins_mean,
   'mean_reconstruction_mse',CASE WHEN v_n>0 THEN v_total_mse/v_n ELSE null END,
   'mean_previous_image_mse',CASE WHEN v_n>0 THEN v_total_prev/v_n ELSE null END,
   'mean_training_mean_mse',CASE WHEN v_n>0 THEN v_total_mean/v_n ELSE null END,
   'uses_new_image_as_input_for_reconstruction',true,
   'future_image_prediction_demonstrated',false,
   'object_recognition_demonstrated',false,
   'original_128_channel_brain_changed',false,
   'body_actions_requested',0);
END;
$fn$;

-- The only scheduled change is to Aurora's existing isolated visual lobe:
-- evaluate each new frame with OLD weights, then train and archive NEW weights.
CREATE OR REPLACE FUNCTION aurora_v2.learn_visual_experience_035(
  p_dry_run boolean DEFAULT true
) RETURNS jsonb LANGUAGE plpgsql SET search_path TO ''
AS $fn$
DECLARE v_pre jsonb;v_scores jsonb;v_new jsonb;v_post jsonb;
BEGIN
 v_pre:=aurora_v2.archive_visual_model_035(p_dry_run);
 v_scores:=aurora_v2.score_genuine_eye_holdout_035(p_dry_run);
 v_new:=aurora_v2.learn_visual_subspace_032(p_dry_run);
 v_post:=aurora_v2.archive_visual_model_035(p_dry_run);
 RETURN jsonb_build_object(
  'experiment','035','identity','one-original-Aurora',
  'pre_training_snapshot',v_pre,
  'never_before_seen_frame_evaluation',v_scores,
  'isolated_visual_learning',v_new,
  'post_training_snapshot',v_post,
  'original_neural_weights_changed',false,
  'original_memory_modified',false,
  'body_motor_commands',0,'dry_run',p_dry_run);
END;
$fn$;
REVOKE ALL ON FUNCTION aurora_v2.archive_visual_model_035(boolean)
 FROM PUBLIC,anon,authenticated;
REVOKE ALL ON FUNCTION aurora_v2.score_genuine_eye_holdout_035(boolean)
 FROM PUBLIC,anon,authenticated;
REVOKE ALL ON FUNCTION aurora_v2.learn_visual_experience_035(boolean)
 FROM PUBLIC,anon,authenticated;
