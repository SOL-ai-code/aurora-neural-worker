-- Experiment 032 — an actual tiny visual subspace LEARNED from Aurora's
-- ORIGINAL stored eye frames. No external LLM, no object names, no labels,
-- no preset semantic features, no new Aurora run and no motor commands.
-- This is NOT a validated semantic recognizer and NOT promoted into the
-- original 128-channel executive.
CREATE TABLE IF NOT EXISTS aurora_v2.visual_subspace_model_032 (
  run_id uuid PRIMARY KEY REFERENCES aurora_v2.runs(id),
  source_basis text NOT NULL CHECK(source_basis='rgb48_patches_4x4_untrained_v1'),
  model_basis text NOT NULL CHECK(model_basis='aurora032_eye_linear_subspace_v1'),
  model_revision integer NOT NULL CHECK(model_revision>=1),
  input_dim integer NOT NULL DEFAULT 48 CHECK(input_dim=48),
  latent_dim integer NOT NULL DEFAULT 8 CHECK(latent_dim=8),
  active_rank integer NOT NULL CHECK(active_rank BETWEEN 1 AND 8),
  input_mean real[] NOT NULL CHECK(array_length(input_mean,1)=48),
  learned_weights real[] NOT NULL CHECK(array_length(learned_weights,1)=384),
  training_observations integer NOT NULL CHECK(training_observations>=2),
  last_observation_id bigint NOT NULL,
  mean_train_reconstruction_error double precision NOT NULL
    CHECK(mean_train_reconstruction_error>=0),
  trained_at timestamptz NOT NULL DEFAULT now(),
  promoted boolean NOT NULL DEFAULT false CHECK(promoted=false)
);
CREATE TABLE IF NOT EXISTS aurora_v2.visual_subspace_codes_032 (
  observation_id bigint PRIMARY KEY
    REFERENCES aurora_v2.visual_observations_031(id) ON DELETE RESTRICT,
  run_id uuid NOT NULL REFERENCES aurora_v2.runs(id),
  model_revision integer NOT NULL,
  latent real[] NOT NULL CHECK(array_length(latent,1)=8),
  reconstruction_error double precision NOT NULL CHECK(reconstruction_error>=0),
  encoded_at timestamptz NOT NULL DEFAULT now(),
  promoted boolean NOT NULL DEFAULT false CHECK(promoted=false)
);
CREATE INDEX IF NOT EXISTS visual_subspace_codes_032_by_run
 ON aurora_v2.visual_subspace_codes_032(run_id,model_revision);
CREATE TABLE IF NOT EXISTS aurora_v2.visual_subspace_trials_032 (
  id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  run_id uuid NOT NULL REFERENCES aurora_v2.runs(id),
  model_revision integer NOT NULL,
  observation_count integer NOT NULL,
  effective_rank integer NOT NULL,
  train_reconstruction_error double precision NOT NULL,
  holdout_generalization_tested boolean NOT NULL DEFAULT false
    CHECK(holdout_generalization_tested=false),
  original_brain_updated boolean NOT NULL DEFAULT false
    CHECK(original_brain_updated=false),
  created_at timestamptz NOT NULL DEFAULT now()
);
ALTER TABLE aurora_v2.visual_subspace_model_032 ENABLE ROW LEVEL SECURITY;
ALTER TABLE aurora_v2.visual_subspace_codes_032 ENABLE ROW LEVEL SECURITY;
ALTER TABLE aurora_v2.visual_subspace_trials_032 ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON aurora_v2.visual_subspace_model_032 FROM PUBLIC,anon,authenticated;
REVOKE ALL ON aurora_v2.visual_subspace_codes_032 FROM PUBLIC,anon,authenticated;
REVOKE ALL ON aurora_v2.visual_subspace_trials_032 FROM PUBLIC,anon,authenticated;

CREATE OR REPLACE FUNCTION aurora_v2.learn_visual_subspace_032(
  p_dry_run boolean DEFAULT true
) RETURNS jsonb LANGUAGE plpgsql
SET search_path TO ''
AS $body$
DECLARE
  v_run CONSTANT uuid := 'bd873088-c812-4392-9098-ba608f3a338a'::uuid;
  v_num integer; v_last bigint; v_previous bigint; v_prev_rev integer;
  v_rev integer; v_rank integer := 0;
  v_means double precision[] := array_fill(0.0::double precision,ARRAY[48]);
  v_basis double precision[] := array_fill(0.0::double precision,ARRAY[384]);
  v_temp double precision[] := array_fill(0.0::double precision,ARRAY[48]);
  v_recon double precision[] := array_fill(0.0::double precision,ARRAY[48]);
  v_codes real[]; v_real_means real[]; v_real_basis real[];
  v_proj double precision; v_norm double precision;
  v_err double precision; v_err_total double precision := 0;
  rec record; j integer; k integer; idx integer;
BEGIN
  IF NOT pg_try_advisory_xact_lock(41032,1) THEN
    RETURN jsonb_build_object('status','training_lock_busy');
  END IF;
  IF NOT EXISTS (SELECT 1 FROM aurora_v2.runs
                 WHERE id=v_run AND current_world='bedroom') THEN
    RETURN jsonb_build_object('status','original_aurora_not_available');
  END IF;
  SELECT count(*)::integer,max(observation_id)::bigint
   INTO v_num,v_last
   FROM aurora_v2.visual_features_032
   WHERE run_id=v_run AND basis='rgb48_patches_4x4_untrained_v1';
  IF v_num < 2 THEN
    RETURN jsonb_build_object('status','insufficient_real_eye_experiences',
      'available',v_num,'minimum',2,'source','original_3d_eye_only');
  END IF;
  SELECT model_revision,last_observation_id INTO v_prev_rev,v_previous
    FROM aurora_v2.visual_subspace_model_032 WHERE run_id=v_run;
  IF v_previous IS NOT NULL AND v_previous>=v_last THEN
    RETURN jsonb_build_object('status','up_to_date','revision',v_prev_rev,
      'source_observations',v_num);
  END IF;
  v_rev:=coalesce(v_prev_rev,0)+1;

  -- Every mean value comes only from pixel-derived RGB values in the
  -- original, private head-eye observations: no semantic input.
  FOR rec IN
    SELECT patch_rgb FROM aurora_v2.visual_features_032
    WHERE run_id=v_run AND basis='rgb48_patches_4x4_untrained_v1'
    ORDER BY observation_id
  LOOP
    FOR j IN 1..48 LOOP
      v_means[j]:=v_means[j]+rec.patch_rgb[j]::double precision;
    END LOOP;
  END LOOP;
  FOR j IN 1..48 LOOP v_means[j]:=v_means[j]/v_num; END LOOP;

  -- Train a reversible 48->8 linear visual lobe by deterministic Gram-Schmidt
  -- over actual centered experiences. Capacity is only 384 weights.
  -- It is NOT a word-based classifier and NEVER issues body commands.
  FOR rec IN
    SELECT patch_rgb FROM aurora_v2.visual_features_032
    WHERE run_id=v_run AND basis='rgb48_patches_4x4_untrained_v1'
    ORDER BY observation_id
  LOOP
    EXIT WHEN v_rank>=8;
    FOR j IN 1..48 LOOP
      v_temp[j]:=rec.patch_rgb[j]::double precision-v_means[j];
    END LOOP;
    FOR k IN 1..v_rank LOOP
      v_proj:=0;
      FOR j IN 1..48 LOOP
        idx:=(k-1)*48+j;
        v_proj:=v_proj+v_temp[j]*v_basis[idx];
      END LOOP;
      FOR j IN 1..48 LOOP
        idx:=(k-1)*48+j;
        v_temp[j]:=v_temp[j]-v_proj*v_basis[idx];
      END LOOP;
    END LOOP;
    v_norm:=0;
    FOR j IN 1..48 LOOP v_norm:=v_norm+v_temp[j]*v_temp[j]; END LOOP;
    v_norm:=sqrt(v_norm);
    IF v_norm>0.015 THEN
      v_rank:=v_rank+1;
      FOR j IN 1..48 LOOP
        v_basis[(v_rank-1)*48+j]:=v_temp[j]/v_norm;
      END LOOP;
    END IF;
  END LOOP;
  IF v_rank=0 THEN
    RETURN jsonb_build_object('status','no_distinct_visual_variation',
      'observations',v_num,'no_forced_learning',true);
  END IF;

  -- Re-encode all previously saved original-eye images to the NEW revision,
  -- never mix coordinates from incompatible feature bases.
  FOR rec IN
    SELECT observation_id,patch_rgb FROM aurora_v2.visual_features_032
    WHERE run_id=v_run AND basis='rgb48_patches_4x4_untrained_v1'
    ORDER BY observation_id
  LOOP
    v_codes:=array_fill(0.0::real,ARRAY[8]);
    FOR j IN 1..48 LOOP v_recon[j]:=v_means[j]; END LOOP;
    FOR k IN 1..v_rank LOOP
      v_proj:=0;
      FOR j IN 1..48 LOOP
        idx:=(k-1)*48+j;
        v_proj:=v_proj+(rec.patch_rgb[j]::double precision-v_means[j])*v_basis[idx];
      END LOOP;
      v_codes[k]:=v_proj::real;
      FOR j IN 1..48 LOOP
        idx:=(k-1)*48+j;
        v_recon[j]:=v_recon[j]+v_proj*v_basis[idx];
      END LOOP;
    END LOOP;
    v_err:=0;
    FOR j IN 1..48 LOOP
      v_err:=v_err+(rec.patch_rgb[j]::double precision-v_recon[j])^2;
    END LOOP;
    v_err:=v_err/48.0;
    v_err_total:=v_err_total+v_err;
    IF NOT p_dry_run THEN
      INSERT INTO aurora_v2.visual_subspace_codes_032
        (observation_id,run_id,model_revision,latent,reconstruction_error)
      VALUES (rec.observation_id,v_run,v_rev,v_codes,v_err)
      ON CONFLICT(observation_id) DO UPDATE
       SET model_revision=excluded.model_revision,
           latent=excluded.latent,
           reconstruction_error=excluded.reconstruction_error,
           encoded_at=now();
    END IF;
  END LOOP;
  v_err_total:=v_err_total/v_num;

  IF NOT p_dry_run THEN
    SELECT ARRAY(SELECT x::real FROM unnest(v_means) x) INTO v_real_means;
    SELECT ARRAY(SELECT x::real FROM unnest(v_basis) x) INTO v_real_basis;
    INSERT INTO aurora_v2.visual_subspace_model_032
      (run_id,source_basis,model_basis,model_revision,active_rank,input_mean,
       learned_weights,training_observations,last_observation_id,
       mean_train_reconstruction_error)
    VALUES(v_run,'rgb48_patches_4x4_untrained_v1',
           'aurora032_eye_linear_subspace_v1',v_rev,v_rank,v_real_means,
           v_real_basis,v_num,v_last,v_err_total)
    ON CONFLICT(run_id) DO UPDATE
      SET model_revision=excluded.model_revision,
          active_rank=excluded.active_rank,
          input_mean=excluded.input_mean,
          learned_weights=excluded.learned_weights,
          training_observations=excluded.training_observations,
          last_observation_id=excluded.last_observation_id,
          mean_train_reconstruction_error=excluded.mean_train_reconstruction_error,
          trained_at=now();
    INSERT INTO aurora_v2.visual_subspace_trials_032
      (run_id,model_revision,observation_count,effective_rank,
       train_reconstruction_error)
    VALUES(v_run,v_rev,v_num,v_rank,v_err_total);
  END IF;

  RETURN jsonb_build_object(
    'status',CASE WHEN p_dry_run THEN 'dry_run_only'
                  ELSE 'provisional_visual_subspace_trained' END,
    'revision',v_rev,'original_eye_observations',v_num,
    'source', 'private_original_head_eye_rgb_patch_summaries',
    'input_dimensions',48,'latent_dimensions',8,'learned_rank',v_rank,
    'learned_weights',384,'mean_training_reconstruction_mse',v_err_total,
    'trained_from_experience',true,'no_external_llm',true,
    'model_promoted_to_original_executive',false,
    'generalization_tested',false,
    'original_memory_and_motor_state_modified',false);
END;
$body$;
REVOKE ALL ON FUNCTION aurora_v2.learn_visual_subspace_032(boolean)
 FROM PUBLIC,anon,authenticated;
