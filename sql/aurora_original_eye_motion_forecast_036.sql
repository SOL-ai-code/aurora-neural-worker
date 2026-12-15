-- Experiment 036: image transition prediction conditioned on ACTUAL recorded
-- between-eye camera movement, using no current-frame pixels as an input.
-- The AFTER-movement pose is known; this is NOT a promise to predict the
-- result of a future yet-unexecuted motor command.
-- Own neural model: 5 -> 48 action-conditioned linear residual with
-- 240 trained weights (ridge regularization lambda=1), no pretrained LLM.
-- Strict walk-forward: fit only pairs of original images BEFORE each query.
-- Original 128-channel brain, autobiography, physics and motors untouched.
CREATE TABLE IF NOT EXISTS aurora_v2.visual_motion_forecasts_036 (
 observation_id bigint PRIMARY KEY REFERENCES aurora_v2.visual_observations_031(id),
 run_id uuid NOT NULL REFERENCES aurora_v2.runs(id),
 preceding_observation_id bigint NOT NULL
    REFERENCES aurora_v2.visual_observations_031(id),
 trained_through_observation_id bigint NOT NULL
    REFERENCES aurora_v2.visual_observations_031(id),
 training_transitions integer NOT NULL CHECK (training_transitions >= 2),
 model_basis text NOT NULL DEFAULT 'original_eye_linear_motion_residual_036_v1'
   CHECK(model_basis='original_eye_linear_motion_residual_036_v1'),
 trainable_parameters integer NOT NULL DEFAULT 240 CHECK(trainable_parameters=240),
 ridge_lambda double precision NOT NULL DEFAULT 1.0 CHECK(ridge_lambda=1.0),
 learned_weights real[] NOT NULL CHECK(array_length(learned_weights,1)=240),
 observed_pose_change real[] NOT NULL CHECK(array_length(observed_pose_change,1)=4),
 predicted_visual_change real[] NOT NULL CHECK(array_length(predicted_visual_change,1)=48),
 learned_forecast_mse double precision NOT NULL CHECK(learned_forecast_mse>=0),
 unchanged_eye_mse double precision NOT NULL CHECK(unchanged_eye_mse>=0),
 training_mean_change_mse double precision NOT NULL CHECK(training_mean_change_mse>=0),
 beats_unchanged_eye boolean NOT NULL,
 beats_mean_change boolean NOT NULL,
 learned_visual_label boolean NOT NULL DEFAULT false CHECK(learned_visual_label=false),
 actual_future_motor_command_known boolean NOT NULL DEFAULT false CHECK(actual_future_motor_command_known=false),
 original_neural_state_modified boolean NOT NULL DEFAULT false CHECK(original_neural_state_modified=false),
 original_motor_state_modified boolean NOT NULL DEFAULT false CHECK(original_motor_state_modified=false),
 stored_at timestamptz NOT NULL DEFAULT now(),
 CHECK (trained_through_observation_id<observation_id),
 CHECK (preceding_observation_id<observation_id),
 CHECK (trained_through_observation_id<=preceding_observation_id)
);
CREATE INDEX IF NOT EXISTS visual_motion_036_run_recent
 ON aurora_v2.visual_motion_forecasts_036(run_id,observation_id DESC);
ALTER TABLE aurora_v2.visual_motion_forecasts_036 ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON aurora_v2.visual_motion_forecasts_036 FROM PUBLIC,anon,authenticated;

CREATE OR REPLACE FUNCTION aurora_v2.score_original_eye_motion_prediction_036(
 p_dry_run boolean DEFAULT true
) RETURNS jsonb
LANGUAGE plpgsql
SET search_path TO ''
AS $fn$
DECLARE
  v_run CONSTANT uuid:='bd873088-c812-4392-9098-ba608f3a338a'::uuid;
  v_lambda CONSTANT double precision:=1.0;
  v_xx double precision[];
  v_xy double precision[];
  v_mean_delta double precision[];
  v_pred_delta real[];
  v_weights real[];
  v_prev_rgb real[];
  v_prev_pose jsonb;
  v_last_train_id bigint;
  v_test_x double precision[];
  v_train_x double precision[];
  v_ridge_mse double precision;
  v_none_mse double precision;
  v_mean_mse double precision;
  v_prediction double precision;
  v_avg_prediction double precision;
  v_observed double precision;
  v_dyaw double precision;
  v_norm double precision;
  v_factor double precision;
  v_n integer;
  v_tests integer:=0;
  v_added integer:=0;
  v_wins_none integer:=0;
  v_wins_mean integer:=0;
  v_sum_model double precision:=0;
  v_sum_none double precision:=0;
  v_sum_mean double precision:=0;
  i integer;j integer;k integer; ix integer;
  tst record; train record;
BEGIN
 IF NOT pg_try_advisory_xact_lock(41036,1) THEN
  RETURN jsonb_build_object('status','training_gate_busy');
 END IF;
 FOR tst IN
   SELECT f.observation_id,f.patch_rgb,o.eye_pose,o.captured_at
     FROM aurora_v2.visual_features_032 f
     JOIN aurora_v2.visual_observations_031 o
       ON o.id=f.observation_id
     WHERE f.run_id=v_run
       AND f.basis='rgb48_patches_4x4_untrained_v1'
       AND o.source='actual_original_threejs_head_eye_camera'
       AND NOT EXISTS(
         SELECT 1 FROM aurora_v2.visual_motion_forecasts_036 saved
         WHERE saved.observation_id=f.observation_id)
     ORDER BY f.observation_id
 LOOP
   -- For EVERY test, training history is limited to photos that existed
   -- before this frame. DO NOT feed the new visual observation as features.
   v_xx:=array_fill(0.0::double precision,ARRAY[25]);
   v_xy:=array_fill(0.0::double precision,ARRAY[240]);
   v_mean_delta:=array_fill(0.0::double precision,ARRAY[48]);
   v_n:=0;
   v_last_train_id:=null;
   v_prev_rgb:=null;
   v_prev_pose:=null;
   FOR train IN
      WITH ordered AS (
       SELECT f.observation_id, f.patch_rgb, o.eye_pose,o.captured_at,
              lag(f.patch_rgb) OVER(ORDER BY f.observation_id) prev_rgb,
              lag(o.eye_pose) OVER(ORDER BY f.observation_id) prev_pose,
              lag(o.captured_at) OVER(ORDER BY f.observation_id) prev_time
        FROM aurora_v2.visual_features_032 f
        JOIN aurora_v2.visual_observations_031 o ON o.id=f.observation_id
        WHERE f.run_id=v_run AND f.observation_id<tst.observation_id
          AND f.basis='rgb48_patches_4x4_untrained_v1'
          AND o.source='actual_original_threejs_head_eye_camera'
       )
       SELECT * FROM ordered ORDER BY observation_id
   LOOP
      -- Only strictly chronological motor/viewpoint transition pairs.
      IF train.prev_rgb IS NOT NULL THEN
        IF train.captured_at<=train.prev_time OR
           train.eye_pose IS NULL OR train.prev_pose IS NULL THEN
           CONTINUE;
        END IF;
        v_dyaw:=(train.eye_pose->>'yaw')::double precision
                 -(train.prev_pose->>'yaw')::double precision;
        v_train_x:=ARRAY[
          1.0,
          (train.eye_pose->>'x')::double precision -
            (train.prev_pose->>'x')::double precision,
          (train.eye_pose->>'z')::double precision -
            (train.prev_pose->>'z')::double precision,
          sin(v_dyaw), 1-cos(v_dyaw)
        ];
        IF array_length(train.patch_rgb,1) IS DISTINCT FROM 48 OR
           array_length(train.prev_rgb,1) IS DISTINCT FROM 48 THEN
           CONTINUE;
        END IF;
        v_n:=v_n+1;
        FOR i IN 1..5 LOOP
          FOR k IN 1..5 LOOP
            ix:=(i-1)*5+k;
            v_xx[ix]:=v_xx[ix]+v_train_x[i]*v_train_x[k];
          END LOOP;
          FOR j IN 1..48 LOOP
            ix:=(i-1)*48+j;
            v_xy[ix]:=v_xy[ix]+v_train_x[i]*
              (train.patch_rgb[j]::double precision-
               train.prev_rgb[j]::double precision);
          END LOOP;
        END LOOP;
        FOR j IN 1..48 LOOP
           v_mean_delta[j]:=v_mean_delta[j]+
               (train.patch_rgb[j]::double precision-
                train.prev_rgb[j]::double precision);
        END LOOP;
      END IF;
      v_prev_rgb:=train.patch_rgb;
      v_prev_pose:=train.eye_pose;
      v_last_train_id:=train.observation_id;
   END LOOP;
   IF v_n<2 OR v_prev_rgb IS NULL OR
      v_last_train_id IS NULL OR
      tst.captured_at<=(
       SELECT o.captured_at FROM aurora_v2.visual_observations_031 o
       WHERE o.id=v_last_train_id
      ) THEN
      CONTINUE;
   END IF;

   -- Fixed ridge regularization; no holdout-driven selection of lambda.
   FOR i IN 1..5 LOOP
      v_xx[(i-1)*5+i]:=v_xx[(i-1)*5+i]+v_lambda;
   END LOOP;
   -- Gauss-Jordan solves the five independent output-channel regressors
   -- simultaneously. This learns 5x48=240 weights, from genuine eye
   -- transitions only. No semantic labels or target database properties.
   FOR i IN 1..5 LOOP
      v_norm:=v_xx[(i-1)*5+i];
      IF abs(v_norm)<0.00000001 OR v_norm='NaN'::double precision THEN
        RAISE EXCEPTION 'Original eye ridge regressor is singular';
      END IF;
      FOR k IN 1..5 LOOP
        ix:=(i-1)*5+k;
        v_xx[ix]:=v_xx[ix]/v_norm;
      END LOOP;
      FOR j IN 1..48 LOOP
        ix:=(i-1)*48+j;
        v_xy[ix]:=v_xy[ix]/v_norm;
      END LOOP;
      FOR k IN 1..5 LOOP
        IF k<>i THEN
          v_factor:=v_xx[(k-1)*5+i];
          FOR j IN 1..5 LOOP
            ix:=(k-1)*5+j;
            v_xx[ix]:=v_xx[ix]-v_factor*v_xx[(i-1)*5+j];
          END LOOP;
          FOR j IN 1..48 LOOP
            ix:=(k-1)*48+j;
            v_xy[ix]:=v_xy[ix]-v_factor*v_xy[(i-1)*48+j];
          END LOOP;
        END IF;
      END LOOP;
   END LOOP;
   v_dyaw:=(tst.eye_pose->>'yaw')::double precision
       -(v_prev_pose->>'yaw')::double precision;
   v_test_x:=ARRAY[
      1.0,
      (tst.eye_pose->>'x')::double precision -
        (v_prev_pose->>'x')::double precision,
      (tst.eye_pose->>'z')::double precision -
        (v_prev_pose->>'z')::double precision,
      sin(v_dyaw),1-cos(v_dyaw)
   ];
   v_ridge_mse:=0;v_none_mse:=0;v_mean_mse:=0;
   v_pred_delta:=array_fill(0.0::real,ARRAY[48]);
   FOR j IN 1..48 LOOP
      v_prediction:=0;
      FOR i IN 1..5 LOOP
        v_prediction:=v_prediction+
          v_test_x[i]*v_xy[(i-1)*48+j];
      END LOOP;
      v_pred_delta[j]:=v_prediction::real;
      -- Only now consult the test visual target to SCORE prediction.
      v_observed:=tst.patch_rgb[j]::double precision;
      v_prediction:=greatest(0.0,least(1.0,
        v_prev_rgb[j]::double precision+v_prediction));
      v_avg_prediction:=greatest(0.0,least(1.0,
        v_prev_rgb[j]::double precision+v_mean_delta[j]/v_n));
      v_ridge_mse:=v_ridge_mse+(v_observed-v_prediction)^2;
      v_none_mse:=v_none_mse+
        (v_observed-v_prev_rgb[j]::double precision)^2;
      v_mean_mse:=v_mean_mse+(v_observed-v_avg_prediction)^2;
   END LOOP;
   v_ridge_mse:=v_ridge_mse/48;
   v_none_mse:=v_none_mse/48;
   v_mean_mse:=v_mean_mse/48;
   v_tests:=v_tests+1;
   v_sum_model:=v_sum_model+v_ridge_mse;
   v_sum_none:=v_sum_none+v_none_mse;
   v_sum_mean:=v_sum_mean+v_mean_mse;
   IF v_ridge_mse<v_none_mse THEN v_wins_none:=v_wins_none+1; END IF;
   IF v_ridge_mse<v_mean_mse THEN v_wins_mean:=v_wins_mean+1; END IF;
   IF NOT p_dry_run THEN
      SELECT ARRAY(
        SELECT v_xy[idx]::real FROM generate_series(1,240) AS idx
      ) INTO v_weights;
      INSERT INTO aurora_v2.visual_motion_forecasts_036 (
        observation_id,run_id,preceding_observation_id,
        trained_through_observation_id,training_transitions,
        learned_weights,observed_pose_change,predicted_visual_change,
        learned_forecast_mse,unchanged_eye_mse,training_mean_change_mse,
        beats_unchanged_eye,beats_mean_change)
      VALUES(
        tst.observation_id,v_run,v_last_train_id,
        v_last_train_id,v_n,v_weights,
        ARRAY[v_test_x[2],v_test_x[3],v_test_x[4],v_test_x[5]]::real[],
        v_pred_delta,v_ridge_mse,v_none_mse,v_mean_mse,
        v_ridge_mse<v_none_mse,v_ridge_mse<v_mean_mse
      );
      v_added:=v_added+1;
   END IF;
 END LOOP;
 RETURN jsonb_build_object(
   'experiment','036','status',CASE WHEN p_dry_run THEN 'dry_run_only'
      ELSE 'motion_conditioned_visual_holdouts_scored' END,
   'identity','one_original_aurora',
   'original_eye_transition_tests',v_tests,
   'new_persisted_holdouts',v_added,
   'wins_vs_reusing_last_eye_image',v_wins_none,
   'wins_vs_mean_previous_motion_change',v_wins_mean,
   'average_motion_conditioned_prediction_mse',
      CASE WHEN v_tests>0 THEN v_sum_model/v_tests ELSE null END,
   'average_previous_image_baseline_mse',
      CASE WHEN v_tests>0 THEN v_sum_none/v_tests ELSE null END,
   'average_mean_motion_change_baseline_mse',
      CASE WHEN v_tests>0 THEN v_sum_mean/v_tests ELSE null END,
   'uses_future_frame_pixels_as_model_inputs',false,
   'conditioning_after_actual_pose_observed',true,
   'prediction_before_motor_movement_demonstrated',false,
   'learning_from_pretrained_llm',false,
   'neural_motor_control_unchanged',true,'original_memories_unchanged',true,
   'no_artificial_camera_movements',true);
END;
$fn$;
REVOKE ALL ON FUNCTION aurora_v2.score_original_eye_motion_prediction_036(boolean)
 FROM PUBLIC,anon,authenticated;
