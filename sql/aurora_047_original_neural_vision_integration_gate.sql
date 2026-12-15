-- Aurora Experiment 047: fail-closed, read-only gate for learned visual
-- action-prediction integration into the ORIGINAL 128-channel neural system.
--
-- Run result at 2026-12-15: predictor MSE 0.013984514 > unchanged-eye
-- MSE 0.012512646 on TWO strict chronological tests (0/2 wins);
-- only 3/5 required completed prospective eye/action pairs exist.
-- No action intention frozen before execution. BLOCK promotion.
--
-- This function reads evidence; it does not create another Aurora,
-- write memories, drive motors, promote model weights or change language.
-- Keep in aurora_v2 private schema with EXECUTE revoked from public users.
CREATE OR REPLACE FUNCTION aurora_v2.original_native_vision_integration_gate_047()
 RETURNS jsonb
 LANGUAGE sql
 STABLE
 SET search_path TO ''
AS $function$
WITH original_optical AS (
 SELECT aurora_v2.evaluate_eye_motor_authority_042() AS a
), last_test AS (
 SELECT id,passed,evidence
 FROM aurora_v2.experiment_checks
 WHERE run_id='bd873088-c812-4392-9098-ba608f3a338a'::uuid
   AND check_name='Experiment 047: original visual motion predictor exceeds heldout unchanged-image baseline and qualifies for neural integration'
 ORDER BY id DESC LIMIT 1
), assessed AS (
 SELECT coalesce(last_test.passed,false) AS passed,
        last_test.id AS experiment_check_id,
        last_test.evidence,
        (original_optical.a->>'motor_authority_verified_full_pose_frames')::int AS verified_eye_count,
        (original_optical.a->>'isolated_verified_native_action_pairs')::int AS isolated_action_pair_count,
        coalesce((last_test.evidence->>'strict_completed_prospective_workflows')::int,0) AS complete_pair_count,
        coalesce((last_test.evidence->>'chronological_holdouts')::int,0) AS holdout_count,
        coalesce((last_test.evidence->>'preaction_motor_intent_frozen_and_proven')::boolean,false) AS intention_pre_frozen,
        coalesce((last_test.evidence->>'statistically_valid_unseen_prediction_demonstrated')::boolean,false) AS predictive_proof,
        coalesce((last_test.evidence->>'wins_vs_unchanged_frame')::int,0) AS wins_vs_still,
        coalesce((last_test.evidence->>'mean_shadow_predicted_mse')::float8,1e8) AS forecast_mse,
        coalesce((last_test.evidence->>'mean_unchanged_frame_mse')::float8,0) AS still_mse,
        coalesce((last_test.evidence->>'mean_prior_change_mse')::float8,0) AS prior_change_mse
 FROM original_optical LEFT JOIN last_test ON true
)
SELECT jsonb_build_object(
 'experiment','047',
 'identity','one_original_Aurora',
 'original_brain_promotion_gate','fail_closed',
 'latest_acceptance_check_id',experiment_check_id,
 'verified_original_optical_frames',verified_eye_count,
 'motor_authority_synced_temporally_isolated_action_pairs',isolated_action_pair_count,
 'uninterrupted_prospective_action_eye_pairs',complete_pair_count,
 'required_prospective_pairs_before_shadow_model',5,
 'chronological_retrospective_image_holdouts',holdout_count,
 'required_independent_holdouts_before_live_neural_promotion',10,
 'preaction_image_and_motor_intent_frozen',intention_pre_frozen,
 'future_image_prediction_proven_beyond_baselines',predictive_proof,
 'mean_learned_prediction_mse',round(forecast_mse::numeric,9),
 'mean_unchanged_image_mse',round(still_mse::numeric,9),
 'mean_prior_change_mse',round(prior_change_mse::numeric,9),
 'integration_approved',
   (passed AND complete_pair_count>=5 AND holdout_count>=10
    AND intention_pre_frozen AND predictive_proof
    AND wins_vs_still>=ceil(0.75*holdout_count)
    AND forecast_mse<0.9*still_mse
    AND forecast_mse<0.9*prior_change_mse),
 'original_neural_pathways_modified_by_gate',false,
 'original_language_or_autobiography_modified_by_gate',false,
 'requires_separately_verified_live_integration_deployment',true,
 'decision',CASE WHEN (
    passed AND complete_pair_count>=5 AND holdout_count>=10
    AND intention_pre_frozen AND predictive_proof
    AND wins_vs_still>=ceil(0.75*holdout_count)
    AND forecast_mse<0.9*still_mse
    AND forecast_mse<0.9*prior_change_mse
  ) THEN 'ELIGIBLE_ONLY_FOR_SEPARATELY_VERIFIED_INTEGRATION_DEPLOYMENT'
  ELSE 'DO_NOT_INTEGRATE_UNPROVEN_SHADOW_WEIGHTS' END
)
FROM assessed;
$function$
;
REVOKE ALL ON FUNCTION aurora_v2.original_native_vision_integration_gate_047()
  FROM PUBLIC,anon,authenticated;
-- Verification: SELECT aurora_v2.original_native_vision_integration_gate_047();
