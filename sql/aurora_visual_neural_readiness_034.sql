-- Experiment 034: objective preconditions before testing an actual-eye
-- visual feature as input to Aurora's original 128-channel network.
-- This function is READ ONLY and never promotes a model.
CREATE OR REPLACE FUNCTION aurora_v2.visual_neural_readiness_034()
RETURNS jsonb LANGUAGE sql STABLE SET search_path TO ''
AS $fn$
WITH evidence AS (
 SELECT
  count(*)::integer AS n_eyes,
  count(*) FILTER (WHERE f.observation_id IS NOT NULL)::integer AS n_compact_codes,
  count(*) FILTER (WHERE l.neural_cycle_id IS NOT NULL)::integer AS n_neural_pairs,
  count(DISTINCT (round((o.eye_pose->>'x')::numeric,1),
                  round((o.eye_pose->>'z')::numeric,1)))::integer AS distinct_pose_cells,
  count(*) FILTER (WHERE o.rgb320_jpeg_base64 IS NOT NULL)::integer AS full_rgb,
  count(*) FILTER (WHERE l.target_visually_recognized IS TRUE)::integer AS independently_verified_visual_targets
 FROM aurora_v2.visual_observations_031 o
 LEFT JOIN aurora_v2.visual_features_032 f ON f.observation_id=o.id
 LEFT JOIN aurora_v2.visual_neural_links_034 l ON l.observation_id=o.id
 WHERE o.run_id='bd873088-c812-4392-9098-ba608f3a338a'::uuid
), policy AS (
 SELECT
   e.*,
   (e.n_eyes>=30 AND e.n_compact_codes>=30
    AND e.n_neural_pairs>=30 AND e.distinct_pose_cells>=6
    AND e.full_rgb>=30) AS enough_samples_for_experiment
 FROM evidence e
)
SELECT jsonb_build_object(
 'experiment','034','run_id','bd873088-c812-4392-9098-ba608f3a338a',
 'original_eye_images',n_eyes,'compact_codes',n_compact_codes,
 'paired_neural_cycles',n_neural_pairs,
 'distinct_eye_pose_cells',distinct_pose_cells,
 'preserved_full_rgb_frames',full_rgb,
 'visually_verified_targets',independently_verified_visual_targets,
 'min_samples_for_later_holdout_test',30,'min_independent_pose_cells',6,
 'ready_for_future_holdout_benchmark',enough_samples_for_experiment,
 'ready_to_promote_to_original_brain',false,
 'recognition_demonstrated',false,
 'intentional_motor_actions_created',0
) FROM policy;
$fn$;
REVOKE ALL ON FUNCTION aurora_v2.visual_neural_readiness_034()
  FROM PUBLIC,anon,authenticated;
