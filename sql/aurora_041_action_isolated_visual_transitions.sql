-- Aurora Experiment 041: corrected in Experiment 042.
-- Only an original-eye pair with authoritative motor-pose synchronization
-- at BOTH capture times can serve as a causal action-specific training gate.
-- Older original images remain intact for visual memory, but their
-- interpolating avatar poses cannot certify action-conditioned experience.
-- SECURITY INVOKER, private research schema, no brain or motor changes.
CREATE OR REPLACE FUNCTION aurora_v2.evaluate_native_action_isolated_eye_041()
 RETURNS jsonb
 LANGUAGE sql
 STABLE
 SET search_path TO ''
AS $function$
WITH real_eyes AS (
  SELECT o.id, o.captured_at, o.eye_pose, o.image_phash_64,
         f.patch_rgb,
         lag(o.id) OVER (ORDER BY o.id) AS prior_id,
         lag(o.captured_at) OVER (ORDER BY o.id) AS prior_at,
         lag(o.image_phash_64) OVER (ORDER BY o.id) AS prior_hash,
         lag(f.patch_rgb) OVER (ORDER BY o.id) AS prior_patch,
         lag(o.eye_pose) OVER (ORDER BY o.id) AS prior_pose
  FROM aurora_v2.visual_observations_031 o
  JOIN aurora_v2.visual_features_032 f ON f.observation_id=o.id
   AND f.run_id=o.run_id
   AND f.basis='rgb48_patches_4x4_untrained_v1'
  WHERE o.run_id='bd873088-c812-4392-9098-ba608f3a338a'::uuid
    AND o.source='actual_original_threejs_head_eye_camera'
    AND o.eye_pose->>'optical_pose_version'='original_articulated_head_eye_036_v1'
), inspected AS (
 SELECT e.*,
   a.action_count,
   a.native_action_count,
   a.completed_action_count,
   a.action_ids,
   a.action_kinds,
   a.first_action_at,
   a.last_action_at,
   (
      SELECT avg(power(v.x::double precision-w.x::double precision,2))
      FROM unnest(e.patch_rgb) WITH ORDINALITY v(x,j)
      JOIN unnest(e.prior_patch) WITH ORDINALITY w(x,j) ON w.j=v.j
   ) AS change_mse,
   CASE WHEN e.image_phash_64 ~ '^[0-9a-f]{16}$' AND
             e.prior_hash ~ '^[0-9a-f]{16}$' THEN
       bit_count((('x'||trim(e.image_phash_64))::bit(64)) #
                 (('x'||trim(e.prior_hash))::bit(64)))
   ELSE NULL END AS phash_bit_changes
 FROM real_eyes e
 LEFT JOIN LATERAL (
  SELECT count(*)::int AS action_count,
    count(*) FILTER(WHERE a.world_result->>'executed'='true' AND
       g.origin='self_initiated' AND g.status='completed' AND
       g.outcome->'intent_binding'->>'source'='original_native_neural_cycle' AND
       g.outcome->>'controller_version'='neural_body_gate_v2' AND
       g.outcome->>'source_neural_channels'='128'
    )::int AS native_action_count,
    count(*) FILTER(WHERE a.world_result->>'executed'='true')::int AS completed_action_count,
    COALESCE(jsonb_agg(a.id ORDER BY a.id) FILTER(WHERE a.id IS NOT NULL),'[]'::jsonb) AS action_ids,
    COALESCE(jsonb_agg(a.kind ORDER BY a.id) FILTER(WHERE a.id IS NOT NULL),'[]'::jsonb) AS action_kinds,
    min(a.created_at) AS first_action_at,
    max(a.created_at) AS last_action_at
  FROM aurora_v2.actions a
  LEFT JOIN aurora_v2.motor_goals g ON
    g.run_id=a.run_id AND g.last_action_id=a.id
  WHERE a.run_id='bd873088-c812-4392-9098-ba608f3a338a'::uuid
    AND e.prior_at IS NOT NULL
    AND a.created_at>e.prior_at AND a.created_at<=e.captured_at
 ) a ON true
 WHERE e.prior_id IS NOT NULL
), aggregate AS (
 SELECT
 count(*)::int AS total_eye_transitions,
 count(*) FILTER(WHERE action_count=0)::int AS zero_motor_actions,
 count(*) FILTER(WHERE action_count=1)::int AS one_intervening_action,
 count(*) FILTER(WHERE action_count>1)::int AS confounded_multiple_actions,
 count(*) FILTER(WHERE action_count=1 AND native_action_count=1 AND
                           completed_action_count=1 AND
                           eye_pose->>'motor_authority_pose_sync_verified'='true' AND
                           prior_pose->>'motor_authority_pose_sync_verified'='true')::int AS isolated_verified_native_action,
 jsonb_agg(jsonb_build_object(
  'before_eye_id',prior_id,'after_eye_id',id,
  'seconds_between_eye_frames',round(extract(epoch FROM captured_at-prior_at)::numeric,2),
  'intervening_action_count',action_count,
  'native_completed_action_count',native_action_count,
  'motor_action_ids',action_ids,
  'motor_kinds',action_kinds,
  'visual_change_mse',round(change_mse::numeric,8),
  'full_rgb_phash_bit_changes',phash_bit_changes,
  'before_eye_motor_authority_pose_verified',
     coalesce(prior_pose->>'motor_authority_pose_sync_verified'='true',false),
  'after_eye_motor_authority_pose_verified',
     coalesce(eye_pose->>'motor_authority_pose_sync_verified'='true',false),
  'single_original_neural_action_isolated',
     coalesce(action_count=1 AND native_action_count=1 AND completed_action_count=1 AND
      eye_pose->>'motor_authority_pose_sync_verified'='true' AND
      prior_pose->>'motor_authority_pose_sync_verified'='true',false),
  'true_pre_action_prediction_frozen_before_execution',false
 ) ORDER BY id) AS trials
 FROM inspected
)
SELECT jsonb_build_object(
 'experiment','041',
 'status',CASE WHEN isolated_verified_native_action>=5
                  THEN 'sufficient_action_isolated_pairs_for_next_training_protocol'
              ELSE 'insufficient_action_isolated_pairs_do_not_train' END,
 'identity','one_original_aurora',
 'full_pose_eye_transitions',total_eye_transitions,
 'transitions_with_no_action',zero_motor_actions,
 'transitions_with_multiple_action_confounding',confounded_multiple_actions,
 'transitions_with_only_one_action',one_intervening_action,
 'isolated_verified_native_action_pairs',isolated_verified_native_action,
 'minimum_isolated_pairs_before_shadow_learning',5,
 'requires_verified_authoritative_motor_pose_at_both_eyes',true,
 'legacy_mid_interpolation_frames_are_not_action_training_evidence',true,
 'trials',trials,
 'action_record_source','actual saved original motor actions with native source-goal verification',
 'eye_source','actual independently captured original head-eye RGB',
 'time_gap_cannot_prove_camera_action_causality',true,
 'preaction_image_and_intention_synchronized',false,
 'native_motor_or_visual_network_modified',false,
 'autobiographical_memory_modified',false,
 'pretrained_llm_used',false
)
FROM aggregate;
$function$
;
REVOKE ALL ON FUNCTION aurora_v2.evaluate_native_action_isolated_eye_041() FROM PUBLIC,anon,authenticated;
-- VERIFY: select aurora_v2.evaluate_native_action_isolated_eye_041();
