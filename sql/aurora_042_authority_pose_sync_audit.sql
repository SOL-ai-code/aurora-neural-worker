-- Aurora Experiment 042: original-eye camera vs ORIGINAL saved neural motor authority.
-- Retrospective legacy errors are diagnostic only. The acceptance gate uses
-- newly persisted attestation at capture time, and never fabricates a pose.
-- Read only: does not train/promote weights, change body actions or memories.
CREATE OR REPLACE FUNCTION aurora_v2.evaluate_eye_motor_authority_042()
 RETURNS jsonb
 LANGUAGE sql
 STABLE
 SET search_path TO ''
AS $function$
WITH eyes AS (
 SELECT o.id, o.captured_at, o.eye_pose,
   (o.eye_pose->>'x')::double precision AS cam_x,
   (o.eye_pose->>'z')::double precision AS cam_z,
   (o.eye_pose->>'yaw')::double precision AS cam_yaw,
   (o.eye_pose->>'motor_authority_pose_sync_verified'='true'
      AND o.eye_pose->>'motor_authority_before_after_stable'='true'
      AND o.eye_pose->>'sensor_pose_sync_version'='original_body_authority_settled_v042'
   ) AS provenance_synced
 FROM aurora_v2.visual_observations_031 o
 WHERE o.run_id='bd873088-c812-4392-9098-ba608f3a338a'::uuid
   AND o.source='actual_original_threejs_head_eye_camera'
   AND o.eye_pose->>'optical_pose_version'='original_articulated_head_eye_036_v1'
), audited AS (
 SELECT e.*,
    w.id AS prior_walk_action_id,
    o.id AS prior_orient_action_id,
    sqrt(power(e.cam_x-w.x*.25,2)+power(e.cam_z-w.y*.25,2)) AS expected_body_offset_m,
    abs(atan2(sin(e.cam_yaw-(-pi()/2-radians(o.yaw))),
              cos(e.cam_yaw-(-pi()/2-radians(o.yaw))))) AS expected_bearing_offset_rad
 FROM eyes e
 LEFT JOIN LATERAL (
   SELECT a.id,
    (a.world_result->'to'->>'x')::double precision x,
    (a.world_result->'to'->>'y')::double precision y
   FROM aurora_v2.actions a
   WHERE a.run_id='bd873088-c812-4392-9098-ba608f3a338a'::uuid
     AND a.created_at<=e.captured_at AND a.kind='walk_to'
     AND a.world_result->>'executed'='true' AND a.world_result->'to' IS NOT NULL
   ORDER BY a.created_at DESC,a.id DESC LIMIT 1
 ) w ON true
 LEFT JOIN LATERAL (
   SELECT a.id,(a.world_result->'to_orientation'->>'yaw')::double precision yaw
   FROM aurora_v2.actions a
   WHERE a.run_id='bd873088-c812-4392-9098-ba608f3a338a'::uuid
     AND a.created_at<=e.captured_at AND a.kind='orient_to'
     AND a.world_result->>'executed'='true' AND a.world_result->'to_orientation' IS NOT NULL
   ORDER BY a.created_at DESC,a.id DESC LIMIT 1
 ) o ON true
), sums AS (
 SELECT count(*)::int total_optical,
 count(*) FILTER(WHERE provenance_synced)::int motor_authority_verified,
 count(*) FILTER(WHERE NOT coalesce(provenance_synced,false))::int legacy_unattested,
 count(*) FILTER(WHERE expected_body_offset_m<.04
                    AND expected_bearing_offset_rad<.06)::int retrospective_pose_within_tolerance,
 max(id) AS last_eye_id,
 max(id) FILTER(WHERE provenance_synced) last_verified_eye_id,
 jsonb_agg(jsonb_build_object(
  'eye_id',id,'motor_authority_verified',coalesce(provenance_synced,false),
  'historical_position_offset_m',round(expected_body_offset_m::numeric,4),
  'historical_heading_offset_rad',round(expected_bearing_offset_rad::numeric,4),
  'latest_native_walk_id',prior_walk_action_id,
  'latest_native_orientation_id',prior_orient_action_id
 ) ORDER BY id) audit
 FROM audited
)
SELECT jsonb_build_object(
 'experiment','042','identity','one_original_aurora',
 'status',CASE WHEN motor_authority_verified>=6 AND
                   (aurora_v2.evaluate_native_action_isolated_eye_041()->>'isolated_verified_native_action_pairs')::int>=5
   THEN 'eligible_for_prospective_shadow_sensorimotor_holdouts'
   ELSE 'insufficient_synchronized_single_action_pairs_do_not_train' END,
 'historical_optical_pose_frames',total_optical,
 'motor_authority_verified_full_pose_frames',motor_authority_verified,
 'older_optical_poses_without_motor_authority_attestation',legacy_unattested,
 'historical_poses_approximately_reconciled_from_saved_motor_actions',retrospective_pose_within_tolerance,
 'latest_optical_eye_id',last_eye_id,
 'latest_verified_eye_id',last_verified_eye_id,
 'isolated_verified_native_action_pairs',
   (aurora_v2.evaluate_native_action_isolated_eye_041()->>'isolated_verified_native_action_pairs')::int,
 'minimum_synced_frames_before_training',6,
 'minimum_isolated_pairs_before_training',5,
 'strict_stored_pose_sync_version','original_body_authority_settled_v042',
 'retrospective_reconciliation_is_diagnostic_not_attestation',true,
 'historical_optical_motion_training_claims_must_be_reassessed',true,
 'original_neural_or_motor_weights_modified',false,
 'original_autobiography_modified',false,
 'pretrained_llm_used',false,
 'audit',audit)
FROM sums;
$function$
;
REVOKE ALL ON FUNCTION aurora_v2.evaluate_eye_motor_authority_042() FROM PUBLIC,anon,authenticated;
-- SELECT aurora_v2.evaluate_eye_motor_authority_042();
