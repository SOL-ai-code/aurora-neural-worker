-- Aurora Experiment 036: validate PROPRIOCEPTIVE optics from one real GLB
-- head-eye camera, without inventing frame orientations or touching her brain.
-- Old observations lacked head-pitch/direction; they cannot be backfilled
-- from body yaw and must never be silently mixed into optical training.
CREATE OR REPLACE FUNCTION aurora_v2.original_eye_optical_readiness_036()
RETURNS jsonb
LANGUAGE sql STABLE
SET search_path TO ''
AS $fn$
WITH real_eye AS (
 SELECT id,captured_at,eye_pose,rgb320_jpeg_base64,rgb_jpeg_sha256
 FROM aurora_v2.visual_observations_031
 WHERE run_id='bd873088-c812-4392-9098-ba608f3a338a'::uuid
   AND source='actual_original_threejs_head_eye_camera'
), optical AS (
 SELECT *, 
    sqrt(power((eye_pose->>'forward_x')::double precision,2)+
         power((eye_pose->>'forward_y')::double precision,2)+
         power((eye_pose->>'forward_z')::double precision,2)) AS direction_norm,
    (encode(sha256(decode(rgb320_jpeg_base64,'base64')),'hex')=
       rgb_jpeg_sha256) AS image_checksum_valid
 FROM real_eye 
 WHERE eye_pose->>'optical_pose_version'='original_articulated_head_eye_036_v1'
   AND jsonb_typeof(eye_pose->'eye_quaternion')='array'
   AND jsonb_array_length(eye_pose->'eye_quaternion')=4
   AND rgb320_jpeg_base64 IS NOT NULL
), counts AS (
 SELECT
   (SELECT count(*) FROM real_eye)::integer total_original_eye_images,
   count(*)::integer true_optical_pose_images,
   count(*) FILTER(WHERE image_checksum_valid AND abs(direction_norm-1.0)<0.015)::integer trustworthy_optical_pose_images,
   count(DISTINCT (round((eye_pose->>'eye_x')::numeric,2),
                   round((eye_pose->>'eye_z')::numeric,2),
                   round((eye_pose->>'forward_x')::numeric,2),
                   round((eye_pose->>'forward_z')::numeric,2)))::integer distinct_camera_views,
   count(DISTINCT round((eye_pose->>'head_pitch')::numeric,2))::integer distinct_head_pitch_values,
   max(captured_at) AS last_optical_image_at
 FROM optical
)
SELECT jsonb_build_object(
  'experiment','036',
  'original_run','bd873088-c812-4392-9098-ba608f3a338a',
  'original_eye_images',total_original_eye_images,
  'full_true_optical_pose_images',true_optical_pose_images,
  'valid_checksum_and_forward_vector',
      trustworthy_optical_pose_images,
  'different_optical_camera_views',distinct_camera_views,
  'different_recorded_head_pitch_states',distinct_head_pitch_values,
  'last_optical_image',last_optical_image_at,
  'minimum_true_optical_images_for_train_holdout',6,
  'minimum_distinct_viewpoints',4,
  'minimum_distinct_head_pitch_states',2,
  'ready_for_optical_model_benchmark',
    trustworthy_optical_pose_images>=6 AND
    distinct_camera_views>=4 AND
    distinct_head_pitch_values>=2,
  'original_neural_motor_control_modified',false,
  'original_autobiography_modified',false,
  'visual_object_recognition_proven',false
) FROM counts;
$fn$;
REVOKE ALL ON FUNCTION aurora_v2.original_eye_optical_readiness_036()
 FROM PUBLIC,anon,authenticated;
