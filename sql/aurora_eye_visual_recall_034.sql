-- Experiment 034: connect an actual original head-eye RGB patch to a
-- prior stored eye patch by visual distance alone. No object IDs,
-- labels, camera targets, text prompts or pretrained model inputs.
CREATE OR REPLACE FUNCTION aurora_v2.link_original_eye_nearest_034(
  p_observation_id bigint,
  p_dry_run boolean DEFAULT true
) RETURNS jsonb LANGUAGE plpgsql
SET search_path TO ''
AS $func$
DECLARE
  v_run CONSTANT uuid := 'bd873088-c812-4392-9098-ba608f3a338a'::uuid;
  v_current aurora_v2.visual_features_032%rowtype;
  v_prior bigint;
  v_distance double precision;
BEGIN
  SELECT * INTO v_current FROM aurora_v2.visual_features_032
  WHERE observation_id=p_observation_id AND run_id=v_run
   AND basis='rgb48_patches_4x4_untrained_v1';
  IF NOT FOUND THEN
    RETURN jsonb_build_object('status','no_original_eye_pixels');
  END IF;
  SELECT p.observation_id,
    sqrt(sum(power(
      p.patch_rgb[i]::double precision -
      v_current.patch_rgb[i]::double precision,2)))
  INTO v_prior,v_distance
  FROM aurora_v2.visual_features_032 p
    CROSS JOIN generate_series(1,48) i
  WHERE p.run_id=v_run
    AND p.basis='rgb48_patches_4x4_untrained_v1'
    AND p.observation_id < p_observation_id
  GROUP BY p.observation_id
  ORDER BY sqrt(sum(power(
    p.patch_rgb[i]::double precision -
    v_current.patch_rgb[i]::double precision,2))),p.observation_id
  LIMIT 1;
  IF v_prior IS NULL THEN
    RETURN jsonb_build_object('status','first_original_eye_memory',
      'observation_id',p_observation_id);
  END IF;
  IF NOT p_dry_run THEN
    UPDATE aurora_v2.visual_features_032
    SET nearest_prior_observation_id=v_prior,
        nearest_prior_distance=v_distance::real
    WHERE observation_id=p_observation_id AND run_id=v_run;
  END IF;
  RETURN jsonb_build_object(
     'status',CASE WHEN p_dry_run THEN 'visual_recall_dry_run'
                    ELSE 'pixel_only_visual_memory_linked' END,
     'observation_id',p_observation_id,
     'nearest_prior_observation_id',v_prior,
     'euclidean_rgb_patch_distance',v_distance,
     'semantic_object_recognition_proven',false,
     'neural_executive_modified',false,
     'basis','original_48_rgb_patch_pixels_untrained');
END;
$func$;
REVOKE ALL ON FUNCTION aurora_v2.link_original_eye_nearest_034(bigint,boolean)
 FROM PUBLIC,anon,authenticated;
