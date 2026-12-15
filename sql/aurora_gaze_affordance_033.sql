-- Experiment 033: OBSERVE actual mechanical eye affordances before calling
-- neural orientation a successful visual experience.
-- No motor, brain, memory, or world writes. No scripted camera movements.
CREATE OR REPLACE FUNCTION aurora_v2.estimate_eye_frustum_033(
  p_run uuid,p_object uuid,p_eye_height_m double precision DEFAULT 1.445
) RETURNS jsonb
LANGUAGE plpgsql STABLE
SET search_path TO ''
AS $fn$
DECLARE
  v_run aurora_v2.runs%rowtype;
  v_obj aurora_v2.world_objects%rowtype;
  v_dx double precision; v_dy double precision;
  v_horizontal double precision; v_target_h double precision;
  v_elevation double precision;
  v_head_limit double precision := degrees(0.40);
  v_vfov_half double precision := 33.5;
BEGIN
  IF p_run IS DISTINCT FROM 'bd873088-c812-4392-9098-ba608f3a338a'::uuid
     OR p_eye_height_m<1.0 OR p_eye_height_m>1.8 THEN
    RETURN jsonb_build_object('status','not_original_aurora_or_eye_height_invalid');
  END IF;
  SELECT * INTO v_run FROM aurora_v2.runs WHERE id=p_run;
  SELECT * INTO v_obj FROM aurora_v2.world_objects
    WHERE id=p_object AND run_id=p_run AND world_name='bedroom';
  IF v_run.id IS NULL OR v_obj.id IS NULL THEN
    RETURN jsonb_build_object('status','original_body_or_room_object_missing');
  END IF;
  v_dx:=0.25*((v_obj.position->>'x')::double precision
        - (v_run.settings->'avatar_position'->>'x')::double precision);
  v_dy:=0.25*((v_obj.position->>'y')::double precision
        - (v_run.settings->'avatar_position'->>'y')::double precision);
  v_horizontal:=sqrt(v_dx*v_dx+v_dy*v_dy);
  -- Block center, measured in real THREE scene metres. This analytic
  -- estimate is NOT occlusion raycasting or recognition.
  v_target_h:=0.085*coalesce((v_obj.position->>'z')::double precision,0)
      +CASE WHEN v_obj.kind='block' THEN .0425 ELSE .06 END;
  v_elevation:=degrees(atan2(v_target_h-p_eye_height_m,greatest(v_horizontal,.00001)));
  RETURN jsonb_build_object(
    'status','estimated_from_original_physics_only',
    'run_id',p_run,'object_id',p_object,
    'horizontal_distance_m',round(v_horizontal::numeric,4),
    'target_height_m',round(v_target_h::numeric,4),
    'eye_height_m',p_eye_height_m,
    'required_elevation_degrees',round(v_elevation::numeric,4),
    'real_head_pitch_max_abs_degrees',round(v_head_limit::numeric,4),
    'vertical_fov_half_angle_degrees',v_vfov_half,
    'possible_with_original_bounded_head_joint',
      abs(v_elevation)<=v_head_limit+v_vfov_half,
    'occlusion_tested',false,
    'recognized_by_neural_vision',false,
    'motor_command_issued',false,
    'viewer_pose_modified',false
  );
END;
$fn$;
REVOKE ALL ON FUNCTION aurora_v2.estimate_eye_frustum_033(
  uuid,uuid,double precision
) FROM PUBLIC,anon,authenticated;
