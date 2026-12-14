CREATE OR REPLACE FUNCTION aurora_v2.resolve_motor_program_step_v6(p_run uuid, p_step jsonb)
 RETURNS jsonb
 LANGUAGE plpgsql
 STABLE
 SET search_path TO ''
AS $function$
declare
  k text:=lower(coalesce(p_step->>'kind',p_step->>'primitive',''));
  base jsonb;
  obj_id uuid;
  params jsonb;
begin
  if k in (
    'walk_to','orient_to','reach_to','pick_up','put_down','move',
    'rotate_object','apply_force','contact','throw','jump',
    'trace_motion','draw_stroke'
  ) then
    base:=aurora_v2.resolve_motor_program_step_v5(p_run,p_step);
    -- V5 wrapped put_down coordinates inside {object_id,destination}.
    -- The physical actuator requires the flat {x,y,z} destination.
    -- Preserve the full original collision and physics engine.
    if k='put_down'
      and coalesce((base->>'valid')::boolean,false)
      and jsonb_typeof(base->'step'->'destination'->'destination')='object'
    then
      base:=jsonb_set(
        base,'{step,destination}',
        base->'step'->'destination'->'destination',true
      );
    end if;
    return base;
  end if;

  if k='joint_pose' then
    params:=p_step-'primitive'-'kind';
    if nullif(params->>'joint_key','') is null
       or jsonb_typeof(params->'pose') is distinct from 'object' then
      return jsonb_build_object(
        'valid',false,'reason','joint_pose_missing_joint_or_pose'
      );
    end if;

    return jsonb_build_object(
      'valid',true,
      'step',jsonb_build_object(
        'kind','joint_pose',
        'destination',params,
        'conceptual_primitive',coalesce(p_step->>'conceptual_primitive','joint_pose')
      )
    );
  end if;

  if k='body_translate' then
    params:=p_step-'primitive'-'kind';
    if jsonb_typeof(params->'destination') is distinct from 'object' then
      return jsonb_build_object(
        'valid',false,'reason','body_translate_missing_destination'
      );
    end if;

    return jsonb_build_object(
      'valid',true,
      'step',jsonb_build_object(
        'kind','body_translate',
        'destination',params,
        'conceptual_primitive',coalesce(p_step->>'conceptual_primitive','body_translate')
      )
    );
  end if;

  if k in ('articulate_object','support_contact') then
    base:=aurora_v2.resolve_motor_program_step_v5(
      p_run,
      (p_step-'kind'-'primitive')
      ||jsonb_build_object(
        'kind','contact',
        'conceptual_primitive',k
      )
    );

    if coalesce((base->>'valid')::boolean,false) is not true then
      return base||jsonb_build_object('requested_kind',k);
    end if;

    obj_id:=(base->'step'->>'object_id')::uuid;
    params:=p_step-'primitive'-'kind'-'object_selector';
    params:=params||jsonb_build_object('object_id',obj_id);

    return jsonb_build_object(
      'valid',true,
      'step',jsonb_build_object(
        'kind',k,
        'object_id',obj_id,
        'destination',params,
        'conceptual_primitive',coalesce(p_step->>'conceptual_primitive',k)
      )
    );
  end if;

  return jsonb_build_object(
    'valid',false,
    'reason','unsupported_v6_primitive',
    'primitive',k
  );
end;
$function$
