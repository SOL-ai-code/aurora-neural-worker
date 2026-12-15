-- Original native motor authority: prospective walk route starts real bodily steps.
-- No old atomic self-motion fallback under live original visual neural mode.
-- Full rollback original: sql/aurora_053_original_motor_activity_executor_prechange.sql
CREATE OR REPLACE FUNCTION aurora_v2.advance_general_motor_goal_v6(p_goal bigint)
 RETURNS jsonb
 LANGUAGE plpgsql
 SET search_path TO ''
AS $function$
declare
  g aurora_v2.motor_goals%rowtype;
  r aurora_v2.runs%rowtype;
  a aurora_v2.cognitive_activities%rowtype;
  st aurora_v2.cognitive_activity_steps%rowtype;
  binding jsonb;
  plan jsonb;
  step jsonb;
  resolved jsonb;
  queued jsonb;
  cursor integer:=0;
  cause_id bigint;
  previous_pumping text;
  skill_id bigint;
  nav_pos jsonb;
  nav_dest jsonb;
  nav_distance double precision;
  started_native_motion jsonb;
begin
  select * into g
  from aurora_v2.motor_goals
  where id=p_goal
  for update;

  if not found then
    raise exception 'unknown_motor_goal';
  end if;

  if g.status<>'active' then
    return jsonb_build_object('goal_id',g.id,'status',g.status);
  end if;

  select * into r
  from aurora_v2.runs
  where id=g.run_id;

  if not (
    (
      g.origin='technical_test'
      and r.current_world in ('test_lab','bedroom')
      and r.settings->>'test_harness'='true'
    )
    or
    (
      g.origin='self_initiated'
      and r.phase='awake'
      and r.current_world='bedroom'
      and r.settings->>'live_room'='true'
      and r.settings->>'subconscious_motor_enabled'='true'
    )
  ) then
    return jsonb_build_object(
      'goal_id',g.id,
      'deferred',true,
      'world',r.current_world,
      'phase',r.phase
    );
  end if;

  binding:=coalesce(g.outcome->'intent_binding','{}'::jsonb);
  plan:=coalesce(binding->'primitive_plan',g.outcome->'primitive_plan');

  if jsonb_typeof(plan) is distinct from 'array' then
    update aurora_v2.motor_goals
    set status='failed',
        finished_at=now(),
        outcome=outcome||jsonb_build_object('failure','general_motor_program_missing')
    where id=g.id;
    return jsonb_build_object('goal_id',g.id,'status','failed','reason','program_missing');
  end if;

  skill_id:=nullif(binding->>'skill_program_id','')::bigint;

  if coalesce((g.outcome->>'attempt_counted')::boolean,false) is not true then
    if skill_id is not null then
      update aurora_v2.motor_skill_programs
      set attempts=attempts+1,updated_at=now()
      where id=skill_id and run_id=g.run_id;
    end if;

    update aurora_v2.motor_goals
    set outcome=outcome||jsonb_build_object(
      'attempt_counted',true,
      'primitive_cursor',coalesce((outcome->>'primitive_cursor')::integer,0),
      'motor_program_version','general_v6',
      'fixed_high_level_action_menu',false
    )
    where id=g.id;

    select * into g from aurora_v2.motor_goals where id=p_goal;
  end if;

  if g.active_activity_id is not null then
    select * into a
    from aurora_v2.cognitive_activities
    where id=g.active_activity_id and run_id=g.run_id;

    if not found then
      raise exception 'general_motor_goal_missing_activity';
    end if;

    if a.status='active' then
      return jsonb_build_object(
        'goal_id',g.id,
        'waiting_for_activity',a.id,
        'motor_program_version','general_v6'
      );
    end if;

    select * into st
    from aurora_v2.cognitive_activity_steps
    where activity_id=a.id
    order by ordinal desc
    limit 1;

    if a.status<>'completed' or st.status<>'complete' then
      update aurora_v2.motor_goals
      set status='failed',
          finished_at=now(),
          outcome=outcome||jsonb_build_object(
            'failure','general_primitive_failed',
            'activity_id',a.id,
            'activity_status',a.status,
            'step_result',st.result
          )
      where id=g.id;

      if skill_id is not null then
        update aurora_v2.motor_skill_programs
        set failures=failures+1,updated_at=now()
        where id=skill_id and run_id=g.run_id;
      end if;

      return jsonb_build_object('goal_id',g.id,'status','failed','activity_id',a.id);
    end if;

    cursor:=coalesce((g.outcome->>'primitive_cursor')::integer,0)+1;

    update aurora_v2.motor_goals
    set active_activity_id=null,
        steps_executed=steps_executed+1,
        strokes_executed=strokes_executed+case when st.kind='draw_stroke' then 1 else 0 end,
        last_action_id=st.action_id,
        last_feedback_stimulus_id=(
          select outcome_stimulus_id
          from aurora_v2.actions
          where id=st.action_id
        ),
        outcome=outcome||jsonb_build_object(
          'primitive_cursor',cursor,
          'last_completed_primitive',st.kind,
          'last_completed_activity_id',a.id
        )
    where id=g.id;

    select * into g from aurora_v2.motor_goals where id=p_goal;

    if cursor>=jsonb_array_length(plan) then
      update aurora_v2.motor_goals
      set status='completed',
          finished_at=now(),
          outcome=outcome||jsonb_build_object(
            'completed_from_actual_feedback',true,
            'motor_program_completed',true,
            'primitive_steps_executed',steps_executed,
            'final_action_id',last_action_id,
            'feedback_id',last_feedback_stimulus_id
          )
      where id=g.id;

      if skill_id is not null then
        update aurora_v2.motor_skill_programs
        set successes=successes+1,updated_at=now()
        where id=skill_id and run_id=g.run_id;
      end if;

      return jsonb_build_object(
        'goal_id',g.id,
        'status','completed',
        'motor_program_version','general_v6',
        'primitive_steps_executed',g.steps_executed
      );
    end if;
  else
    cursor:=coalesce((g.outcome->>'primitive_cursor')::integer,0);
  end if;

  if g.steps_executed>=128 then
    update aurora_v2.motor_goals
    set status='failed',
        finished_at=now(),
        outcome=outcome||jsonb_build_object('failure','general_motor_step_safety_limit')
    where id=g.id;

    if skill_id is not null then
      update aurora_v2.motor_skill_programs
      set failures=failures+1,updated_at=now()
      where id=skill_id and run_id=g.run_id;
    end if;

    return jsonb_build_object('goal_id',g.id,'status','failed','reason','step_limit');
  end if;

  step:=plan->cursor;
  resolved:=aurora_v2.resolve_motor_program_step_v6(g.run_id,step);

  if coalesce((resolved->>'valid')::boolean,false) is not true then
    update aurora_v2.motor_goals
    set status='failed',
        finished_at=now(),
        outcome=outcome||jsonb_build_object(
          'failure','primitive_resolution_failed',
          'primitive_cursor',cursor,
          'primitive_step',step,
          'resolution',resolved
        )
    where id=g.id;

    if skill_id is not null then
      update aurora_v2.motor_skill_programs
      set failures=failures+1,updated_at=now()
      where id=skill_id and run_id=g.run_id;
    end if;

    return jsonb_build_object(
      'goal_id',g.id,
      'status','failed',
      'reason','primitive_resolution_failed',
      'resolution',resolved
    );
  end if;

  if resolved->'step'->>'kind'='walk_to' then
    nav_pos:=coalesce(r.settings->'avatar_position','{"x":0,"y":0,"z":0}'::jsonb);
    nav_dest:=resolved->'step'->'destination';
    nav_distance:=sqrt(
      power((nav_dest->>'x')::double precision-(nav_pos->>'x')::double precision,2)
      +power((nav_dest->>'y')::double precision-(nav_pos->>'y')::double precision,2)
      +power(coalesce((nav_dest->>'z')::double precision,0)-coalesce((nav_pos->>'z')::double precision,0),2)
    );

    if nav_distance<0.02 then
      cursor:=cursor+1;

      update aurora_v2.motor_goals
      set outcome=outcome||jsonb_build_object(
        'primitive_cursor',cursor,
        'last_satisfied_primitive',resolved->'step',
        'last_satisfied_reason','already_at_navigation_destination'
      )
      where id=g.id;

      if cursor>=jsonb_array_length(plan) then
        update aurora_v2.motor_goals
        set status='completed',
            finished_at=now(),
            outcome=outcome||jsonb_build_object(
              'motor_program_completed',true,
              'completed_from_actual_feedback',true,
              'primitive_cursor',cursor
            )
        where id=g.id;

        if skill_id is not null then
          update aurora_v2.motor_skill_programs
          set successes=successes+1,updated_at=now()
          where id=skill_id and run_id=g.run_id;
        end if;

        return jsonb_build_object(
          'goal_id',g.id,
          'status','completed',
          'motor_program_version','general_v6',
          'primitive_cursor',cursor,
          'satisfied_without_redundant_motion',true
        );
      end if;

      return aurora_v2.advance_general_motor_goal_v5(g.id);
    end if;
  end if;

  -- Aurora 053: FROM ORIGINAL PRE-ACTION INTENTION, not retrospective
  -- animation of an already completed walk. This is the original
  -- general-v6 native motor executor, not a second agent or viewer input.
  -- Pick-up sequences must physically WALK before original orient/reach/grasp.
  IF resolved->'step'->>'kind'='walk_to'
     AND g.origin='self_initiated'
     AND g.outcome->>'controller_version'='neural_body_gate_v2'
     AND coalesce((r.settings->>'native_physical_motion_053_enabled')::boolean,false)
  THEN
    started_native_motion:=aurora_v2.begin_native_motion_053(g.id,false);
    IF started_native_motion->>'status'='original_native_physical_walk_started' THEN
      RETURN started_native_motion || jsonb_build_object(
         'real_world_motion_in_progress',true,
         'legacy_atomic_walk_not_executed',true,
         'original_motor_goal_id',g.id);
    END IF;
    -- The old movement function TELEPORTS through a full route atomically.
    -- Never fall back to that when genuine online vision is required.
    UPDATE aurora_v2.motor_goals
    SET status='failed',finished_at=clock_timestamp(),
        outcome=outcome||jsonb_build_object(
          'real_motion_053_rejected',started_native_motion,
          'legacy_atomic_locomotion_forbidden',true)
    WHERE id=g.id;
    RETURN jsonb_build_object('status','original_motion_not_started_safely',
      'reason',started_native_motion,'goal_id',g.id,
      'no_fallback_teleport',true);
  END IF;

  cause_id:=coalesce(g.last_feedback_stimulus_id,g.source_stimulus_id);

  previous_pumping:=coalesce(current_setting('aurora_v2.pumping',true),'');
  perform set_config('aurora_v2.pumping','on',true);

  queued:=aurora_v2.queue_cognitive_activity(
    g.run_id,
    cause_id,
    jsonb_build_array(resolved->'step'),
    case
      when g.origin='technical_test' then 'subconscious_motor_test'
      else 'subconscious_motor'
    end,
    g.source_thought_id
  );

  update aurora_v2.motor_goals
  set active_activity_id=(queued->>'activity_id')::uuid,
      outcome=outcome||jsonb_build_object(
        'primitive_cursor',cursor,
        'last_resolved_primitive',resolved->'step',
        'last_queued_activity_id',queued->'activity_id'
      )
  where id=g.id;

  update aurora_v2.cognitive_activities
  set intent_data=coalesce(intent_data,'{}'::jsonb)||jsonb_build_object(
    'motor_goal_id',g.id,
    'goal_kind',g.goal_kind,
    'origin',g.origin,
    'motor_selection','open_skill_program_v6',
    'source_thought_id',g.source_thought_id,
    'primitive_cursor',cursor,
    'resolved_primitive',resolved->'step'
  )
  where id=(queued->>'activity_id')::uuid;

  perform set_config('aurora_v2.pumping',previous_pumping,true);

  if previous_pumping<>'on' then
    perform aurora_v2.wake_cognitive_queue_if_awake(g.run_id);
  end if;

  return jsonb_build_object(
    'goal_id',g.id,
    'status','active',
    'motor_program_version','general_v6',
    'primitive_cursor',cursor,
    'primitive',resolved->'step',
    'activity_id',queued->'activity_id'
  );
end;
$function$
;
