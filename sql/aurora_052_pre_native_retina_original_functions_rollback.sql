-- EXACT backup before Aurora 052 native retinal input integration.
-- One original Aurora run, 7 x 128 neural regions. Restore by running
-- the original function bodies below, never reset data or original memories.
-- encode_observation_128 
CREATE OR REPLACE FUNCTION aurora_v2.encode_observation_128(p_stimulus bigint)
 RETURNS double precision[]
 LANGUAGE plpgsql
 STABLE
 SET search_path TO ''
AS $function$
declare
 v_text text;
 v_vec double precision[]:=array_fill(0.0::double precision,ARRAY[128]);
 v_word text;
 v_i integer;v_idx integer;
 v_mag double precision:=0;
begin
 select lower(coalesce(observed_text,'')||' '||modality||' '||coalesce(data::text,'')) into v_text
 from aurora_v2.stimuli where id=p_stimulus;
 if v_text is null then raise exception 'Unknown stimulus';end if;
 foreach v_word in array regexp_split_to_array(v_text,'[^[:alnum:]]+') loop
   if length(v_word)<2 then continue;end if;
   v_idx:=1+mod(mod(hashtext('a:'||v_word),128)+128,128);
   v_vec[v_idx]:=v_vec[v_idx]+1.0;
   v_idx:=1+mod(mod(hashtext('b:'||v_word),128)+128,128);
   v_vec[v_idx]:=v_vec[v_idx]+0.6;
   v_idx:=1+mod(mod(hashtext('c:'||v_word),128)+128,128);
   v_vec[v_idx]:=v_vec[v_idx]-0.35;
 end loop;
 for v_i in 1..128 loop
   v_mag:=v_mag+v_vec[v_i]*v_vec[v_i];
 end loop;
 if v_mag>0 then
   v_mag:=sqrt(v_mag);
   for v_i in 1..128 loop
      v_vec[v_i]:=v_vec[v_i]/v_mag;
   end loop;
 end if;
 return v_vec;
end;$function$
;

-- native_heartbeat_v1 
CREATE OR REPLACE FUNCTION aurora_v2.native_heartbeat_v1(p_dry_run boolean DEFAULT false, p_allow_motor boolean DEFAULT true)
 RETURNS jsonb
 LANGUAGE plpgsql
 SET search_path TO ''
AS $function$
DECLARE
    v_run_id constant uuid := 'bd873088-c812-4392-9098-ba608f3a338a'::uuid;
    v_run aurora_v2.runs%rowtype;
    v_obj aurora_v2.world_objects%rowtype;
    v_best aurora_v2.world_objects%rowtype;
    v_exec double precision[];
    v_candidate_code double precision[];
    v_after double precision[];
    v_dot double precision;
    v_aa double precision;
    v_bb double precision;
    v_sc double precision;
    v_best_sc double precision := -1000000000.0;
    v_distance double precision := 0;
    v_focus_distance double precision := 0;
    v_ax double precision;
    v_ay double precision;
    v_i integer;
    v_recent timestamptz;
    v_last timestamptz;
    v_stim jsonb;
    v_stim_id bigint;
    v_frame_id bigint;
    v_held_count integer;
    v_neural_change double precision;
    v_reflect_score double precision;
    v_motor_score double precision;
    v_action text;
    v_motor_result jsonb;
    v_action_id bigint;
    v_choice jsonb;
    v_record bigint;
    v_caption text;
    v_last_motor timestamptz;
    v_possible boolean := false;
    v_note text := null;
    v_recalled jsonb := '[]'::jsonb;
BEGIN
    -- Distinct lock serializes all scheduler/manual calls without resetting the run.
    IF NOT pg_try_advisory_xact_lock(41028, 2501) THEN
        RETURN jsonb_build_object('active',false,'reason','another_heartbeat_in_progress');
    END IF;
    SELECT * INTO v_run FROM aurora_v2.runs WHERE id=v_run_id FOR UPDATE;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'Original Aurora run not found; never create another Aurora';
    END IF;
    IF v_run.current_world<>'bedroom'
       OR coalesce((v_run.settings->>'live_room')::boolean,false)=false
       OR NOT EXISTS (SELECT 1 FROM aurora_v2.room_environment
                      WHERE run_id=v_run_id AND enabled) THEN
        RETURN jsonb_build_object('active',false,'reason','canonical_bedroom_unavailable');
    END IF;
    IF NOT p_dry_run AND
       (v_run.phase<>'awake'
        OR coalesce((v_run.settings->>'native_heartbeat_enabled')::boolean,false)=false) THEN
        RETURN jsonb_build_object('active',false,'reason','heartbeat_off_or_asleep',
            'phase',v_run.phase);
    END IF;
    IF NOT p_dry_run THEN
        SELECT max(created_at) INTO v_last
        FROM aurora_v2.native_heartbeat_cycles WHERE run_id=v_run_id;
        IF v_last IS NOT NULL AND v_last > clock_timestamp()-interval '1.5 seconds' THEN
            RETURN jsonb_build_object('active',true,'due',false,
                'reason','heartbeat_recent','last_heartbeat',v_last);
        END IF;
    END IF;

    SELECT activation INTO v_exec FROM aurora_v2.neural_regions
    WHERE run_id=v_run_id AND region='executive';
    IF cardinality(v_exec) IS DISTINCT FROM 128 THEN
       RAISE EXCEPTION 'Native executive neural state missing; original memories untouched';
    END IF;

    v_ax:=coalesce((v_run.settings->'avatar_position'->>'x')::double precision,5);
    v_ay:=coalesce((v_run.settings->'avatar_position'->>'y')::double precision,10);
    SELECT count(*) INTO v_held_count FROM aurora_v2.world_objects
    WHERE run_id=v_run_id AND physical_state->>'held_by'='aurora';

    -- Focus is not a random sentence: a competition of the current neural
    -- executive activation and visual object features plus novelty/proximity.
    -- Small stochastic exploration only breaks near ties.
    FOR v_obj IN
      SELECT * FROM aurora_v2.world_objects
      WHERE run_id=v_run_id AND world_name='bedroom'
        AND kind IN ('block','book','crayon','paper','toy','puzzle')
      ORDER BY id
    LOOP
      v_candidate_code:=aurora_v2.encode_text_128_v3(
        concat_ws(' ',v_obj.kind,
          v_obj.properties->>'color',
          v_obj.properties->>'shape',
          v_obj.properties->>'title',
          v_obj.properties->>'display_name'));
      v_dot:=0; v_aa:=0; v_bb:=0;
      FOR v_i IN 1..128 LOOP
        v_dot:=v_dot+v_exec[v_i]*v_candidate_code[v_i];
        v_aa:=v_aa+v_exec[v_i]*v_exec[v_i];
        v_bb:=v_bb+v_candidate_code[v_i]*v_candidate_code[v_i];
      END LOOP;
      v_sc:=CASE WHEN v_aa>0 AND v_bb>0 THEN
         v_dot/sqrt(v_aa*v_bb) ELSE 0 END;
      SELECT max(created_at) INTO v_recent
      FROM aurora_v2.native_heartbeat_cycles
      WHERE run_id=v_run_id AND world_object_id=v_obj.id;
      v_distance:=sqrt(
        power(coalesce((v_obj.position->>'x')::double precision,v_ax)-v_ax,2)+
        power(coalesce((v_obj.position->>'y')::double precision,v_ay)-v_ay,2));
      -- Attentional novelty and distance, not an imposed personality or goal.
      v_sc:=v_sc +
       CASE WHEN v_recent IS NULL THEN 0.08
            WHEN v_recent > clock_timestamp()-interval '20 minutes' THEN -0.12
            ELSE 0.035 END
       + 0.06/(1+v_distance)
       + CASE WHEN v_held_count>0 AND v_obj.physical_state->>'held_by'='aurora'
         THEN 0.04 ELSE 0 END
       + 0.0; -- Deterministic visual attention; no random tie-breaker.
      IF v_sc>v_best_sc THEN
         v_best_sc:=v_sc; v_best:=v_obj;v_focus_distance:=v_distance;
      END IF;
    END LOOP;
    IF v_best.id IS NULL THEN
        RETURN jsonb_build_object('active',true,'due',false,
            'reason','no_world_objects_to_perceive');
    END IF;
    IF p_dry_run THEN
        RETURN jsonb_build_object('active',v_run.phase='awake',
            'dry_run',true,'world_object_id',v_best.id,
            'kind',v_best.kind,'color',v_best.properties->>'color',
            'shape',v_best.properties->>'shape',
            'attention_score',round(v_best_sc::numeric,5),
            'existing_held_objects',v_held_count,
            'motor_never_forced',true,'qwen_used',false,
            'thought_mode','native_neural_128_before_language');
    END IF;

    -- A real environment observation trains the already-existing seven-region
    -- 128-channel native network. The description is SENSOR DATA, not a scripted
    -- first-person thought or an external LLM response.
    v_caption:=concat_ws(' ',
       'Bedroom object actually observed:',coalesce(v_best.properties->>'color',''),
       coalesce(v_best.properties->>'shape',''),v_best.kind,
       'at',v_best.position::text);
    v_stim:=aurora_v2.observe_experience(v_run_id,'environment','visual',v_caption,
       jsonb_build_object('source','native_original_bedroom_heartbeat_v1',
        'source_object_id',v_best.id,
        'source_world','bedroom',
        'observed_objects',jsonb_build_array(jsonb_build_object(
          'id',v_best.id,'kind',v_best.kind,'position',v_best.position,
          'physical_state',v_best.physical_state,'properties',v_best.properties)),
        'not_an_externally_generated_thought',true,
        'no_preselected_goal',true,
        'no_qwen',true));
    v_stim_id:=(v_stim->>'stimulus_id')::bigint;

    SELECT firing_state,change_energy INTO v_after,v_neural_change
    FROM aurora_v2.neural_firings WHERE run_id=v_run_id
    AND stimulus_id=v_stim_id AND region='executive';
    IF cardinality(v_after) IS DISTINCT FROM 128 THEN
       RAISE EXCEPTION 'Neural perception was not completed';
    END IF;
    SELECT coalesce(causal_trace->'recalled_episode_ids','[]'::jsonb)
    INTO v_recalled FROM aurora_v2.neural_firings
    WHERE run_id=v_run_id AND stimulus_id=v_stim_id AND region='hippocampus';

    v_frame_id:=aurora_v2.begin_cognitive_frame_v3(v_run_id,v_stim_id);
    v_reflect_score:=aurora_v2.action_coherence_v3(v_run_id,v_stim_id,
       '{"goal_kind":"continue thinking reflect internally"}'::jsonb);
    v_action:=CASE WHEN v_best.physical_state->>'held_by'='aurora'
       THEN 'put_down' ELSE 'pick_up' END;
    v_motor_score:=aurora_v2.action_coherence_v3(v_run_id,v_stim_id,
       jsonb_build_object('goal_kind',v_action,
          'color',v_best.properties->>'color',
          'shape',v_best.properties->>'shape',
          'count','one'));

    v_possible:=v_best.kind='block'
      AND (v_best.physical_state->>'held_by'='aurora'
        OR (v_held_count<2 AND coalesce(v_best.physical_state->>'held_by','')=''
            AND v_focus_distance<=1.65 AND
            coalesce((v_best.physical_state->>'fixed')::boolean,false)=false))
      AND v_motor_score>v_reflect_score+0.015
      AND v_motor_score>0.10;

    SELECT max(created_at) INTO v_last_motor
    FROM aurora_v2.native_heartbeat_cycles
    WHERE run_id=v_run_id AND motor_action_id IS NOT NULL;
    v_choice:=jsonb_build_object(
       'origin','original_aurora_executive_neural_state',
       'decision_type','neural_candidate_competition',
       'candidate_motor',v_action,
       'motor_score',round(v_motor_score::numeric,5),
       'reflect_score',round(v_reflect_score::numeric,5),
       'motor_possible',v_possible,
       'motor_enabled',coalesce((v_run.settings->>'native_motor_enabled')::boolean,false),
       'recalled_episode_ids',v_recalled,
       'no_external_llm',true,
       'text_generated',false,
       'random_text_generated',false,
       'representation','native_128_channel_neural_state',
       'action_capability_scope','block_pick_up_or_put_down');

    UPDATE aurora_v2.cognitive_frames
    SET status='closed',
      retrieved_context=jsonb_build_object('recalled_episode_ids',v_recalled),
      internal_state=jsonb_build_object(
        'executive_change',v_neural_change,
        'mental_image_feature_basis','aurora_v2_original_numeric_128',
        'attention_score',v_best_sc,
        'spontaneous_focus',true),
      decision=v_choice
    WHERE id=v_frame_id AND run_id=v_run_id;

    IF p_allow_motor AND v_possible
       AND coalesce((v_run.settings->>'native_motor_enabled')::boolean,false)
       AND (v_last_motor IS NULL OR v_last_motor < clock_timestamp()-interval '10 minutes')
    THEN
      BEGIN
        -- The same original physics/feedback engine, not visitor-triggered
        -- imitation and not an old language-renderer-produced thought.
        v_motor_result:=aurora_v2.execute_motor_action_v10(
            v_run_id,v_best.id,v_action,
            CASE WHEN v_action='put_down' THEN
               jsonb_build_object('x',coalesce((v_best.position->>'x')::numeric,v_ax),
                                  'y',coalesce((v_best.position->>'y')::numeric,v_ay),
                                  'z',0)
               ELSE NULL END,
            v_stim_id);
        v_action_id:=nullif(v_motor_result->>'action_id','')::bigint;
        v_choice:=v_choice||jsonb_build_object(
             'motor_executed',coalesce((v_motor_result->>'executed')::boolean,false),
             'motor_action_id',v_action_id);
      EXCEPTION WHEN others THEN
        v_choice:=v_choice||jsonb_build_object('motor_executed',false,
          'motor_error',left(SQLERRM,180));
      END;
    END IF;

    INSERT INTO aurora_v2.native_heartbeat_cycles
     (run_id,world_object_id,stimulus_id,cognitive_frame_id,
      neural_state,neural_change,attention_score,neural_decision,motor_action_id)
    VALUES (v_run_id,v_best.id,v_stim_id,v_frame_id,
      v_after,v_neural_change,v_best_sc,v_choice,v_action_id)
    RETURNING id INTO v_record;

    RETURN jsonb_build_object(
       'active',true,'due',true,'cycle_id',v_record,
       'original_run_id',v_run_id,'stimulus_id',v_stim_id,
       'cognitive_frame_id',v_frame_id,'world_object_id',v_best.id,
       'object_kind',v_best.kind,
       'neural_change',round(v_neural_change::numeric,5),
       'native_thought_recorded',true,
       'natural_language_thought_invented',false,
       'decision',v_choice,
       'motor_action_id',v_action_id,
       'qwen_used',false);
END;
$function$
;

-- neural_body_gate_v2 
CREATE OR REPLACE FUNCTION aurora_v2.neural_body_gate_v2(p_dry_run boolean DEFAULT true)
 RETURNS jsonb
 LANGUAGE plpgsql
 SET search_path TO ''
AS $function$
DECLARE
  v_id constant uuid := 'bd873088-c812-4392-9098-ba608f3a338a'::uuid;
  v_run aurora_v2.runs%rowtype;
  v_cycle aurora_v2.native_heartbeat_cycles%rowtype;
  v_frame aurora_v2.cognitive_frames%rowtype;
  v_object aurora_v2.world_objects%rowtype;
  v_decision jsonb;
  v_candidate text;
  v_kind text;
  v_trial double precision;
  v_dx double precision;
  v_dy double precision;
  v_score double precision;
  v_reflect double precision;
  v_plan jsonb;
  v_bound jsonb;
  v_valid jsonb;
  v_goals bigint;
  v_held bigint;
  v_previous timestamptz;
  v_goal_id bigint;
  v_advance jsonb;
  v_authorized boolean;
BEGIN
  IF NOT pg_try_advisory_xact_lock(41028, 2502) THEN
     RETURN jsonb_build_object('status','busy','no_action_forced',true);
  END IF;
  SELECT * INTO v_run FROM aurora_v2.runs WHERE id=v_id FOR UPDATE;
  IF NOT FOUND THEN
    RAISE EXCEPTION 'Original Aurora does not exist: do not create another run';
  END IF;
  IF v_run.phase<>'awake' OR v_run.current_world<>'bedroom'
     OR coalesce((v_run.settings->>'live_room')::boolean,false)=false
     OR coalesce((v_run.settings->>'native_heartbeat_enabled')::boolean,false)=false
  THEN
    RETURN jsonb_build_object('status','inactive','phase',v_run.phase,
       'no_action_forced',true);
  END IF;

  SELECT * INTO v_cycle
  FROM aurora_v2.native_heartbeat_cycles
  WHERE run_id=v_id
  ORDER BY id DESC LIMIT 1;
  IF NOT FOUND OR v_cycle.created_at < clock_timestamp()-interval '3 minutes' THEN
     RETURN jsonb_build_object('status','no_fresh_neural_cycle',
       'no_action_forced',true);
  END IF;
  IF v_cycle.motor_action_id IS NOT NULL THEN
     RETURN jsonb_build_object('status','cycle_previously_executed',
       'cycle_id',v_cycle.id,'no_duplicate_action',true);
  END IF;
  IF cardinality(v_cycle.neural_state) IS DISTINCT FROM 128 THEN
    RETURN jsonb_build_object('status','missing_128_channel_neural_output',
       'no_action_forced',true);
  END IF;
  SELECT * INTO v_frame FROM aurora_v2.cognitive_frames
  WHERE id=v_cycle.cognitive_frame_id AND run_id=v_id
    AND trigger_stimulus_id=v_cycle.stimulus_id;
  IF NOT FOUND THEN
    RETURN jsonb_build_object('status','neural_frame_provenance_missing',
       'no_action_forced',true);
  END IF;
  v_decision:=coalesce(v_cycle.neural_decision,'{}'::jsonb);
  IF v_decision->>'decision_type'<>'neural_candidate_competition'
      OR v_decision->>'origin'<>'original_aurora_executive_neural_state'
      OR v_decision->>'representation'<>'native_128_channel_neural_state'
      OR coalesce((v_decision->>'no_external_llm')::boolean,false) IS DISTINCT FROM true
  THEN
    RETURN jsonb_build_object('status','not_original_neural_decision',
       'no_action_forced',true);
  END IF;

  -- The 128-channel executive competes over physically possible actions.
  -- A grasp is not feasible while holding an object; evaluate the learned
  -- release candidate against internal reflection on that SAME firing state.
  SELECT count(*) INTO v_held FROM aurora_v2.world_objects
    WHERE run_id=v_id AND physical_state->>'held_by'='aurora';
  IF v_held>1 THEN
     RETURN jsonb_build_object('status','multiple_legacy_objects_held',
        'no_action_forced',true);
  END IF;
  IF v_held=1 THEN
     SELECT * INTO v_object FROM aurora_v2.world_objects
      WHERE run_id=v_id AND physical_state->>'held_by'='aurora'
      ORDER BY id LIMIT 1;
     v_candidate:='put_down';
  ELSE
     SELECT * INTO v_object FROM aurora_v2.world_objects
      WHERE id=v_cycle.world_object_id AND run_id=v_id AND world_name='bedroom';
     v_candidate:='pick_up';
  END IF;
  IF NOT FOUND OR v_object.kind NOT IN ('block','toy','book','puzzle','instrument','crayon') THEN
     RETURN jsonb_build_object('status','visually_grounded_motor_target_missing',
        'no_action_forced',true);
  END IF;
  IF v_candidate='pick_up' AND (
     coalesce(v_object.physical_state->>'held_by','')<>''
     OR coalesce((v_object.physical_state->>'fixed')::boolean,false)) THEN
     RETURN jsonb_build_object('status','grasp_physically_unavailable',
        'no_action_forced',true);
  END IF;
  IF v_candidate='put_down' AND v_object.physical_state->>'held_by'<>'aurora' THEN
     RETURN jsonb_build_object('status','release_physically_unavailable',
        'no_action_forced',true);
  END IF;

  IF v_decision->>'candidate_motor' NOT IN ('pick_up','put_down') THEN
     RETURN jsonb_build_object('status','unlearned_motor_intent',
        'no_scripted_substitute',true);
  END IF;
  -- Every candidate is scored against Aurora's SAME original 128-channel
  -- executive firing. When not carrying an object, her brain may select
  -- approach, orient, reach or grasp; no visitor action or fixed walk script.
  -- Bone/joint coordinates remain the concern of the original IK executor.
  v_dx:=(v_object.position->>'x')::double precision
        -coalesce((v_run.settings->'avatar_position'->>'x')::double precision,5);
  v_dy:=(v_object.position->>'y')::double precision
        -coalesce((v_run.settings->'avatar_position'->>'y')::double precision,10);
  IF v_held=0 THEN
    v_score:=-1e9;
    FOR v_kind IN SELECT unnest(ARRAY['pick_up','walk_to','orient_to','reach_to']::text[])
    LOOP
      IF v_kind='reach_to' AND sqrt(v_dx*v_dx+v_dy*v_dy)>1.65 THEN
        CONTINUE;
      END IF;
      IF v_kind='walk_to' AND sqrt(v_dx*v_dx+v_dy*v_dy)<0.85 THEN
        CONTINUE;
      END IF;
      -- Do not mark an in-place turn as valid visual attention when the
      -- target is beneath the real head-camera's achievable viewing cone.
      -- Only applies to physically modeled blocks. This is a mechanical
      -- affordance, not a scripted goal or override of the neural ranking.
      IF v_kind='orient_to' AND v_object.kind='block'
         AND coalesce((aurora_v2.estimate_eye_frustum_033(
                v_id,v_object.id)->>'possible_with_original_bounded_head_joint')::boolean,false)
                IS DISTINCT FROM true
      THEN
        CONTINUE;
      END IF;
      v_trial:=aurora_v2.action_coherence_v3(
         v_id,v_cycle.stimulus_id,jsonb_build_object(
           'goal_kind',v_kind,'color',v_object.properties->>'color',
           'shape',v_object.properties->>'shape','count','one'));
      IF v_trial>v_score THEN
        v_score:=v_trial;
        v_candidate:=v_kind;
      END IF;
    END LOOP;
  ELSE
    v_score:=aurora_v2.action_coherence_v3(
       v_id,v_cycle.stimulus_id,jsonb_build_object(
         'goal_kind','put_down',
         'color',v_object.properties->>'color',
         'shape',v_object.properties->>'shape','count','one'));
  END IF;
  v_reflect:=aurora_v2.action_coherence_v3(
     v_id,v_cycle.stimulus_id,
     '{"goal_kind":"continue thinking reflect internally"}'::jsonb);
  IF v_score<=greatest(v_reflect+0.015,0.10) THEN
    RETURN jsonb_build_object('status','neural_decision_to_remain_still',
       'motor_score',v_score,'reflect_score',v_reflect,'no_action_forced',true);
  END IF;
  SELECT count(*) INTO v_goals FROM aurora_v2.motor_goals
    WHERE run_id=v_id AND status IN ('active','pending');
  IF v_goals>0 THEN
    RETURN jsonb_build_object('status','waiting_for_previous_motor_goal',
       'pending_goals',v_goals,'no_action_forced',true);
  END IF;
  SELECT max(created_at) INTO v_previous
    FROM aurora_v2.motor_goals
    WHERE run_id=v_id AND outcome->>'controller_version'='neural_body_gate_v2'
      AND status IN ('active','completed');
  IF v_previous > clock_timestamp()-interval '2 seconds' THEN
    RETURN jsonb_build_object('status','neural_motor_refractory_window',
       'no_action_forced',true);
  END IF;
  -- Do not let a transient physics/IK error trap her motor intent for
  -- ten minutes; retain a short failure backoff instead of forcing a retry.
  SELECT max(created_at) INTO v_previous
    FROM aurora_v2.motor_goals
    WHERE run_id=v_id AND outcome->>'controller_version'='neural_body_gate_v2'
      AND status='failed';
  IF v_previous > clock_timestamp()-interval '90 seconds' THEN
    RETURN jsonb_build_object('status','recent_motor_failure_backoff',
       'no_action_forced',true);
  END IF;

  -- The brain chooses the intention. The existing body executor provides
  -- navigation, inverse kinematics, grip, collision and sensory feedback.
  IF v_candidate='pick_up' THEN
    v_plan:=jsonb_build_array(
       jsonb_build_object('primitive','navigate','object_id',v_object.id),
       jsonb_build_object('primitive','orient','object_id',v_object.id),
       jsonb_build_object('primitive','reach','object_id',v_object.id),
       jsonb_build_object('primitive','grasp','object_id',v_object.id)
    );
  ELSIF v_candidate='put_down' THEN
    v_plan:=jsonb_build_array(
       jsonb_build_object('primitive','release','object_id',v_object.id,
          'destination_ref','avatar_position')
    );
  ELSIF v_candidate='walk_to' THEN
    v_plan:=jsonb_build_array(
       jsonb_build_object('primitive','navigate','object_id',v_object.id)
    );
  ELSIF v_candidate='orient_to' THEN
    v_plan:=jsonb_build_array(
       jsonb_build_object('primitive','orient','object_id',v_object.id)
    );
  ELSIF v_candidate='reach_to' THEN
    v_plan:=jsonb_build_array(
       jsonb_build_object('primitive','reach','object_id',v_object.id)
    );
  ELSE
    RETURN jsonb_build_object('status','motor_not_yet_learned',
       'no_scripted_substitute',true);
  END IF;

  v_plan:=aurora_v2.normalize_motor_program_v6(v_plan);
  v_valid:=aurora_v2.resolve_motor_program_step_v6(v_id,v_plan->0);
  IF coalesce((v_valid->>'valid')::boolean,false) IS NOT TRUE THEN
    RETURN jsonb_build_object('status','motor_program_not_physically_resolvable',
       'reason',v_valid,'no_action_forced',true);
  END IF;

  v_authorized:=coalesce((v_run.settings->>'native_motor_enabled')::boolean,false)
      AND coalesce((v_run.settings->>'subconscious_motor_enabled')::boolean,false);
  IF p_dry_run OR NOT v_authorized THEN
    RETURN jsonb_build_object('status','dry_run_or_motor_not_enabled',
       'dry_run',p_dry_run,'motor_enabled',v_authorized,
       'cycle_id',v_cycle.id,'cognitive_frame_id',v_frame.id,
       'source_stimulus_id',v_cycle.stimulus_id,'source_neural_channels',128,
       'goal_kind',v_candidate,'target_object_id',v_object.id,
       'primitive_plan',v_plan,
       'motor_score',v_score,'reflect_score',v_reflect,
       'neural_action_selected',true,'motor_executed',false);
  END IF;

  IF EXISTS(SELECT 1 FROM aurora_v2.motor_goals
       WHERE run_id=v_id AND source_stimulus_id=v_cycle.stimulus_id
         AND outcome->>'controller_version'='neural_body_gate_v2') THEN
     RETURN jsonb_build_object('status','neural_cycle_already_consumed',
       'cycle_id',v_cycle.id,'no_duplicate_action',true);
  END IF;

  v_bound:=jsonb_build_object(
       'target_object_id',v_object.id,'motor_program_version','general_v6',
       'primitive_plan',v_plan,'source','original_native_neural_cycle',
       'source_frame_id',v_frame.id,'neural_cycle_id',v_cycle.id);
  INSERT INTO aurora_v2.motor_goals
       (run_id,source_thought_id,source_stimulus_id,
        goal_kind,target_kind,origin,status,outcome)
  VALUES(v_id,null,v_cycle.stimulus_id,
       v_candidate,v_object.kind,'self_initiated','active',
       jsonb_build_object('controller_version','neural_body_gate_v2',
          'intent_binding',v_bound,
          'motor_program_version','general_v6',
          'source_neural_channels',128,'source_cognitive_frame_id',v_frame.id,
          'source_native_cycle_id',v_cycle.id,
          'motor_score',v_score,'reflect_score',v_reflect,
          'neural_nonverbal_decision',true,
          'viewer_has_motor_authority',false,
          'no_second_aurora',true,
          'candidate_motor_set','physical_affordances_neural_scored_v3'))
  RETURNING id INTO v_goal_id;

  UPDATE aurora_v2.cognitive_frames
    SET decision=decision||jsonb_build_object(
      'neural_body_handoff',jsonb_build_object(
        'goal_id',v_goal_id,'goal_kind',v_candidate,
        'physically_feasible',true,
        'motor_score',v_score,'reflect_score',v_reflect,
        'source_original_neural_cycle_id',v_cycle.id,
        'nonverbal_motor_intention',true,
        'viewer_has_motor_authority',false))
  WHERE id=v_frame.id AND run_id=v_id;
  v_advance:=aurora_v2.advance_motor_goal(v_goal_id);
  RETURN jsonb_build_object('status','neural_motor_goal_handed_to_original_body',
       'goal_id',v_goal_id,'cycle_id',v_cycle.id,
       'source_cognitive_frame_id',v_frame.id,
       'goal_kind',v_candidate,'source_neural_channels',128,
       'motor_executor_result',v_advance,
       'no_external_llm',true,'viewer_has_motor_authority',false);
END;
$function$
;

-- process_neural_stimulus 
CREATE OR REPLACE FUNCTION aurora_v2.process_neural_stimulus(p_run uuid, p_stimulus bigint)
 RETURNS jsonb
 LANGUAGE plpgsql
 SET search_path TO ''
AS $function$
declare
 v_run aurora_v2.runs%rowtype;
 v_stim aurora_v2.stimuli%rowtype;
 v_code double precision[];
 v_region text;
 v_previous double precision[];
 v_state double precision[];
 v_source double precision[];
 v_main double precision[];
 v_shift double precision[];
 v_path record;
 v_old_source_id bigint;
 v_parent_sources jsonb;
 v_retrieved_ids bigint[];
 v_recall record;
 v_signal double precision;
 v_prediction double precision;
 v_error double precision;
 v_input_power double precision;
 v_output_power double precision;
 v_change_power double precision;
 v_regions_completed integer:=0;
 v_path_updates integer:=0;
 v_k integer;
 v_h integer;
 v_event_id bigint;
 v_order text[]:=array['sensory','visual','spatial','temporal','hippocampus','executive','motor'];
 v_held_back boolean;
begin
 select * into v_run from aurora_v2.runs where id=p_run for update;
 if not found then raise exception 'Unknown Aurora experiment'; end if;
 select * into v_stim from aurora_v2.stimuli where id=p_stimulus and run_id=p_run;
 if not found then raise exception 'Input event does not belong to this experiment'; end if;
 if exists(select 1 from aurora_v2.neural_firings where run_id=p_run
             and stimulus_id=p_stimulus and region='sensory') then
   return jsonb_build_object('already_processed',true,'stimulus_id',p_stimulus);
 end if;
 if not exists(select 1 from aurora_v2.neural_regions where run_id=p_run) then
   perform aurora_v2.initialize_neural_network(p_run);
 end if;
 v_code:=aurora_v2.encode_observation_128(p_stimulus);
 select id into v_event_id from aurora_v2.episodes
 where run_id=p_run and stimulus_id=p_stimulus;
 if v_event_id is not null then
   insert into aurora_v2.neural_episode_codes(run_id,episode_id,neural_code)
   values(p_run,v_event_id,v_code)
   on conflict(episode_id) do nothing;
 end if;

 foreach v_region in array v_order loop
   select activation into v_previous
   from aurora_v2.neural_regions where run_id=p_run and region=v_region;
   v_state:=array_fill(0.0::double precision,ARRAY[128]);
   v_parent_sources:='[]'::jsonb;
   v_retrieved_ids:=array[]::bigint[];
   for v_k in 1..128 loop
      -- Postgres rejects subnormal floating point multiplications at fast neural cadence.
      -- Round mathematically negligible (<1e-150) residues to zero,
      -- preserving all meaningful original native neural signals.
      if abs(v_previous[v_k])<1e-150 then v_previous[v_k]:=0.0; end if;
      v_state[v_k]:=0.22*v_previous[v_k];
      if v_region='sensory' then
        v_state[v_k]:=v_state[v_k]+0.90*v_code[v_k];
      end if;
   end loop;

   for v_path in
      select p.from_region,p.diagonal,p.offset_one,
      s.activation source_activation,s.last_stimulus_id source_stimulus_id
      from aurora_v2.neural_pathways p
      join aurora_v2.neural_regions s on s.run_id=p.run_id
       and s.region=p.from_region
      where p.run_id=p_run and p.to_region=v_region
      order by p.from_region
   loop
      if v_path.from_region='sensory' and (
       (v_region='visual' and v_stim.modality not in ('visual','image'))
    or (v_region='spatial' and v_stim.modality not in ('spatial','proprioception','kinesthetic'))
    or (v_region='temporal' and v_stim.modality not in ('text','speech','audio'))
   ) then
      continue;
   end if;
   v_source:=v_path.source_activation;
      v_parent_sources:=v_parent_sources||jsonb_build_array(
        jsonb_build_object('region',v_path.from_region,
          'current_input',v_path.source_stimulus_id=p_stimulus)
      );
      for v_k in 1..128 loop
        v_h:=(v_k%128)+1;
        v_signal:=v_path.diagonal[v_k]*v_source[v_k]
                 +v_path.offset_one[v_k]*v_source[v_h];
        v_state[v_k]:=v_state[v_k]+v_signal;
      end loop;
   end loop;

   if v_region='hippocampus' then
     for v_recall in
       with cue_tokens as (
         select distinct lower(t) token from
         unnest(regexp_split_to_array(coalesce(v_stim.observed_text,''),
         '[^[:alnum:]]+')) t where length(t)>=2
       )
       select c.episode_id,c.neural_code,count(distinct f.feature) matches
       from aurora_v2.neural_episode_codes c
       join aurora_v2.episodes ep on ep.id=c.episode_id
       join aurora_v2.episode_features f on f.episode_id=c.episode_id
       join cue_tokens t on t.token=f.feature
       where c.run_id=p_run and ep.stimulus_id<>p_stimulus
       and coalesce((ep.metadata->>'quarantined')::boolean,false)=false
       group by c.episode_id,c.neural_code
       order by matches desc,c.episode_id desc
       limit 3
     loop
       v_retrieved_ids:=array_append(v_retrieved_ids,v_recall.episode_id);
       for v_k in 1..128 loop
         v_state[v_k]:=v_state[v_k]+0.12*v_recall.neural_code[v_k];
       end loop;
     end loop;
   end if;

   v_input_power:=0.0;
   v_output_power:=0.0;
   v_change_power:=0.0;
   for v_k in 1..128 loop
      if abs(v_state[v_k])<1e-150 then v_state[v_k]:=0.0; end if;
      if abs(v_previous[v_k])<1e-150 then v_previous[v_k]:=0.0; end if;
      v_input_power:=v_input_power+v_state[v_k]*v_state[v_k];
      v_state[v_k]:=v_state[v_k]/(1.0+abs(v_state[v_k]));
      v_output_power:=v_output_power+v_state[v_k]*v_state[v_k];
      v_change_power:=v_change_power+
      (v_state[v_k]-v_previous[v_k])*(v_state[v_k]-v_previous[v_k]);
   end loop;
   update aurora_v2.neural_regions
   set activation=v_state,
       processed_count=processed_count+1,
       last_stimulus_id=p_stimulus,
       updated_at=now()
   where run_id=p_run and region=v_region;

   insert into aurora_v2.neural_firings(run_id,stimulus_id,region,
     input_energy,output_energy,change_energy,firing_state,causal_trace)
   values(p_run,p_stimulus,v_region,
     sqrt(v_input_power),sqrt(v_output_power),sqrt(v_change_power),v_state,
     jsonb_build_object('source_stimulus_id',p_stimulus,'parent_paths',v_parent_sources,
       'recalled_episode_ids',to_jsonb(v_retrieved_ids),
       'activation','x/(1+abs(x))','learned_no_emotion_labels',true)
   );
   v_regions_completed:=v_regions_completed+1;

   for v_path in
      select p.from_region,p.to_region,p.diagonal,p.offset_one,
       s.activation source_activation,
       s.last_stimulus_id source_stimulus_id
      from aurora_v2.neural_pathways p
      join aurora_v2.neural_regions s
       on s.run_id=p.run_id and s.region=p.from_region
      where p.run_id=p_run and p.to_region=v_region
      order by p.from_region
   loop
      if v_path.source_stimulus_id is distinct from p_stimulus then continue;end if;
      if v_path.from_region='sensory' and (
       (v_region='visual' and v_stim.modality not in ('visual','image'))
    or (v_region='spatial' and v_stim.modality not in ('spatial','proprioception','kinesthetic'))
    or (v_region='temporal' and v_stim.modality not in ('text','speech','audio'))
   ) then
      continue;
   end if;
   v_source:=v_path.source_activation;
      v_main:=v_path.diagonal;
      v_shift:=v_path.offset_one;
      for v_k in 1..128 loop
         v_h:=(v_k%128)+1;
         v_prediction:=v_main[v_k]*v_source[v_k]+v_shift[v_k]*v_source[v_h];
         v_error:=v_state[v_k]-v_prediction;
         v_main[v_k]:=greatest(-1.0,least(1.0,
            v_main[v_k]+0.015*v_error*v_source[v_k]));
         v_shift[v_k]:=greatest(-1.0,least(1.0,
            v_shift[v_k]+0.015*v_error*v_source[v_h]));
      end loop;
      update aurora_v2.neural_pathways
      set diagonal=v_main,offset_one=v_shift,
          training_samples=training_samples+1
      where run_id=p_run and from_region=v_path.from_region and to_region=v_region;
      v_path_updates:=v_path_updates+1;
   end loop;
 end loop;
 insert into aurora_v2.processing_cycles(run_id,cycle_tick,input_stimulus_id,operation,result)
 values(p_run,v_stim.tick,p_stimulus,'numeric_128_region_network_v1',
 jsonb_build_object('region_updates',v_regions_completed,
 'pathway_training_steps',v_path_updates,'cognition_kind','neural_activity_not_spoken_thought'));
 return jsonb_build_object('processed',true,'stimulus_id',p_stimulus,
 'regions_fired',v_regions_completed,'trainable_pathway_updates',v_path_updates,
 'channels_per_region',128,'automatically_spoke',false,
 'stored_as_personal_memory',v_event_id is not null);
end;$function$
;

