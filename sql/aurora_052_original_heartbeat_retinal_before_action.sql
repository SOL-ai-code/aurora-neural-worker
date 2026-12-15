-- Aurora 052: original native heartbeat now has a reversible
-- retinal-pixel pathway BEFORE executive action scoring.
-- Original exact rollback backup:
-- sql/aurora_052_pre_native_retina_original_functions_rollback.sql
-- Enable only by setting runs.settings.real_retina_052_for_neural_input=true
-- after original retinal source and neural encoder are verified.
-- Without a new genuine retinal sample, it does not invent a visual input.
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

    -- Aurora 052: the actual optical camera's SHORT-TERM RGB retinal
    -- signal enters the original 7x128-channel brain BEFORE executive scoring.
    -- No object labels, color names, shape names, coordinates or database
    -- "observed_objects" are presented to the visual neural region.
    -- The earlier world-object registry is only a motor-affordance scaffold;
    -- it has NOT been learned from pixels and must not be called recognition.
    IF coalesce((v_run.settings->>'real_retina_052_for_neural_input')::boolean,false) THEN
       v_stim:=aurora_v2.observe_live_retina_052(false);
       IF v_stim->>'status'<>'actual_retinal_pixels_processed_by_original_neural_regions' THEN
          RETURN jsonb_build_object(
            'active',true,'due',false,
            'reason','no_new_verified_retinal_perception',
            'retinal_status',v_stim->>'status',
            'no_fake_visual_episode_created',true,
            'motor_action_forbidden_without_new_eyesight',true);
       END IF;
       v_stim_id:=(v_stim->>'stimulus_id')::bigint;
    ELSE
       -- Deprecated legacy word-based perception retained ONLY as a reversible
       -- rollback while the live original retina is being validated.
       v_caption:=concat_ws(' ',
          'LEGACY DATABASE OBJECT METADATA (NOT AN EYE IMAGE):',
          coalesce(v_best.properties->>'color',''),
          coalesce(v_best.properties->>'shape',''),v_best.kind,
          'at',v_best.position::text);
       v_stim:=aurora_v2.observe_experience(v_run_id,'environment','visual',v_caption,
         jsonb_build_object('source','legacy_database_metadata_proxy_not_real_retina',
           'source_object_id',v_best.id,'source_world','bedroom',
           'not_actual_eye_visual_perception',true,
           'no_external_llm',true));
       v_stim_id:=(v_stim->>'stimulus_id')::bigint;
    END IF;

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
       'retinal_source',CASE WHEN coalesce((v_run.settings->>'real_retina_052_for_neural_input')::boolean,false)
           THEN 'original_head_eye_pixel_rgb128_052' ELSE 'legacy_metadata_not_actual_sight' END,
       'retinal_stimulus_id',CASE WHEN coalesce((v_run.settings->>'real_retina_052_for_neural_input')::boolean,false)
           THEN v_stim_id ELSE NULL END,
       'object_recognition_from_retina_proven',false,
       'motor_target_chooser_uses_world_affordance_registry',true,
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
