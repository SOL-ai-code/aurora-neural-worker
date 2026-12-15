-- Aurora 052: replace word-hashing ONLY for verified new modality 'retinal'.
-- Existing original 128D weights and non-retinal memory processing are kept.
-- Original exact bodies: sql/aurora_052_pre_native_retina_original_functions_rollback.sql
CREATE OR REPLACE FUNCTION aurora_v2.encode_observation_128(p_stimulus bigint)
 RETURNS double precision[]
 LANGUAGE plpgsql
 STABLE
 SET search_path TO ''
AS $function$
declare
 v_text text;
 v_modality text;
 v_data jsonb;
 v_cell record;
 v_vec double precision[]:=array_fill(0.0::double precision,ARRAY[128]);
 v_word text;
 v_i integer;v_idx integer;
 v_mag double precision:=0;
begin
 select modality,data,lower(coalesce(observed_text,'')||' '||modality||' '||coalesce(data::text,''))
 into v_modality,v_data,v_text
 from aurora_v2.stimuli where id=p_stimulus;
 if v_modality is null then raise exception 'Unknown stimulus';end if;
 -- Retinal stimuli are numeric photoreceptor input, NOT tokens or an
 -- omniscient database object/color/shape catalog. Do not hash JSON!
 IF v_modality='retinal' THEN
   IF v_data->>'source'<>'original_live_retina_052'
       OR jsonb_typeof(v_data->'retinal128') IS DISTINCT FROM 'array'
       OR jsonb_array_length(v_data->'retinal128')<>128
   THEN RAISE EXCEPTION 'Unverified retinal numeric stimulus'; END IF;
   SELECT array_agg(v::double precision ORDER BY ord)
     INTO v_vec FROM jsonb_array_elements_text(v_data->'retinal128')
       WITH ORDINALITY AS x(v,ord);
   IF cardinality(v_vec)<>128 THEN RAISE EXCEPTION 'Retinal neural dimensions invalid';END IF;
   FOR v_i IN 1..128 LOOP
     IF v_vec[v_i] IS NULL OR abs(v_vec[v_i])>1.1
     THEN RAISE EXCEPTION 'Invalid retinal signal component'; END IF;
   END LOOP;
   RETURN v_vec;
 END IF;
 IF v_text is null THEN RAISE EXCEPTION 'Missing non-retinal stimulus'; END IF;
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
       (v_region='visual' and v_stim.modality not in ('visual','image','retinal'))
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
REVOKE ALL ON FUNCTION aurora_v2.encode_observation_128(bigint) FROM PUBLIC,anon,authenticated;
REVOKE ALL ON FUNCTION aurora_v2.process_neural_stimulus(uuid,bigint) FROM PUBLIC,anon,authenticated;
