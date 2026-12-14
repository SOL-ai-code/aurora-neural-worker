CREATE OR REPLACE FUNCTION aurora_v2.queue_frame_render_legacy_v3(p_frame bigint, p_purpose text DEFAULT 'surface_expression'::text)
 RETURNS bigint
 LANGUAGE plpgsql
 SET search_path TO ''
AS $function$
declare
  f aurora_v2.cognitive_frames%rowtype;
  qid bigint;
  payload jsonb;
begin
  -- Absolute Qwen / external-renderer exclusion for the ONE active Aurora.
  -- No neural latent or language queue may be exported to a former renderer.
  if exists(
      select 1 from aurora_v2.cognitive_frames as proof_frame
      join aurora_v2.runs as proof_run on proof_run.id=proof_frame.run_id
      where proof_frame.id=p_frame and proof_run.id='bd873088-c812-4392-9098-ba608f3a338a'::uuid
        and coalesce((proof_run.settings->>'no_external_language_model')::boolean,false)
  ) then
      update aurora_v2.cognitive_frames set status='closed',
         decision=decision || jsonb_build_object(
            'external_renderer_blocked',true,
            'native_language_only',true,
            'render_queue_insertion_suppressed',true)
      where id=p_frame and status='decided';
      return null;
  end if;
  select * into f
  from aurora_v2.cognitive_frames
  where id=p_frame
  for update;

  if not found then raise exception 'cognitive_frame_not_found'; end if;
  if f.status <> 'decided' then raise exception 'render_requires_decided_frame'; end if;

  payload:=aurora_v2.renderer_source_payload_v10(f.id);

  insert into aurora_v2.language_render_requests(
    run_id,
    cognitive_frame_id,
    purpose,
    status,
    source_content_hash,
    source_payload,
    renderer_may_add_content
  )
  values(
    f.run_id,
    f.id,
    p_purpose,
    'queued',
    md5(payload::text),
    payload,
    false
  )
  returning id into qid;

  return qid;
end;
$function$;

CREATE OR REPLACE FUNCTION aurora_v2.queue_frame_render_v3(p_frame bigint, p_purpose text DEFAULT 'surface_expression'::text)
 RETURNS bigint
 LANGUAGE plpgsql
 SET search_path TO ''
AS $function$
declare
  f aurora_v2.cognitive_frames%rowtype;
  payload_v jsonb;
  rid bigint;
begin
  -- Absolute Qwen / external-renderer exclusion for the ONE active Aurora.
  -- No neural latent or language queue may be exported to a former renderer.
  if exists(
      select 1 from aurora_v2.cognitive_frames as proof_frame
      join aurora_v2.runs as proof_run on proof_run.id=proof_frame.run_id
      where proof_frame.id=p_frame and proof_run.id='bd873088-c812-4392-9098-ba608f3a338a'::uuid
        and coalesce((proof_run.settings->>'no_external_language_model')::boolean,false)
  ) then
      update aurora_v2.cognitive_frames set status='closed',
         decision=decision || jsonb_build_object(
            'external_renderer_blocked',true,
            'native_language_only',true,
            'render_queue_insertion_suppressed',true)
      where id=p_frame and status='decided';
      return null;
  end if;
  select * into f from aurora_v2.cognitive_frames where id=p_frame;
  if not found then raise exception 'cognitive_frame_not_found'; end if;

  if p_purpose<>'screen_reply'
     or coalesce(f.perception->>'origin','')<>'conversation' then
    return aurora_v2.queue_frame_render_legacy_v3(p_frame,p_purpose);
  end if;

  payload_v:=aurora_v2.renderer_source_payload_v12(f.id);

  insert into aurora_v2.language_render_requests(
    run_id,cognitive_frame_id,purpose,status,
    source_content_hash,source_payload,renderer_may_add_content
  )
  values(
    f.run_id,f.id,'screen_reply','queued',
    md5(payload_v::text||':screen_reply:v12'),
    payload_v,false
  )
  returning id into rid;

  update aurora_v2.live_chat_messages
  set cognitive_frame_id=f.id,
      render_request_id=rid
  where stimulus_id=f.trigger_stimulus_id;

  return rid;
end;
$function$;

