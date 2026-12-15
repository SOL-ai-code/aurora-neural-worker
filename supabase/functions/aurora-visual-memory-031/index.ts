import postgres from 'npm:postgres@3.4.7';
const RUN='bd873088-c812-4392-9098-ba608f3a338a';
const SENSOR='https://aurora-original-eye-sensor-031-production.up.railway.app/api/visual031/capture';
const db=Deno.env.get('SUPABASE_DB_URL')||'';
const sql=db?postgres(db,{prepare:false,max:2,connect_timeout:9,idle_timeout:10}):null;
const reply=(status:number,data:unknown)=>new Response(JSON.stringify(data),{status,headers:{
 'content-type':'application/json; charset=utf-8','cache-control':'no-store',
 'referrer-policy':'no-referrer','x-content-type-options':'nosniff'}});
const hash=async(v:Uint8Array)=>Array.from(
 new Uint8Array(await crypto.subtle.digest('SHA-256',v)),
 b=>b.toString(16).padStart(2,'0')).join('');
const decode=(s:string,max:number)=>{
 if(!/^[a-zA-Z0-9+/]+={0,2}$/.test(s)||s.length>max*1.37+8)throw Error('invalid_image_base64');
 const u=Uint8Array.from(atob(s),c=>c.charCodeAt(0));
 if(u.length>max)throw Error('frame_too_large');return u;
};
Deno.serve(async(req:Request)=>{
 const path=new URL(req.url).pathname;
 if(!sql)return reply(503,{error:'visual_storage_unavailable'});
 if(req.method==='GET'&&path.endsWith('/status')){
  try{
   const x=await sql.unsafe('select count(*)::int as n,max(captured_at) as latest,count(*) filter (where rgb320_jpeg_base64 is not null)::int as full_images from aurora_v2.visual_observations_031 where run_id=$1::uuid',[RUN]);
   const features=await sql.unsafe('select count(*)::int as n from aurora_v2.visual_features_032 where run_id=$1::uuid',[RUN]);
   const recent=await sql.unsafe('select observation_id,nearest_prior_observation_id,nearest_prior_distance from aurora_v2.visual_features_032 where run_id=$1::uuid order by created_at desc limit 1',[RUN]);
   const ev=await sql.unsafe('select pending_action_id,active_action_id,in_flight,events_received,events_coalesced,captures_stored,captures_skipped,captures_failed,last_status,last_observation_id,last_finished_at from aurora_v2.visual_event_capture_state_049 where run_id=$1::uuid',[RUN]);
   return reply(200,{original_run_id:RUN,experiment:'031_032',
    observations:x[0]?.n||0,last_capture:x[0]?.latest||null,
    preserved_original_full_rgb_frames:x[0]?.full_images||0,
    provisional_compact_visual_codes:features[0]?.n||0,
    nearest_prior_original_eye_observation_id:recent[0]?.nearest_prior_observation_id||null,
    nearest_prior_visual_distance:recent[0]?.nearest_prior_distance??null,
    recognition_model_promoted:false,
    neural_learning_integrated:false,original_memories_modified:false,
    original_motor_state_modified:false,event_driven_storage:true,
    capture_policy:'original_motor_event_and_visual_novelty_not_elapsed_time',
    event_pipeline:ev[0]||null});
  }catch{return reply(503,{error:'visual_status_unavailable'});}
 }
 const eventDriven=req.method==='POST'&&path.endsWith('/event');
 if(req.method!=='POST'||!(path.endsWith('/capture')||eventDriven))
  return reply(405,{error:'get_status_or_post_capture_or_event'});
 let activeActionId:number|null=null;
 let activeObjectId:string|null=null;
 let completion='capture_failed';
 let savedObservationId:string|null=null;
 try{
  if(eventDriven){
   // Only a committed, verified original motor event can activate the sensor.
   const claim=await sql.unsafe(
    "update aurora_v2.visual_event_capture_state_049 set active_action_id=pending_action_id,active_action_kind=pending_action_kind,active_object_id=pending_object_id,pending_action_id=null,pending_action_kind=null,pending_object_id=null,updated_at=now() where run_id=$1::uuid and in_flight and pending_action_id is not null and active_action_id is null returning active_action_id,active_object_id",
    [RUN]);
   if(!claim.length)return reply(200,{status:'no_queued_original_motor_event'});
   activeActionId=Number(claim[0].active_action_id);
   activeObjectId=claim[0].active_object_id||null;
   const verified=await sql.unsafe(
    "select a.id from aurora_v2.actions a join aurora_v2.motor_goals g on g.run_id=a.run_id and g.last_action_id=a.id where a.run_id=$1::uuid and a.id=$2::bigint and a.world_result->>'executed'='true' and g.origin='self_initiated' and g.status='completed' and g.outcome->>'controller_version'='neural_body_gate_v2' and g.outcome->>'source_neural_channels'='128' limit 1",
    [RUN,activeActionId]);
   if(!verified.length){completion='invalid_event';return reply(409,{error:'unverified_original_neural_motor_event'});}
  }
  // Fresh image for each accepted event. Duplicate filtering is based on
  // actual pixels and optical pose, never on minutes since the last image.
  const latest=await sql.unsafe('select captured_at,scene_sha256,image_phash_64,eye_pose from aurora_v2.visual_observations_031 where run_id=$1::uuid order by stored_at desc limit 1',[RUN]);
  const stop=new AbortController(),timer=setTimeout(()=>stop.abort(),190000);
  let response:Response;
  try{response=await fetch(SENSOR,{signal:stop.signal,cache:'no-store'})}
  finally{clearTimeout(timer)}
  if(!response.ok)return reply(503,{error:'original_eye_sensor_unavailable',http_status:response.status});
  const v=await response.json();
  if(v.cached===true) return reply(409,{error:'stale_sensor_frame_rejected'});
  if(v.run_id!==RUN||v.source!=='actual_original_threejs_head_eye_camera'
   ||v.visual_basis!=='aurora-031-original-rgb-eye-provisional-v1'
   ||v.frame_width!==320||v.frame_height!==240
   ||v.block_count<18||v.block_count>300
   ||v.neural_model_trained_on_this_frame!==false
   ||v.autobiographical_memory_promoted!==false
   ||v.body_actions_requested!==0
   ||v.room_or_motor_state_modified!==false
   ||v.motor_authority_pose_sync_verified!==true
   ||!( (v.motor_authority_before_after_stable===true &&
          v.sensor_pose_sync_version==='original_body_authority_settled_v042')
     || (v.motor_authority_snapshot_verified===true &&
          v.sensor_pose_sync_version==='original_saved_motor_snapshot_v049')))
   return reply(409,{error:'original_eye_provenance_failed_or_body_not_settled'});
  if(!/^[a-f0-9]{64}$/.test(v.rgb_jpeg_sha256)
   ||!/^[a-f0-9]{64}$/.test(v.scene_state_digest)
   ||!/^[0-9a-f]{16}$/.test(v.rgb_perceptual_hash_64||'')
   ||v.rgb48_patch_basis!=='rgb48_patches_4x4_untrained_v1'
   ||!Array.isArray(v.rgb48_patch_rgb)
   ||v.rgb48_patch_rgb.length!==48
   ||v.rgb48_patch_rgb.some((n:unknown)=>typeof n!=='number'||!Number.isFinite(n)||n<0||n>1)
   ||typeof v.rgb_jpeg_b64!=='string'||typeof v.rgb48_png_b64!=='string'
   ||!v.eye_pose||!Number.isFinite(v.eye_pose.x)
   ||!Number.isFinite(v.eye_pose.z)||!Number.isFinite(v.eye_pose.yaw))
   return reply(422,{error:'original_eye_metadata_invalid'});
  const jpeg=decode(v.rgb_jpeg_b64,240000);
  if(await hash(jpeg)!==v.rgb_jpeg_sha256||jpeg[0]!==255||jpeg[1]!==216)
   return reply(422,{error:'full_eye_frame_checksum_failed'});
  const thumb=decode(v.rgb48_png_b64,50000);
  if(thumb.length<100||thumb[0]!==137||thumb[1]!==80||thumb[2]!==78||thumb[3]!==71)
   return reply(422,{error:'compact_eye_memory_not_png'});
  const at=Date.parse(v.captured_at);
  if(!Number.isFinite(at)||Math.abs(Date.now()-at)>180000)
   return reply(422,{error:'eye_frame_not_fresh'});
  // Avoid filling Aurora's provisional memory with near-identical frames.
  // Scene hash confirms whether the original saved object positions changed;
  // optical hash and pose detect meaningful visual differences.
  if(latest.length && latest[0].image_phash_64){
   const last=latest[0];
   const xor=BigInt('0x'+last.image_phash_64)^BigInt('0x'+v.rgb_perceptual_hash_64);
   let bits=0,remain=xor;
   while(remain>0n){bits+=Number(remain&1n);remain>>=1n;}
   const prior=typeof last.eye_pose==='string'?JSON.parse(last.eye_pose):last.eye_pose;
   const poseDelta=Math.hypot((prior?.x??0)-v.eye_pose.x,(prior?.z??0)-v.eye_pose.z);
   // The head can rotate independently of the root. Compare the actual
   // optical forward vectors, not only body yaw, to avoid discarding genuine
   // gaze changes as duplicates when the avatar stays in one place.
   const wrappedAngle=(a:number,b:number)=>Math.abs(Math.atan2(Math.sin(a-b),Math.cos(a-b)));
   const angleDelta=wrappedAngle(prior?.yaw??0,v.eye_pose.yaw);
   const opticalFields=['forward_x','forward_y','forward_z'] as const;
   const fullOptical=opticalFields.every(k=>
     Number.isFinite(prior?.[k]) && Number.isFinite(v.eye_pose[k]));
   let gazeDelta=angleDelta;
   if(fullOptical){
     const dot=opticalFields.reduce((sum,k)=>sum+prior[k]*v.eye_pose[k],0);
     const normA=Math.hypot(...opticalFields.map(k=>prior[k]));
     const normB=Math.hypot(...opticalFields.map(k=>v.eye_pose[k]));
     if(normA>0.9 && normB>0.9)
       gazeDelta=Math.acos(Math.max(-1,Math.min(1,dot/(normA*normB))));
   }else if(Number.isFinite(prior?.head_pitch)&&Number.isFinite(v.eye_pose.head_pitch)){
     gazeDelta=Math.max(angleDelta,Math.abs(prior.head_pitch-v.eye_pose.head_pitch));
   }
   if(last.scene_sha256===v.scene_state_digest && bits<=4 && poseDelta<0.08 && gazeDelta<0.035){
     completion='unchanged_visual_scene';
     return reply(200,{status:'unchanged_visual_scene',perceptual_bit_changes:bits,
       new_memory_created:false,original_neural_weights_changed:false});
   }
  }
  // 48 RGB patch means are an UNTRAINED sensory compression, not a learned
  // mental image. The source image remains private and version-identified.
  const candidates=await sql.unsafe(
    'select observation_id,patch_rgb from aurora_v2.visual_features_032 where run_id=$1::uuid order by created_at desc limit 32',[RUN]);
  let nearestId:null|string=null,nearestDistance:null|number=null;
  for(const candidate of candidates){
    let prior:number[];
    if(Array.isArray(candidate.patch_rgb))prior=candidate.patch_rgb.map(Number);
    else if(typeof candidate.patch_rgb==='string')
      prior=candidate.patch_rgb.replace(/^[{]|[}]$/g,'').split(',').map(Number);
    else continue;
    if(prior.length!==48||prior.some(n=>!Number.isFinite(n)))continue;
    const distance=Math.sqrt(prior.reduce(
      (sum,n,i)=>sum+(n-v.rgb48_patch_rgb[i])**2,0));
    if(nearestDistance===null||distance<nearestDistance){
      nearestDistance=distance;
      nearestId=String(candidate.observation_id);
    }
  }
  const array48='{'+v.rgb48_patch_rgb.map((n:number)=>n.toFixed(6)).join(',')+'}';
  // Persist the motor-authority attestation beside the actual articulated
  // camera pose so later motion benchmarks can exclude legacy mid-interpolation
  // frames. Never update original memories, controller or physical actions.
  const provenancePose={
    ...v.eye_pose,
    motor_authority_pose_sync_verified:true,
    motor_authority_before_after_stable:v.motor_authority_before_after_stable===true,
    motor_authority_snapshot_verified:v.motor_authority_snapshot_verified===true,
    sensor_pose_sync_version:v.sensor_pose_sync_version,
    visual_capture_trigger:eventDriven?'verified_original_native_motor_event':'manual_original_eye_request',
    original_motor_action_event_id:eventDriven?activeActionId:null,
    original_motor_event_target_object_id:eventDriven?activeObjectId:null,
    visual_event_attribution:'event_triggered_not_single_action_causality'
  };
  // Atomic: never create a visual memory whose compact code failed to save.
  const insert="with saved as (insert into aurora_v2.visual_observations_031 (run_id,basis,captured_at,source,eye_pose,scene_sha256,rgb_jpeg_sha256,rgb48_png_base64,block_count,image_phash_64,rgb320_jpeg_base64) select $1::uuid,$2::text,$3::timestamptz,$4::text,($5::jsonb#>>'{}')::jsonb,$6::text,$7::text,$8::text,$9::int,$10::char(16),$11::text on conflict(run_id,rgb_jpeg_sha256) do nothing returning id,captured_at), codes as (insert into aurora_v2.visual_features_032(observation_id,run_id,basis,patch_rgb,nearest_prior_observation_id,nearest_prior_distance) select saved.id,$1::uuid,$12::text,$13::real[],$14::bigint,$15::real from saved returning observation_id) select saved.id,saved.captured_at from saved join codes on codes.observation_id=saved.id";
  const saved=await sql.unsafe(insert,[RUN,v.visual_basis,v.captured_at,v.source,
   JSON.stringify(provenancePose),v.scene_state_digest,v.rgb_jpeg_sha256,
   v.rgb48_png_b64,v.block_count,v.rgb_perceptual_hash_64,v.rgb_jpeg_b64,
   v.rgb48_patch_basis,array48,nearestId,nearestDistance]);
  if(!saved.length){completion='duplicate_original_eye_checksum';return reply(200,{status:'duplicate_original_eye_checksum',no_new_memory:true});}
  savedObservationId=String(saved[0].id);
  completion='stored_genuine_event_eye';
  return reply(200,{status:'provisional_original_eye_saved',
   observation_id:String(saved[0].id),captured_at:saved[0].captured_at,
   checksum:v.rgb_jpeg_sha256,visual_basis:v.visual_basis,
   storage:'private_original_full_320x240_rgb_and_48x48_thumbnail',
   untrained_sensory_code_dimensions:48,
   nearest_prior_observation_id:nearestId,
   nearest_prior_visual_distance:nearestDistance,
   original_neural_weights_changed:false,original_motor_state_changed:false,
   no_external_pretrained_llm:true,recognized_objects_validated:false});
 }catch(e){
  console.error('original_031_capture_failed',e instanceof Error?e.message:'unknown');
  return reply(503,{error:'sensor_or_persistence_failure'});
 }finally{
  if(eventDriven&&activeActionId!==null){
   try{
    await sql.unsafe(
      "update aurora_v2.visual_event_capture_state_049 set in_flight=false,processing_started_at=null,active_action_id=null,active_action_kind=null,active_object_id=null,last_status=$3::text,last_error=case when $3='capture_failed' then 'sensor_or_persistence_failure' else null end,last_observation_id=coalesce($4::bigint,last_observation_id),last_processed_object_id=coalesce($5::text,last_processed_object_id),captures_stored=captures_stored+case when $3='stored_genuine_event_eye' then 1 else 0 end,captures_failed=captures_failed+case when $3='capture_failed' then 1 else 0 end,captures_skipped=captures_skipped+case when $3<>'capture_failed' and $3<>'stored_genuine_event_eye' then 1 else 0 end,last_finished_at=now(),updated_at=now() where run_id=$1::uuid and active_action_id=$2::bigint",
      [RUN,activeActionId,completion,savedObservationId,activeObjectId]);
    if(completion!=='capture_failed')
      await sql.unsafe('select aurora_v2.visual_dispatch_event_049() as dispatched');
   }catch(doneError){
    console.error('original_049_event_finalize_failed',
      doneError instanceof Error?doneError.message:'unknown');
   }
  }
 }
});
