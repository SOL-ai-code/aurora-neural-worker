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
   const x=await sql.unsafe('select count(*)::int as n,max(captured_at) as latest from aurora_v2.visual_observations_031 where run_id=$1::uuid',[RUN]);
   return reply(200,{original_run_id:RUN,experiment:'031',
    observations:x[0]?.n||0,last_capture:x[0]?.latest||null,
    neural_learning_integrated:false,original_memories_modified:false,
    original_motor_state_modified:false});
  }catch{return reply(503,{error:'visual_status_unavailable'});}
 }
 if(req.method!=='POST'||!path.endsWith('/capture'))
  return reply(405,{error:'get_status_or_post_capture'});
 try{
  // The caller does NOT provide a frame. A fixed server-only sensor obtains
  // the actual image, and an insertion can occur at most every four minutes.
  const latest=await sql.unsafe('select captured_at,scene_sha256,image_phash_64,eye_pose from aurora_v2.visual_observations_031 where run_id=$1::uuid order by stored_at desc limit 1',[RUN]);
  if(latest.length&&Date.now()-new Date(latest[0].captured_at).getTime()<240000)
   return reply(200,{status:'rate_limited',no_new_memory:true});
  const stop=new AbortController(),timer=setTimeout(()=>stop.abort(),55000);
  let response:Response;
  try{response=await fetch(SENSOR,{signal:stop.signal,cache:'no-store'})}
  finally{clearTimeout(timer)}
  if(!response.ok)return reply(503,{error:'original_eye_sensor_unavailable',http_status:response.status});
  const v=await response.json();
  if(v.run_id!==RUN||v.source!=='actual_original_threejs_head_eye_camera'
   ||v.visual_basis!=='aurora-031-original-rgb-eye-provisional-v1'
   ||v.frame_width!==320||v.frame_height!==240
   ||v.block_count<18||v.block_count>300
   ||v.neural_model_trained_on_this_frame!==false
   ||v.autobiographical_memory_promoted!==false
   ||v.body_actions_requested!==0
   ||v.room_or_motor_state_modified!==false)
   return reply(409,{error:'original_eye_provenance_failed'});
  if(!/^[a-f0-9]{64}$/.test(v.rgb_jpeg_sha256)
   ||!/^[a-f0-9]{64}$/.test(v.scene_state_digest)
   ||!/^[0-9a-f]{16}$/.test(v.rgb_perceptual_hash_64||'')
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
   const angleDelta=Math.abs((prior?.yaw??0)-v.eye_pose.yaw);
   if(last.scene_sha256===v.scene_state_digest && bits<=4 && poseDelta<0.08 && angleDelta<0.08){
     return reply(200,{status:'unchanged_visual_scene',perceptual_bit_changes:bits,
       new_memory_created:false,original_neural_weights_changed:false});
   }
  }
  const insert='insert into aurora_v2.visual_observations_031 (run_id,basis,captured_at,source,eye_pose,scene_sha256,rgb_jpeg_sha256,rgb48_png_base64,block_count,image_phash_64) select $1::uuid,$2::text,$3::timestamptz,$4::text,$5::jsonb,$6::text,$7::text,$8::text,$9::int,$10::char(16) where not exists(select 1 from aurora_v2.visual_observations_031 where run_id=$1::uuid and stored_at>now()-interval \'4 minutes\') on conflict(run_id,rgb_jpeg_sha256) do nothing returning id,captured_at';
  const saved=await sql.unsafe(insert,[RUN,v.visual_basis,v.captured_at,v.source,
   JSON.stringify(v.eye_pose),v.scene_state_digest,v.rgb_jpeg_sha256,v.rgb48_png_b64,v.block_count,v.rgb_perceptual_hash_64]);
  if(!saved.length)return reply(200,{status:'duplicate_or_rate_limited',no_new_memory:true});
  return reply(200,{status:'provisional_original_eye_saved',
   observation_id:String(saved[0].id),captured_at:saved[0].captured_at,
   checksum:v.rgb_jpeg_sha256,visual_basis:v.visual_basis,
   storage:'private_48x48_original_eye_pixel_memory',
   original_neural_weights_changed:false,original_motor_state_changed:false,
   no_external_pretrained_llm:true,recognized_objects_validated:false});
 }catch(e){
  console.error('original_031_capture_failed',e instanceof Error?e.message:'unknown');
  return reply(503,{error:'sensor_or_persistence_failure'});
 }
});
