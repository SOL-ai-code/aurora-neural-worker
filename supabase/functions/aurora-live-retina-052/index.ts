import postgres from 'npm:postgres@3.4.7';
// 052: one original Aurora's authentically rendered short-term retinal
// sensory field. No motor commands. No scene-object metadata or labels.
// The ONLY allowed source of frames is the fixed original Railway eye sensor;
// the caller cannot submit RGB or choose a second run.
const RUN='bd873088-c812-4392-9098-ba608f3a338a';
const SENSOR='https://aurora-original-eye-sensor-031-production.up.railway.app/api/retina051/frames?limit=1';
const db=Deno.env.get('SUPABASE_DB_URL')||'';
const sql=db?postgres(db,{prepare:false,max:2,connect_timeout:9,idle_timeout:12}):null;
function reply(status:number,data:unknown){
 return new Response(JSON.stringify(data),{status,headers:{
  'content-type':'application/json; charset=utf-8',
  'cache-control':'no-store','referrer-policy':'no-referrer',
  'x-content-type-options':'nosniff'
 }});
}
function validPose(p:any):boolean{
 return p&&typeof p==='object'&&!Array.isArray(p)
   &&[p.eye_x,p.eye_y,p.eye_z].every(v=>typeof v==='number'&&Number.isFinite(v))
   &&Array.isArray(p.quaternion)&&p.quaternion.length===4
   &&p.quaternion.every((v:any)=>typeof v==='number'&&Number.isFinite(v));
}
Deno.serve(async req=>{
 const path=new URL(req.url).pathname;
 if(!sql)return reply(503,{error:'original_retina_storage_unavailable'});
 if(req.method==='GET'&&path.endsWith('/status')){
  try{
   const rows=await sql.unsafe(
    "select capture_at,ingested_at,source_seq,visual_change_mad,last_status,sensory_version,cardinality(input128) dimensions from aurora_v2.live_retina_052 where run_id=$1::uuid",
    [RUN]);
   const v=rows[0]||null;
   const ageMs=v?Date.now()-new Date(v.capture_at).getTime():null;
   return reply(200,{one_original_aurora:true,run_id:RUN,
    frame_received:!!v,frame_age_ms:ageMs,signal_dimensions:v?.dimensions||null,
    last_original_retina_seq:v?.source_seq||null,
    motion_visual_change:v?.visual_change_mad??null,
    last_capture:v?.capture_at||null,
    brain_receives_retina:false,retina_source_only_no_object_labels:true,
    retina_state:v?.last_status||'no_frames'});
  }catch(error){
   console.error('aurora052_retina_status',error instanceof Error?error.message:'unknown');
   return reply(503,{error:'retinal_status_unavailable'});
  }
 }
 if(req.method!=='POST'||!path.endsWith('/pull'))
  return reply(405,{error:'get_status_or_post_pull'});
 const abort=new AbortController();
 const timeout=setTimeout(()=>abort.abort(),10000);
 try{
  const sensor=await fetch(SENSOR,{signal:abort.signal,headers:{'Accept':'application/json'}});
  if(!sensor.ok)throw Error('Original eye sensor returned HTTP '+sensor.status);
  const result=await sensor.json();
  const frames=Array.isArray(result.frames)?result.frames:[];
  const f=frames.at(-1);
  if(result.original_run!==RUN||result.source!=='actual_original_avatar_eye_render'
      ||result.brain_receiving_retina!==false||!f||
      f.source!=='actual_original_avatar_eye_render'||
      f.no_object_labels!==true||f.no_motor_commands!==true||
      !Array.isArray(f.retina_shape)||
      f.retina_shape.join(',')!=='12,16,3'||
      !Array.isArray(f.rgb)||f.rgb.length!==576||
      f.rgb.some((v:unknown)=>!Number.isInteger(v)||Number(v)<0||Number(v)>255)||
      !validPose(f.pose)||!Number.isInteger(f.seq)||f.seq<1)
   return reply(409,{error:'unverified_original_retina_source'});
  const t=new Date(f.at).getTime();
  const delay=Date.now()-t;
  if(!Number.isFinite(t)||delay< -3000 || delay>8000)
   return reply(200,{status:'stale_original_retinal_exposure',age_ms:delay});
  const saved=await sql.unsafe(
    "select aurora_v2.ingest_verified_retina_052($1::uuid,$2::bigint,$3::timestamptz,$4::smallint[],$5::jsonb) result",
    [RUN,f.seq,f.at,f.rgb,JSON.stringify(f.pose)]);
  return reply(200,{...saved[0]?.result,source_age_ms:delay,
    input_source:'actual_3d_avatar_head_eye_pixels',
    label_oracle_used:false,neural_motor_authority_unchanged:true});
 }catch(error){
  console.error('aurora052_retinal_pull',error instanceof Error?error.message:'unknown');
  return reply(503,{error:'authentic_original_retina_not_available'});
 }finally{clearTimeout(timeout);}
});
