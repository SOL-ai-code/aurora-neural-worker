/* Experiment 034: Original Aurora neurally selected head-eye observations.
 * Only RGB pixels enter the future visual learner. The motor object's ID,
 * camera projection and DB metadata are evaluation-only, not a target label.
 */
import postgres from 'npm:postgres@3.4.7';
const RUN='bd873088-c812-4392-9098-ba608f3a338a';
const SENSOR='https://aurora-original-eye-sensor-031-production.up.railway.app/api/visual034/capture';
const sql=Deno.env.get('SUPABASE_DB_URL')
  ?postgres(Deno.env.get('SUPABASE_DB_URL')!,{prepare:false,max:2,connect_timeout:10,idle_timeout:12}):null;
const respond=(status:number,data:unknown)=>new Response(JSON.stringify(data),{status,
 headers:{'content-type':'application/json','cache-control':'no-store','x-content-type-options':'nosniff'}});
async function digest(input:Uint8Array){
 const bytes=new Uint8Array(await crypto.subtle.digest('SHA-256',input));
 return Array.from(bytes,b=>b.toString(16).padStart(2,'0')).join('');
}
function decode(v:string,limit:number){
 if(typeof v!=='string'||v.length>Math.ceil(limit*4/3)+8||
   !/^[a-zA-Z0-9+/]+={0,2}$/.test(v))throw Error('invalid_image_base64');
 const bytes=Uint8Array.from(atob(v),x=>x.charCodeAt(0));
 if(bytes.length>limit)throw Error('image_too_large');
 return bytes;
}
function intId(v:unknown):number{
 const n=Number(v);
 if(!Number.isSafeInteger(n)||n<1)throw Error('invalid_original_motor_id');
 return n;
}
Deno.serve(async(req:Request)=>{
 if(!sql)return respond(503,{status:'sensor_db_unavailable'});
 const path=new URL(req.url).pathname;
 if(req.method==='GET'&&path.endsWith('/status')){
  try{
   const rows=await sql.unsafe(
     'select count(*)::int as n,max(captured_at) as last from aurora_v2.visual_attention_events_034 where run_id=$1::uuid',[RUN]);
   return respond(200,{experiment:34,run_id:RUN,matched_original_motor_eye_events:rows[0]?.n||0,
     last_original_event_at:rows[0]?.last||null,
     original_brain_modified:false,visual_recognition_proven:false});
  }catch{return respond(503,{status:'sensor_db_unavailable'});}
 }
 if(req.method!=='POST'||!path.endsWith('/capture'))
    return respond(405,{error:'use_post_capture_or_get_status'});
 try{
   const last=await sql.unsafe(
     'select captured_at from aurora_v2.visual_attention_events_034 where run_id=$1::uuid order by captured_at desc limit 1',[RUN]);
   if(last.length&&Date.now()-new Date(last[0].captured_at).getTime()<8*60*1000){
     return respond(200,{status:'event_capture_rate_limited',new_memory_created:false});
   }
   // Public callers cannot submit a goal, image, name or pose. Fixed sensor
   // confirms source action and body pose before and after rendered capture.
   const abort=new AbortController(),timer=setTimeout(()=>abort.abort(),108000);
   let response:Response;
   try{response=await fetch(SENSOR,{cache:'no-store',signal:abort.signal});}
   finally{clearTimeout(timer);}
   if(!response.ok)return respond(503,{status:'eye_capture_rejected',sensor_http:response.status});
   const v=await response.json();
   if(v.status==='no_fresh_verified_original_neural_turn')
     return respond(200,{status:'no_fresh_neural_orientation',new_memory_created:false});
   if(v.status!=='verified_original_neural_turn_eye_observed'||
      v.run_id!==RUN||v.source!=='actual_original_threejs_head_eye_camera'||
      v.visual_basis!=='aurora-031-original-rgb-eye-provisional-v1'||
      v.frame_width!==320||v.frame_height!==240||
      v.neural_provenance_verified!==true||
      v.same_original_motor_action_before_after!==true||
      v.capture_intervened_on_motor!==false||
      v.actual_object_recognition_demonstrated!==false||
      v.body_actions_requested!==0||v.room_or_motor_state_modified!==false||
      v.neural_model_trained_on_this_frame!==false||
      v.autobiographical_memory_promoted!==false)
      return respond(422,{status:'neural_and_visual_provenance_invalid'});
   const actionId=intId(v.motor_action_id),
     goalId=intId(v.original_motor_goal_id),
     cycleId=intId(v.original_neural_cycle_id),
     frameId=intId(v.original_neural_frame_id);
   if(!/^[a-f0-9]{64}$/.test(v.rgb_jpeg_sha256)||
      !/^[a-f0-9]{64}$/.test(v.scene_state_digest)||
      !/^[a-f0-9]{16}$/.test(v.rgb_perceptual_hash_64)||
      !/^[a-f0-9-]{36}$/.test(v.eval_only_motor_target_id)||
      v.rgb48_patch_basis!=='rgb48_patches_4x4_untrained_v1'||
      !Array.isArray(v.rgb48_patch_rgb)||v.rgb48_patch_rgb.length!==48||
      v.rgb48_patch_rgb.some((x:unknown)=>typeof x!=='number'||!Number.isFinite(x)||x<0||x>1))
     return respond(422,{status:'original_eye_invalid'});
   const probe=v.original_neural_motor_target_probe;
   if(!probe||probe.source!=='same_original_aurora_head_eye_camera'||
     probe.source_object_id_for_evaluation_only!==v.eval_only_motor_target_id||
     probe.viewer_or_body_motor_commands!==0||
     typeof probe.point_in_camera_frustum!=='boolean'||
     probe.model_recognized_object!==false||
     probe.occlusion_tested!==true||
     typeof probe.unobstructed_target_center!=='boolean'||
     !Number.isFinite(probe.viewing_angle_deg))
     return respond(422,{status:'evaluation_probe_not_trustworthy'});
   const raw=decode(v.rgb_jpeg_b64,240000);
   if(raw.length<1000||raw[0]!==255||raw[1]!==216||await digest(raw)!==v.rgb_jpeg_sha256)
     return respond(422,{status:'original_rgb_integrity_failed'});
   const mini=decode(v.rgb48_png_b64,50000);
   if(mini.length<100||mini[0]!==137||mini[1]!==80||mini[2]!==78||mini[3]!==71)
     return respond(422,{status:'compact_original_rgb_integrity_failed'});
   if(!v.eye_pose||!Number.isFinite(v.eye_pose.x)||!Number.isFinite(v.eye_pose.z)||
      !Number.isFinite(v.eye_pose.yaw))return respond(422,{status:'bad_actual_eye_pose'});
   const captureTime=Date.parse(v.captured_at),actionTime=Date.parse(v.original_motor_action_created_at);
   if(!Number.isFinite(captureTime)||!Number.isFinite(actionTime)||
     Math.abs(Date.now()-captureTime)>130000||captureTime<actionTime||
     captureTime-actionTime>960000)return respond(422,{status:'eye_misaligned_with_neural_time'});
   const patchArray='{'+v.rgb48_patch_rgb.map((x:number)=>x.toFixed(6)).join(',')+'}';
   const command="with verified as (\n select a.id action_id,a.created_at action_at,g.id goal_id,c.id cycle_id,\n   c.cognitive_frame_id frame_id,(a.parameters->>'object_id')::uuid target_id\n from aurora_v2.actions a\n join aurora_v2.motor_goals g\n   on g.last_action_id=a.id and g.run_id=a.run_id and g.id=$3::bigint\n join aurora_v2.native_heartbeat_cycles c\n   on c.id=$4::bigint and c.run_id=a.run_id\n   and c.stimulus_id=g.source_stimulus_id\n   and c.cognitive_frame_id=$5::bigint\n join aurora_v2.cognitive_frames f\n   on f.id=c.cognitive_frame_id and f.run_id=a.run_id\n join aurora_v2.world_objects o\n   on o.id=$6::uuid and o.run_id=a.run_id and o.world_name='bedroom'\n where a.id=$2::bigint and a.run_id=$1::uuid\n   and a.kind='orient_to' and a.world_result->>'executed'='true'\n   and g.goal_kind='orient_to' and g.status='completed'\n   and g.outcome->>'controller_version'='neural_body_gate_v2'\n   and g.outcome->>'source_cognitive_frame_id'=$5::text\n   and g.outcome->>'source_native_cycle_id'=$4::text\n   and c.neural_decision->>'origin'='original_aurora_executive_neural_state'\n   and cardinality(c.neural_state)=128\n   and a.parameters->>'object_id'=$6::text\n   and a.created_at<=$7::timestamptz\n   and a.created_at>=$7::timestamptz-interval '16 minutes'\n   and not exists(select 1 from aurora_v2.visual_attention_events_034 existing\n     where existing.run_id=a.run_id and existing.source_action_id=a.id)\n ), image as (\n  insert into aurora_v2.visual_observations_031\n   (run_id,basis,captured_at,source,eye_pose,scene_sha256,rgb_jpeg_sha256,\n    rgb48_png_base64,block_count,image_phash_64,rgb320_jpeg_base64)\n  select $1::uuid,'aurora-031-original-rgb-eye-provisional-v1',\n    $7::timestamptz,'actual_original_threejs_head_eye_camera',\n    ($8::jsonb#>>'{}')::jsonb,$9::text,$10::text,$11::text,$12::int,$13::char(16),$14::text\n  from verified\n  on conflict(run_id,rgb_jpeg_sha256) do nothing\n  returning id,captured_at,rgb_jpeg_sha256\n ), visual_code as (\n  insert into aurora_v2.visual_features_032\n    (observation_id,run_id,basis,patch_rgb)\n  select image.id,$1::uuid,'rgb48_patches_4x4_untrained_v1',$15::real[]\n  from image returning observation_id\n ), association as (\n  insert into aurora_v2.visual_attention_events_034\n   (run_id,source_action_id,motor_goal_id,neural_cycle_id,neural_frame_id,\n    original_eye_observation_id,eval_only_target_object_id,captured_at,\n    motor_action_at,optical_probe,eye_frame_sha256,has_target_in_frustum,target_center_unobstructed)\n  select $1::uuid,verified.action_id,verified.goal_id,verified.cycle_id,\n    verified.frame_id,image.id,verified.target_id,image.captured_at,\n    verified.action_at,($16::jsonb#>>'{}')::jsonb,image.rgb_jpeg_sha256,$17::boolean,$18::boolean\n  from verified join image on true\n  join visual_code on visual_code.observation_id=image.id\n  where not exists (\n    select 1 from aurora_v2.visual_attention_events_034 older\n    where older.run_id=$1::uuid and older.source_action_id=verified.action_id\n  )\n  on conflict(run_id,source_action_id) do nothing\n  returning id,original_eye_observation_id,has_target_in_frustum,target_center_unobstructed\n ) select * from association";

   const rows=await sql.unsafe(command,[RUN,actionId,goalId,cycleId,frameId,
     v.eval_only_motor_target_id,v.captured_at,JSON.stringify(v.eye_pose),
     v.scene_state_digest,v.rgb_jpeg_sha256,v.rgb48_png_b64,v.block_count,
     v.rgb_perceptual_hash_64,v.rgb_jpeg_b64,patchArray,JSON.stringify(probe),
     probe.point_in_camera_frustum,probe.unobstructed_target_center]);
   if(!rows.length)return respond(200,{status:'action_frame_duplicate_or_provenance_not_match',
      saved:false,original_brain_modified:false});
   // Visual association searches only previous original RGB eye patches.
   // The evaluation-only motor object UUID is NOT part of the image code.
   let retrieval:any=null;
   try{
     const linked=await sql.unsafe(
       'select aurora_v2.link_original_eye_nearest_034($1::bigint,false) as sensory_link',
       [rows[0].original_eye_observation_id]);
     retrieval=linked[0]?.sensory_link||null;
   }catch{
     console.error('aurora034_pixel_recall_index_failed');
   }
   return respond(200,{status:'original_neural_turn_eye_linked',
      attention_event_id:String(rows[0].id),
      eye_observation_id:String(rows[0].original_eye_observation_id),
      original_motor_action_id:actionId,
      target_center_in_eye_frustum:rows[0].has_target_in_frustum,
      target_center_unobstructed:rows[0].target_center_unobstructed,
      prior_eye_memory_id:retrieval?.nearest_prior_observation_id??null,
      visual_patch_distance:retrieval?.euclidean_rgb_patch_distance??null,
      learned_semantic_object_identity:false,
      occlusion_tested:probe.occlusion_tested===true,neural_object_recognition_proven:false,
      visual_model_promoted:false,original_memory_modified:false,
      motor_decisions_modified:false});
 }catch(e){
   console.error('aurora034_failed',e instanceof Error?e.message:'unknown');
   return respond(503,{status:'original_neural_eye_link_rejected'});
 }
});
