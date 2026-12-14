import postgres from 'npm:postgres@3.4.7';

const RUN='bd873088-c812-4392-9098-ba608f3a338a';
const db=Deno.env.get('SUPABASE_DB_URL')||'';
const sql=db?postgres(db,{prepare:false,max:2,connect_timeout:10,idle_timeout:10}):null;
const H={'content-type':'application/json; charset=utf-8','cache-control':'no-store',
  'access-control-allow-origin':'*','access-control-allow-methods':'GET,OPTIONS',
  'referrer-policy':'no-referrer'};
const respond=(status:number,payload:unknown)=>new Response(JSON.stringify(payload),{status,headers:H});

Deno.serve(async (req:Request)=>{
  if(req.method==='OPTIONS')return new Response(null,{status:204,headers:H});
  if(req.method!=='GET')return respond(405,{error:'read_only'});
  if(!sql)return respond(503,{error:'body_sensor_database_unavailable'});
  try{
    const [runs,joints,actions]=await Promise.all([
      sql.unsafe(
        "select id,phase,tick,current_world,settings->'avatar_position' as avatar_position,settings->'avatar_orientation' as avatar_orientation,settings->'avatar_reach_target' as avatar_reach_target from aurora_v2.runs where id=$1::uuid",[RUN]),
      sql.unsafe(
        'select joint_key,parent_joint,effector_role,current_pose,updated_at from aurora_v2.avatar_body_joints where run_id=$1::uuid order by joint_key',[RUN]),
      sql.unsafe(
        "select id,kind,world_result->>'executed' as executed,world_result->>'physical_action' as physical_action,parameters->>'object_id' as object_id,world_result->'to' as result_position,triggering_thought_id,triggering_stimulus_id,created_at from aurora_v2.actions where run_id=$1::uuid order by id desc limit 5",[RUN])
    ]);
    if(runs.length!==1)return respond(404,{error:'original_run_missing'});
    return respond(200,{
      identity:'one-original-Aurora',
      source:'aurora_v2.avatar_body_joints',
      run_id:RUN,
      run:runs[0],
      joints,
      latest_motor_actions:actions,
      neural_observation_created:false,
      visual_recognition_proven:false,
      simulated_mirror_in_original_room:false,
      read_only:true,
      avatar_motion_authority:'original_supabase_motor_records_only',
      browser_can_issue_motor_actions:false,
      provenance_note:'Only actions linked to originating thoughts can be described as thought-originated.'
    });
  }catch(e){
    console.error('aurora-body-sense-read-failed',e instanceof Error?e.message:'unknown');
    return respond(503,{error:'body_sensor_temporarily_unavailable'});
  }
});
