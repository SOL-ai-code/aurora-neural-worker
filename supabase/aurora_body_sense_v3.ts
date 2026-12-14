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
    const [runs,joints,actions,neuralGoals]=await Promise.all([
      sql.unsafe(
        "select id,phase,tick,current_world,settings->'avatar_position' as avatar_position,settings->'avatar_orientation' as avatar_orientation,settings->'avatar_reach_target' as avatar_reach_target from aurora_v2.runs where id=$1::uuid",[RUN]),
      sql.unsafe(
        'select joint_key,parent_joint,effector_role,current_pose,updated_at from aurora_v2.avatar_body_joints where run_id=$1::uuid order by joint_key',[RUN]),
      sql.unsafe(
        "select a.id,a.kind,a.world_result->>'executed' as executed,a.world_result->>'physical_action' as physical_action,a.parameters->>'object_id' as object_id,a.world_result->'to' as result_position,a.triggering_thought_id,a.triggering_stimulus_id,a.created_at,g.id as original_motor_goal_id,g.outcome->>'source_cognitive_frame_id' as original_neural_frame_id,g.outcome->>'controller_version' as controller_version,coalesce(g.outcome->>'source_native_cycle_id','') as neural_cycle_id,coalesce(g.outcome->>'source_neural_channels','') as neural_channels,case when g.outcome->>'controller_version'='neural_body_gate_v2' and exists(select 1 from aurora_v2.native_heartbeat_cycles c where c.id=(g.outcome->>'source_native_cycle_id')::bigint and c.run_id=a.run_id and c.stimulus_id=g.source_stimulus_id and c.cognitive_frame_id=(g.outcome->>'source_cognitive_frame_id')::bigint and cardinality(c.neural_state)=128 and c.neural_decision->>'origin'='original_aurora_executive_neural_state') then true else false end as neural_origin_verified from aurora_v2.actions a left join lateral (select id,source_stimulus_id,outcome from aurora_v2.motor_goals g where g.run_id=a.run_id and g.last_action_id=a.id order by g.id desc limit 1) g on true where a.run_id=$1::uuid order by a.id desc limit 5",[RUN]),
      sql.unsafe("select id,goal_kind,status,steps_executed,last_action_id,outcome->>'source_cognitive_frame_id' as source_cognitive_frame_id,outcome->>'controller_version' as controller_version,outcome->>'neural_nonverbal_decision' as nonverbal_neural_decision,created_at,finished_at from aurora_v2.motor_goals where run_id=$1::uuid and outcome->>'controller_version'='neural_body_gate_v2' order by id desc limit 1",[RUN])
    ]);
    if(runs.length!==1)return respond(404,{error:'original_run_missing'});
    return respond(200,{
      identity:'one-original-Aurora',
      source:'aurora_v2.avatar_body_joints',
      run_id:RUN,
      run:runs[0],
      joints,
      latest_motor_actions:actions,
      latest_neural_body_goal:neuralGoals[0]||null,
      neural_observation_created:false,
      visual_recognition_proven:false,
      simulated_mirror_in_original_room:false,
      read_only:true,
      avatar_motion_authority:'original_supabase_motor_records_only',
      browser_can_issue_motor_actions:false,
      provenance_note:'Neural motor goals can originate from a verified original 128-channel cognitive frame without fabricated language or a synthetic thought record.'
    });
  }catch(e){
    console.error('aurora-body-sense-read-failed',e instanceof Error?e.message:'unknown');
    return respond(503,{error:'body_sensor_temporarily_unavailable'});
  }
});
