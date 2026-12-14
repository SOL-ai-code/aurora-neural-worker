// Aurora's ORIGINAL bedroom run; this is not a new AI or second identity.
// Public read-only bridge: no visitor can move objects, forge neural actions, or rewrite memories.
import postgres from 'npm:postgres@3.4.7';
const RUN = 'bd873088-c812-4392-9098-ba608f3a338a';
const url = Deno.env.get('SUPABASE_DB_URL') || '';
const sql = url ? postgres(url, {prepare:false,max:2,connect_timeout:10,idle_timeout:15}) : null;
const cors = {'content-type':'application/json; charset=utf-8','cache-control':'no-store','access-control-allow-origin':'*','access-control-allow-headers':'content-type','access-control-allow-methods':'GET,OPTIONS','referrer-policy':'no-referrer'};
const response = (n:number,body:unknown)=>new Response(JSON.stringify(body),{status:n,headers:cors});
const idOk = (s:string|null)=>!!s && /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i.test(s);
Deno.serve(async (req:Request)=>{
 if(req.method==='OPTIONS') return new Response(null,{status:204,headers:cors});
 if(req.method!=='GET') return response(405,{error:'read_only_world_bridge',detail:'Only GET endpoints are supported; no visitor can mutate Aurora world or impersonate her motor actions.'});
 if(!sql) return response(503,{error:'original_world_database_not_configured'});
 const u=new URL(req.url);
 const action=u.searchParams.get('action')||'health';
 try{
  if(action==='health'){
   const rows=await sql.unsafe('select phase,tick,current_world from aurora_v2.runs where id=$1::uuid',[RUN]);
   return response(200,{ok:rows.length===1,identity:'one-aurora-original-run',world_database:'aurora_v2',room_run_id:RUN,run:rows[0]||null,read_only:true});
  }
  if(action==='state'){
   const [run,room,objects,drawings]=await Promise.all([
    sql.unsafe('select name,phase,tick,current_world from aurora_v2.runs where id=$1::uuid',[RUN]),
    sql.unsafe('select room_name,enabled,geometry,furnishing,ambient,updated_at from aurora_v2.room_environment where run_id=$1::uuid',[RUN]),
    sql.unsafe('select id,kind,world_name,position,physical_state,properties from aurora_v2.world_objects where run_id=$1::uuid and world_name=$2 order by kind,id limit 300',[RUN,'bedroom']),
    sql.unsafe('select id,strokes,created_at from aurora_v2.drawings where run_id=$1::uuid order by created_at desc limit 20',[RUN])
   ]);
   if(run.length!==1||room.length!==1) return response(404,{error:'original_bedroom_not_found'});
   const counts:Record<string,number>={};
   for(const o of objects) counts[o.kind]=(counts[o.kind]||0)+1;
   const displayObjects=objects.map((o:any)=>({
     id:o.id,kind:o.kind,world_name:o.world_name,position:o.position,
     physical_state:{held_by:o.physical_state?.held_by||null,book_open:!!o.physical_state?.book_open,current_page:Number(o.physical_state?.current_page||0)},
     properties:{display_name:o.properties?.display_name||null,title:o.properties?.title||null,color:o.properties?.color||null,shape:o.properties?.shape||null,material:o.properties?.material||null,stackable:o.properties?.stackable===true,readable:o.properties?.readable===true,pages:o.properties?.pages||null}
   }));
   return response(200,{identity:'Aurora',source:'original_aurora_v2_world',room_run_id:RUN,run:run[0],room:room[0],counts,objects:displayObjects,drawings,read_only:true,simulation_running:run[0].phase==='awake'});
  }
  if(action==='books'){
   const books=await sql.unsafe("select o.id,o.properties->>'title' as title,o.properties->>'theme' as theme,coalesce((o.properties->>'pages')::int,0) as page_count,coalesce((o.physical_state->>'book_open')::boolean,false) as book_open,coalesce((o.physical_state->>'current_page')::int,0) as current_page from aurora_v2.world_objects o where o.run_id=$1::uuid and o.world_name='bedroom' and o.kind='book' and coalesce((o.properties->>'readable')::boolean,false) order by title",[RUN]);
   return response(200,{identity:'Aurora',room_run_id:RUN,books,read_only:true,scope:'Existing original picture books, not external books'});
  }
  if(action==='page'){
   const id=u.searchParams.get('book_id'),number=Number(u.searchParams.get('page'));
   if(!idOk(id)||!Number.isSafeInteger(number)||number<1||number>100) return response(422,{error:'invalid_book_or_page'});
   const b=await sql.unsafe('select aurora_v2.get_picture_book_page_v1($1::uuid,$2::uuid,$3::integer) as page',[RUN,id!,number]);
   const page=b[0]?.page;
   return page?.valid===false?response(404,page):response(200,{identity:'Aurora',read_only:true,page});
  }
  return response(404,{error:'unknown_action',valid_actions:['health','state','books','page']});
 }catch(e){console.error('aurora_original_room_read_failed',e instanceof Error?e.message:'unknown');return response(503,{error:'world_read_temporarily_unavailable'});}
});