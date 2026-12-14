
const DB=(Deno.env.get("SUPABASE_URL")||"").replace(/\/$/,"");
const KEY=Deno.env.get("SUPABASE_SERVICE_ROLE_KEY")||"";
const WORKER_URL=(Deno.env.get("AURORA_WORKER_URL")||"https://aurora-neural-worker-production.up.railway.app").replace(/\/$/,"");
const CORS={"access-control-allow-origin":"*","access-control-allow-headers":"content-type,apikey,authorization,x-client-info","access-control-allow-methods":"GET,POST,OPTIONS"};
const respond=(data,status=200)=>new Response(JSON.stringify(data),{status,headers:{...CORS,"content-type":"application/json","cache-control":"no-store"}});
const st=(x,n=1000)=>typeof x==="string"?x.slice(0,n):"";
const HASH=/^[a-f0-9]{64}$/i;
const VISUAL_BASIS="aurora-025c-visual-lessons";
const VISUAL_SHA="d35d79b544727efac54ec1a713a767788a52bf5c67b6be00b82a966ddd35a304";
const visitorId=body=>(st(body.visitor_id||"guest",100).replace(/[^A-Za-z0-9_.-]/g,"").slice(0,80)||"guest");
async function rest(method,table,data,query=""){
 const allow=["aurora_v2_runs","aurora_v2_memories","aurora_v2_observations","aurora_v2_questions","aurora_v2_checkpoints","aurora_v2_chat"];
 if(!allow.includes(table))throw Error("Unknown table");
 const r=await fetch(DB+"/rest/v1/"+table+(query?"?"+query:""),{method,headers:{"apikey":KEY,"authorization":"Bearer "+KEY,"content-type":"application/json","prefer":"return=representation"},body:data===undefined?undefined:JSON.stringify(data),signal:AbortSignal.timeout(14000)});
 if(!r.ok)throw Error("Database error "+r.status);
 return await r.json();
}
async function worker(path,data){
 const r=await fetch(WORKER_URL+"/api/"+path,{method:"POST",headers:{"content-type":"application/json"},body:JSON.stringify(data||{}),signal:AbortSignal.timeout(40000)});
 if(!r.ok)throw Error("Neural worker "+r.status);
 return await r.json();
}
async function live(){
 try {const r=await fetch(WORKER_URL+"/api/health",{signal:AbortSignal.timeout(4000)});return r.ok?await r.json():null;}catch{return null;}
}
async function latestMemory(){
 const runs=await rest("GET","aurora_v2_runs",undefined,"agent_id=eq.aurora&select=run_id,seed,created_at&order=created_at.desc&limit=10");
 for(const run of runs){
   const mem=await rest("GET","aurora_v2_memories",undefined,"run_id=eq."+encodeURIComponent(run.run_id)+"&memory_type=eq.visual_latent&select=latent_b64,shape,codec&limit=1");
   if(mem.length)return {run,memory:mem[0]};
 }
 return null;
}
async function latestVisualMemory(visitor){
 // The visitor identifier is a public conversation grouping value, not auth.
 // Never substitute a legacy 017 latent when looking for a 025-C image.
 const query="agent_id=eq.aurora&experiment=eq.025&metadata->>visitor_id=eq."+
   encodeURIComponent(visitor)+"&select=run_id,created_at&order=created_at.desc&limit=3";
 const runs=await rest("GET","aurora_v2_runs",undefined,query);
 for(const run of runs){
   const found=await rest("GET","aurora_v2_memories",undefined,
     "run_id=eq."+encodeURIComponent(run.run_id)+
     "&memory_type=eq.visual_latent_025c&select=latent_b64,shape,codec&limit=1");
   if(found.length){
     const memory={...found[0],basis:VISUAL_BASIS};
     if(memory.codec==="float16" && JSON.stringify(memory.shape)==="[16,96]" &&
         typeof memory.latent_b64==="string" && memory.latent_b64.length===4096)
       return {run,memory};
   }
 }

 // Shared original-room experiences are part of the same Aurora, not another visitor identity.
 const shared=await rest("GET","aurora_v2_runs",undefined,
    "agent_id=eq.aurora&experiment=eq.025&source_model=eq.aurora-025c-original-world&select=run_id,created_at&order=created_at.desc&limit=3");
 for(const run of shared){
   const found=await rest("GET","aurora_v2_memories",undefined,
       "run_id=eq."+encodeURIComponent(run.run_id)+
       "&memory_type=eq.visual_latent_025c&select=latent_b64,shape,codec&limit=1");
   if(found.length && found[0]?.codec==="float16" &&
      JSON.stringify(found[0].shape)==="[16,96]" &&
      typeof found[0].latent_b64==="string" && found[0].latent_b64.length===4096)
      return {run,memory:{...found[0],basis:VISUAL_BASIS}};
 }
 return null;
}
async function observeImage(body){
 const visitor=visitorId(body);
 const message=st(body.message||body.question,350).trim();
 const image=st(body.image_b64,2_750_100);
 if(!message)return respond({error:"Question required with the image"},400);
 if(!image||image.length>2_750_000)return respond({error:"Encoded image must be no larger than 2 MB"},413);
 let w;
 try {w=await worker("visual/observe",{image_b64:image,question:message});}
 catch{return respond({error:"Aurora's visual learner is unavailable; nothing was stored."},503);}
 const m=w?.mental_image;
 if(w?.checkpoint_sha256!==VISUAL_SHA||m?.basis!==VISUAL_BASIS||
   m?.codec!=="float16"||JSON.stringify(m?.shape)!=="[16,96]"||
   typeof m?.latent_b64!=="string"||m.latent_b64.length!==4096){
    return respond({error:"Visual checkpoint or encoded memory did not validate"},502);
 }
 const run_id=crypto.randomUUID();
 await rest("POST","aurora_v2_runs",{
   run_id,agent_id:"aurora",seed:0,experiment:"025",
   source_model:"aurora-025c-native-visual",
   metadata:{visitor_id:visitor,visual_basis:VISUAL_BASIS,
             checkpoint_sha256:VISUAL_SHA,observation:"user-supplied-illustration"}});
 await rest("POST","aurora_v2_memories",{
   run_id,agent_id:"aurora",episode_index:0,
   memory_type:"visual_latent_025c",
   latent_b64:m.latent_b64,shape:[16,96],codec:"float16"});
 const answer=st(w.answer,1000)||"I could not describe that image.";
 await rest("POST","aurora_v2_chat",{role:"user",body:"[image] "+message,visitor_id:visitor});
 await rest("POST","aurora_v2_chat",{role:"aurora",body:answer,visitor_id:visitor});
 await rest("POST","aurora_v2_questions",{run_id,asked:message,answered:answer,supported:w?.supported===true});
 return respond({answer,source:w.model||"aurora-025c",
   model_connected:true,supported:w?.supported===true,
   visual_basis:VISUAL_BASIS,checkpoint_sha256:VISUAL_SHA,
   run_id,image_stored:false,mental_image_saved:true,
   visual_lesson_scope:"colored illustrated objects, counting, positions and actions"});
}

async function observeOriginalWorld(body){
 const id=st(body.world_object_id,60);
 if(!/^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$/i.test(id))
   return respond({error:"Valid original-world object ID required"},422);
 const question=st(body.message||body.question,350).trim();
 if(!question)return respond({error:"World question required"},400);
 const visitor=visitorId(body);
 let w;
 try{w=await worker("world/observe",{object_id:id,question});}
 catch{return respond({error:"Aurora cannot currently perceive that saved room object"},503);}
 if(w?.supported!==true)return respond({answer:st(w?.answer,500),supported:false,model:w?.model||"aurora-025c",world_object_id:id});
 const m=w.mental_image;
 const sourceRun="bd873088-c812-4392-9098-ba608f3a338a";
 if(w.original_world_run_id!==sourceRun||w.original_world_object_id!==id||
    w.observation_provenance!=="server-rendered_saved_original_room_object"||
    w.not_an_aurora_motor_action!==true||
    w.checkpoint_sha256!==VISUAL_SHA||m?.basis!==VISUAL_BASIS||
    m?.codec!=="float16"||JSON.stringify(m?.shape)!=="[16,96]"||
    typeof m?.latent_b64!=="string"||m.latent_b64.length!==4096)
   return respond({error:"Neural world memory identity or provenance validation failed"},502);
 const run_id=crypto.randomUUID();
 await rest("POST","aurora_v2_runs",{run_id,agent_id:"aurora",seed:0,
   experiment:"025",source_model:"aurora-025c-original-world",
   metadata:{visitor_id:visitor,original_world_run_id:sourceRun,
     original_world_object_id:id,visual_basis:VISUAL_BASIS,
     checkpoint_sha256:VISUAL_SHA,
     observation:"teacher_triggered_visual_input_from_original_aurora_bedroom",
     not_motor_action:true}});
 await rest("POST","aurora_v2_memories",{run_id,agent_id:"aurora",episode_index:0,
   memory_type:"visual_latent_025c",latent_b64:m.latent_b64,shape:[16,96],codec:"float16"});
 const answer=st(w.answer,1000)||"The visual model did not provide a response.";
 await rest("POST","aurora_v2_chat",{role:"user",body:"[original bedroom object] "+question,visitor_id:visitor});
 await rest("POST","aurora_v2_chat",{role:"aurora",body:answer,visitor_id:visitor});
 await rest("POST","aurora_v2_questions",{run_id,asked:question,answered:answer,supported:true});
 return respond({answer,model:"aurora-025c-original-world",supported:true,
    original_world_run_id:sourceRun,original_world_object_id:id,
    mental_image_saved:true,visual_basis:VISUAL_BASIS,
    observation_provenance:"teacher_triggered_real_saved_room_object",
    autonomous_motor_action:false,run_id});
}

async function makeExperience(){
 const x=await worker("experience",{});
 if(!Number.isInteger(x.seed)||x.seed<0||x.seed>2147483647||!HASH.test(st(x.sha256,100)))throw Error("Invalid worker experience metadata");
 if(!x.encoded||x.encoded.codec!=="float16"||JSON.stringify(x.encoded.shape)!=="[16,96]"||typeof x.encoded.latent_b64!=="string"||x.encoded.latent_b64.length!==4096||!/^[A-Za-z0-9+/=]+$/.test(x.encoded.latent_b64))throw Error("Invalid model memory payload");
 if(!Array.isArray(x.summaries)||x.summaries.length!==16)throw Error("Invalid observation count");
 const id=crypto.randomUUID();
 await rest("POST","aurora_v2_runs",{run_id:id,agent_id:"aurora",seed:x.seed,experiment:"017",source_model:"exp017-visual-qa-continued",metadata:{model_sha256:x.sha256,mode:"visual-prediction-plus-supervised-qa"}});
 await rest("POST","aurora_v2_memories",{run_id:id,agent_id:"aurora",episode_index:0,memory_type:"visual_latent",latent_b64:x.encoded.latent_b64,codec:"float16",shape:[16,96]});
 await rest("POST","aurora_v2_observations",x.summaries.map((s,i)=>({run_id:id,step:i,event_summary:st(s,500)})));
 await rest("POST","aurora_v2_checkpoints",{run_id:id,sha256:x.sha256,model_label:"exp017-visual-qa-continued"});
 return {run_id:id,seed:x.seed,steps:x.steps,memory_bytes:x.memory_bytes,message:"Synthetic visual experience stored in Aurora Supabase history.",memory:x.encoded};
}
Deno.serve(async request=>{
 if(request.method==="OPTIONS")return new Response("",{headers:CORS});
 if(!DB||!KEY)return respond({error:"Database not configured"},503);
 try{
  const action=new URL(request.url).searchParams.get("action")||"status";
  if(request.method==="GET"){
   if(action==="status"){
     const [runs,w]=await Promise.all([rest("GET","aurora_v2_runs",undefined,"select=run_id,created_at&order=created_at.desc&limit=1"),live()]);
     return respond({connected:true,model_worker_connected:w?.model_loaded===true,model:w?.model||null,mode:w?.model_loaded?((w.model||"Aurora")+" neural visual-language model active"):"Neural worker unavailable",language_checkpoint_sha256:w?.language_checkpoint_sha256||null,dialogue_model_connected:w?.dialogue_model_loaded===true,dialogue_model:w?.dialogue_model||null,dialogue_checkpoint_sha256:w?.dialogue_checkpoint_sha256||null,
       visual_model_connected:w?.vision_025c_loaded===true,
       visual_model:w?.vision_025c_loaded?"aurora-025c-visual-lessons":null,
       visual_checkpoint_sha256:w?.vision_025c_sha256||null,
       visual_memory_basis:VISUAL_BASIS,visual_memory_mixing_allowed:false,
       latest_experiment:runs[0]||null});
   }
   if(action==="messages"){
     const m=await rest("GET","aurora_v2_chat",undefined,"select=id,role,body,visitor_id,created_at&order=id.desc&limit=60");
     return respond({messages:m.reverse()});
   }
   if(action==="experiments"){
     const r=await rest("GET","aurora_v2_runs",undefined,"select=run_id,created_at,experiment,source_model,seed&order=created_at.desc&limit=15");
     return respond({runs:r});
   }
   return respond({error:"Unknown endpoint"},404);
  }
  if(request.method!=="POST")return respond({error:"Method not allowed"},405);
  const text=await request.text();
  if(text.length>3_000_000)return respond({error:"Payload too large"},413);
  let body;try{body=JSON.parse(text)}catch{return respond({error:"Invalid JSON"},400)}
  if(!body||typeof body!=="object"||Array.isArray(body))return respond({error:"Invalid input"},400);
  if(action==="worker-data")return respond({error:"Retired endpoint"},410);
  if(action==="world-observe")return await observeOriginalWorld(body);
  if(action==="experiment"){
    const result=await makeExperience();
    const {memory,...publicResult}=result;
    return respond(publicResult);
  }
  if(action==="observe" || (action==="chat" && typeof body.image_b64==="string")){
    return await observeImage(body);
  }
  if(action==="chat"){
    const message=st(body.message,1500).trim();
    if(!message)return respond({error:"Message required"},400);
    // Aurora remains a public conversation. This visitor ID is a conversation
    // grouping value, not an authentication claim or proof of identity.
    const visitor=visitorId(body);
    const previous=await rest("GET","aurora_v2_chat",undefined,
      "visitor_id=eq."+encodeURIComponent(visitor)+"&select=role,body&order=id.desc&limit=8");
    const context=previous.reverse().filter(t=>t.role==="user"||t.role==="aurora")
      .map(t=>({role:t.role,body:st(t.body,500)}));
    await rest("POST","aurora_v2_chat",{role:"user",body:message,visitor_id:visitor});
    let x=await latestMemory();
    if(!x){const created=await makeExperience();x={run:{run_id:created.run_id},memory:created.memory};}
    // Explicit visual questions and natural references to a recent image
    // retrieve visitor-scoped 025-C imagery. Ordinary dialogue remains 022.
    const visual=await latestVisualMemory(visitor);
    const aboutVisual=/\b(color|colou?r|objects?|holding|look(?:ing)?|picture|image|scene|how many|count|left|right|on top|under)\b/i.test(message);
    const focus=body.visual_focus===true||
        (body.visual_focus!==false && visual!==null && aboutVisual);
    let w,answer,source;
    try{
      w=await worker("chat",{question:message,memory:x.memory,context,
        visual_focus:focus,visual_memory:focus?(visual?.memory||null):null});
      answer=st(w.answer,2000)||"The neural model returned an empty response.";
      source=st(w.model,80)||"research_neural_model";
    }catch{
      answer="I received your message, but my experimental neural model could not answer right now.";
      source="worker_unavailable";
    }
    await rest("POST","aurora_v2_chat",{role:"aurora",body:answer,visitor_id:visitor});
    await rest("POST","aurora_v2_questions",{run_id:x.run.run_id,asked:message,answered:answer,supported:w?.supported===true});
    return respond({answer,source,model_connected:!!w,
      supported:w?.supported===true,model:w?.model||null,
      context_turns:context.length,visual_focus:focus,
      visual_memory_basis:focus?VISUAL_BASIS:null});
  }
  if(action==="frame"){
    const frame=st(body.frame,145000);
    if(!frame||frame.length>144000)return respond({error:"Invalid frame"},413);
    const w=await worker("frame",{question:st(body.question,500)});
    return respond({received:true,analyzed:w?.analyzed===true,answer:w?.answer||"Camera frame received but not understood by the model."});
  }
  return respond({error:"Unknown action"},404);
 }catch(e){
   console.error("aurora_bridge_error",e instanceof Error?e.message:"unknown");
   return respond({error:st(String(e),240)},500);
 }
});
