// End-to-end mocked Supabase test for one Aurora, old and new memory streams.
// No real database writes. Deploy separately only after these pass.
import assert from "node:assert/strict";
import { readFileSync, copyFileSync } from "node:fs";
import { pathToFileURL } from "node:url";

const SHA="d35d79b544727efac54ec1a713a767788a52bf5c67b6be00b82a966ddd35a304";
let handle;
globalThis.Deno={env:{get:k=>k==="SUPABASE_URL"?"https://example.supabase.co":
                     k==="SUPABASE_SERVICE_ROLE_KEY"?"mock-key":
                     k==="AURORA_WORKER_URL"?"https://mock-aurora.example":null},
                  serve:callback=>{handle=callback}};
const db={
  aurora_v2_runs:[{run_id:"00000000-0000-0000-0000-000000000017",agent_id:"aurora",
      seed:12345,experiment:"017",metadata:{},created_at:"2026-12-01"}],
  aurora_v2_memories:[{run_id:"00000000-0000-0000-0000-000000000017",
      memory_type:"visual_latent",codec:"float16",shape:[16,96],latent_b64:"A".repeat(4096)}],
  aurora_v2_chat:[],aurora_v2_questions:[],aurora_v2_observations:[],
  aurora_v2_checkpoints:[]
};
let lastWorkerPayload,workerCalls=[];
const respond=(obj,status=200)=>new Response(JSON.stringify(obj),{
    status,headers:{"content-type":"application/json"}});
globalThis.fetch=async (resource,options={})=>{
  const url=new URL(String(resource));
  if(url.hostname==="mock-aurora.example"){
    if(url.pathname==="/api/health")return respond({
      model_loaded:true,model:"experiment-021",
      dialogue_model_loaded:true,dialogue_model:"experiment-022",
      vision_025c_loaded:true,vision_025c_sha256:SHA});
    const payload=JSON.parse(options.body||"{}");
    workerCalls.push(url.pathname);
    lastWorkerPayload=payload;
    if(url.pathname==="/api/visual/observe"){
      assert.equal(payload.question,"What color is the ball?");
      return respond({model:"aurora-025c-visual-lessons",answer:"red",supported:true,
        checkpoint_sha256:SHA,mental_image:{
          latent_b64:"A".repeat(4096),shape:[16,96],codec:"float16",
          basis:"aurora-025c-visual-lessons"}});
    }
    if(url.pathname==="/api/chat"){
      assert.equal(payload.memory.shape[0],16);
      if(payload.visual_focus){
        assert.equal(payload.visual_memory.basis,"aurora-025c-visual-lessons");
        return respond({model:"aurora-025c-visual-lessons",answer:"red",
                        supported:true});
      }
      assert.equal(payload.visual_memory,null);
      return respond({model:"experiment-022",answer:"hello",supported:true});
    }
    throw Error("Unexpected neural worker route "+url.pathname);
  }
  if(url.pathname.startsWith("/rest/v1/")){
    const table=url.pathname.split("/")[3];
    assert.ok(table in db,"Unexpected table "+table);
    const method=options.method||"GET";
    if(method==="POST"){
      const x=JSON.parse(options.body||"{}");
      const records=Array.isArray(x)?x:[x];
      for(const row of records){
        db[table].push({...row,id:table==="aurora_v2_chat"?db[table].length+1:row.id});
      }
      return respond(records);
    }
    let rows=[...db[table]];
    const p=url.searchParams;
    if(table==="aurora_v2_runs"){
      const exp=p.get("experiment");
      if(exp)rows=rows.filter(r=>r.experiment===exp.replace("eq.",""));
      const visitor=p.get("metadata->>visitor_id");
      if(visitor)rows=rows.filter(r=>r.metadata.visitor_id===visitor.replace("eq.",""));
    }
    if(table==="aurora_v2_memories"){
      const run=p.get("run_id");
      if(run)rows=rows.filter(r=>r.run_id===run.replace("eq.",""));
      const type=p.get("memory_type");
      if(type)rows=rows.filter(r=>r.memory_type===type.replace("eq.",""));
    }
    if(table==="aurora_v2_chat"){
      const visitor=p.get("visitor_id");
      if(visitor)rows=rows.filter(r=>r.visitor_id===visitor.replace("eq.",""));
    }
    rows.reverse();
    if(p.has("limit"))rows=rows.slice(0,Number(p.get("limit")));
    return respond(rows);
  }
  throw Error("Unexpected network call: "+url);
};

// The source is pure Deno-compatible JS, so load it as a module after
// assigning the database/worker mocks.
copyFileSync("supabase/functions/aurora-v2-public/index.ts","/tmp/aurora-v2-public.mjs");
await import(pathToFileURL("/tmp/aurora-v2-public.mjs").href);
assert.equal(typeof handle,"function");

const call=async (action,payload)=>handle(new Request(
  "https://example.supabase.co/functions/v1/aurora-v2-public?action="+action,
  payload===undefined?{method:"GET"}:{method:"POST",
    headers:{"content-type":"application/json"},body:JSON.stringify(payload)}));
const status=await (await call("status")).json();
assert.equal(status.visual_model_connected,true);
assert.equal(status.visual_checkpoint_sha256,SHA);
assert.equal(status.visual_memory_mixing_allowed,false);

const visitor="aurora-test-browser-session";
const uploaded=await (await call("observe",{
  visitor_id:visitor,message:"What color is the ball?",
  image_b64:"A".repeat(1500)
})).json();
assert.equal(uploaded.answer,"red");
assert.equal(uploaded.image_stored,false);
assert.equal(uploaded.mental_image_saved,true);
assert.equal(db.aurora_v2_runs.length,2);
assert.equal(db.aurora_v2_runs[1].agent_id,"aurora");
assert.equal(db.aurora_v2_runs[1].experiment,"025");
assert.equal(db.aurora_v2_memories.length,2);
const latest=db.aurora_v2_memories[1];
assert.equal(latest.memory_type,"visual_latent_025c");
assert.equal(latest.codec,"float16");
assert.equal(latest.latent_b64.length,4096);
assert.equal(db.aurora_v2_memories[0].memory_type,"visual_latent");
assert.ok(!JSON.stringify(db).includes('"image_b64"'),
  "Original uploaded image bytes must not be persisted");

const followUp=await (await call("chat",{
 visitor_id:visitor,message:"What color is the ball?",visual_focus:true
})).json();
assert.equal(followUp.answer,"red");
assert.equal(followUp.visual_memory_basis,"aurora-025c-visual-lessons");
assert.equal(lastWorkerPayload.visual_focus,true);

const ordinary=await (await call("chat",{visitor_id:visitor,message:"Hello Aurora."})).json();
assert.equal(ordinary.answer,"hello");
assert.equal(lastWorkerPayload.visual_focus,false);
assert.equal(ordinary.model,"experiment-022");

const unseen=await (await call("chat",{
  visitor_id:"completely-different-visitor",message:"What color is the ball?",
  visual_focus:true
})).json();
assert.equal(unseen.supported,false);
assert.equal(lastWorkerPayload.visual_memory,null);
assert.equal(db.aurora_v2_memories.length,2);
console.log("AURORA_SUPABASE_025C_INTEGRATION_PASS",JSON.stringify({
 original_017_memories:1,new_025c_memories:1,
 image_bytes_persisted:false,visitor_memories_separated:true,
 old_text_chat_intact:true,worker_calls:workerCalls}));
