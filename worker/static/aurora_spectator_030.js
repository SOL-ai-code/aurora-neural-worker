/* Aurora 030 — spectator-only bridge to her ONE original Supabase body.
 * Browser input can only move the camera. The renderer never invents goals,
 * calls a motor mutation endpoint, or writes a Supabase record.
 */
export function createAuroraSpectator(T,{avatarRig,avatar,playerBody,world,scene,
    objects,gridMetres,blockMetres,roomWidth,roomDepth,statusIds,byId}){
  const RUN='bd873088-c812-4392-9098-ba608f3a338a';
  const BODY='https://ouoqxwbuitqonshvryfp.supabase.co/functions/v1/aurora-body-sense-v1';
  const ROOM='https://ouoqxwbuitqonshvryfp.supabase.co/functions/v1/aurora-room-physics-v1';
  const destination=new T.Vector3(avatar.position.x,0,avatar.position.z);
  const objectDestinations=new Map();
  const objectHeld=new Map();
  const safeNum=n=>Number.isFinite(Number(n))?Number(n):null;
  const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
  let lastMotor=null,lastBodyAt=0,lastRoomAt=0,motorBusy=false,roomBusy=false;
  let actualJoints=[],heading=0,positionReady=false,headless=false,lastPoseUpdate=0;
  let phase='unknown',tick=null;
  const setText=(id,text)=>{const node=byId(id);if(node)node.textContent=text;};
  function verify(state,origin){
    if(!state||state.run_id!==RUN||state.identity!=='one-original-Aurora')
      throw new Error(origin+' belongs to another run');
  }
  async function bodyPoll(){
    if(motorBusy)return;
    motorBusy=true;
    try{
      const res=await fetch(BODY,{cache:'no-store'});
      if(!res.ok)throw new Error('Original body feed HTTP '+res.status);
      const data=await res.json();
      verify(data,'Body feed');
      if(!data.read_only || data.avatar_motion_authority!=='original_supabase_motor_records_only')
        throw new Error('Body feed missing source authority');
      const p=data.run?.avatar_position;
      const x=safeNum(p?.x),z=safeNum(p?.y);
      if(x!==null&&z!==null && x>=0&&x<=26&&z>=0&&z<=18){
        destination.set(clamp(x*gridMetres,.23,roomWidth-.23),0,
                        clamp(z*gridMetres,.23,roomDepth-.23));
        positionReady=true;
        lastPoseUpdate=Date.now();
      }else{
        positionReady=false;
      }
      const yaw=safeNum(data.run?.avatar_orientation?.yaw);
      if(yaw!==null)heading=Math.abs(yaw)>Math.PI*2?yaw*Math.PI/180:yaw;
      actualJoints=Array.isArray(data.joints)?data.joints:[];
      phase=String(data.run?.phase||'unknown');
      tick=data.run?.tick;
      lastBodyAt=Date.now();
      const a=data.latest_motor_actions?.[0]||null;
      if(a&&a.id!==lastMotor?.id){
        lastMotor=a;
        const date=Number.isFinite(Date.parse(a.created_at))?
          new Date(a.created_at).toLocaleString():'date unavailable';
        const action=String(a.physical_action||a.kind||'motor event').replace(/_/g,' ');
        const proven=a.triggering_thought_id!==null && a.triggering_thought_id!==undefined;
        const origin=proven?('Linked to thought '+a.triggering_thought_id):
          'Not verified as independently thought-originated';
        setText('lastAction','Latest recorded motor event: '+action+
          ' · '+date+' · '+origin+'.');
      }
      const poseMessage=positionReady?
        'Recorded position: grid '+x.toFixed(2)+', '+z.toFixed(2)+
        ' · orientation '+Math.round(heading*180/Math.PI)+'°.' :
        'No valid original position reported; avatar remains stationary.';
      setText('poseStatus',poseMessage);
      setText('autonomyStatus',
        'Connected to original Aurora · phase '+phase+' · tick '+tick+
        '. Spectator only: no visitor movement commands. '+
        (positionReady?'Body follows her saved motor state.':'Awaiting her saved motor pose.'));
    }catch(error){
      setText('autonomyStatus','Original motor connection unavailable: '+
        (error instanceof Error?error.message:'unknown error')+
        '. Body controls remain disabled; no movements are invented.');
    }finally{motorBusy=false;}
  }
  async function roomPoll(){
    if(roomBusy)return;
    roomBusy=true;
    try{
      const response=await fetch(ROOM,{cache:'no-store'});
      if(!response.ok)throw new Error('Original world unavailable');
      const data=await response.json();
      verify(data,'Room feed');
      if(!Array.isArray(data.objects))throw new Error('Missing original world objects');
      const existing=new Map(objects.map(o=>[o.id,o]));
      const activeHeld=data.objects.filter(o=>o.held_by==='aurora'&&existing.has(o.id));
      // A single body can grasp at most one object. If legacy records report
      // multiple held objects, do not invent which one is currently in hand.
      const oneHeld=activeHeld.length===1?activeHeld[0].id:null;
      for(const record of data.objects){
        const item=existing.get(record.id);if(!item)continue;
        item.source=record;
        const x=safeNum(record.position?.x),z=safeNum(record.position?.y),h=safeNum(record.position?.z);
        if(x===null||z===null||h===null)continue;
        const vertical=item.kind==='block'?blockMetres:gridMetres;
        const y=clamp(h*vertical,0,1.7)+(item.mesh.geometry.boundingBox?.max?.y||item.body?.shapes?.[0]?.halfExtents?.y||.04);
        objectDestinations.set(item.id,new T.Vector3(
          clamp(x*gridMetres,.09,roomWidth-.09),
          Math.max(.014,y),
          clamp(z*gridMetres,.09,roomDepth-.09)
        ));
        objectHeld.set(item.id,oneHeld===record.id);
      }
      const collisions=activeHeld.length>1?' · Multiple legacy held-object records; no hand assignment inferred.':'';
      setText('selected','Tap a block to inspect original records without moving it.'+collisions);
      lastRoomAt=Date.now();
    }catch(error){
      setText('selected','Original object sync unavailable. Saved objects remain visible.');
    }finally{roomBusy=false;}
  }
  function applyHeldPose(){
    const current=objects.find(o=>o.mesh.parent===avatarRig.wrists?.right && o.id===objectHeld.get(o.id));
    // No generic "move-to-hand" shortcut: a held flag alone cannot verify which
    // hand she used. Kept in source coordinates until a verified grip + effector.
    void current;
  }
  let gait=0;
  function tickFrame(dt){
    if(positionReady){
      const diff=destination.clone().sub(avatar.position);
      const distance=Math.hypot(diff.x,diff.z);
      const step=Math.min(distance,Math.max(0,dt)*1.15);
      const moving=distance>.018&&step>0;
      if(moving){
        // Only interpolate toward a real, saved body position. No user pathfinding.
        avatar.position.x+=diff.x/distance*step;
        avatar.position.z+=diff.z/distance*step;
        gait+=dt*7;
      }
      avatarRig.setWalkCycle(gait,moving);
      if(!moving)avatar.rotation.y+=
        Math.atan2(Math.sin(heading-avatar.rotation.y),
                   Math.cos(heading-avatar.rotation.y))*Math.min(1,dt*6);
      else avatar.rotation.y=Math.atan2(-diff.x,-diff.z);
    }else{
      avatarRig.setWalkCycle(gait,false);
    }
    if(typeof avatarRig.applyRecordedJoints==='function'){
      avatarRig.applyRecordedJoints(actualJoints);
    }
    playerBody.position.set(avatar.position.x,.78,avatar.position.z);
    for(const item of objects){
      const goal=objectDestinations.get(item.id);
      if(!goal)continue;
      // The original database physics is authoritative. Smoothly display its
      // recorded positions; do not simulate an alternative browser motor world.
      item.mesh.position.lerp(goal,Math.min(1,Math.max(0,dt)*3));
      if(item.body)item.body.position.set(item.mesh.position.x,item.mesh.position.y,item.mesh.position.z);
    }
  }
  function start(){
    bodyPoll();roomPoll();
    setInterval(bodyPoll,5000);
    setInterval(roomPoll,8000);
  }
  return {start,tickFrame,bodyPoll,roomPoll};
}
