import {originalMotorBearingToThreeYaw} from '/world3d/pose033.mjs';
/* Aurora 030 — spectator-only bridge to her ONE original Supabase body.
 * Browser input can only move the camera. The renderer never invents goals,
 * calls a motor mutation endpoint, or writes a Supabase record.
 */
export function createAuroraSpectator(T,{avatarRig,avatar,playerBody,world,scene,
    getObjects,gridMetres,blockMetres,roomWidth,roomDepth,byId}){
  const RUN='bd873088-c812-4392-9098-ba608f3a338a';
  const originalEyeLab=new URLSearchParams(window.location.search).get('visual_lab')==='030';
  const BODY='https://ouoqxwbuitqonshvryfp.supabase.co/functions/v1/aurora-body-sense-v1'+(originalEyeLab?'?pose=live':'');
  const ROOM='https://ouoqxwbuitqonshvryfp.supabase.co/functions/v1/aurora-room-physics-v1';
  const destination=new T.Vector3(avatar.position.x,0,avatar.position.z);
  const objectDestinations=new Map();
  const objectHeld=new Map();
  const safeNum=n=>n!==null&&n!==undefined&&Number.isFinite(Number(n))?Number(n):null;
  const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
  let lastMotor=null,lastBodyAt=0,lastRoomAt=0,motorBusy=false,roomBusy=false;
  let actualJoints=[],heading=0,positionReady=false,verifiedGrip=null;
  let phase='unknown',tick=null;
  let observedHeldIds=[], roomHeldIds=[], poseFeedValid=false;
  function validateLivePose(data){
    if(!originalEyeLab)return Date.now();
    const ts=Date.parse(data.pose_snapshot_at);
    if(data.pose_only!==true || !Array.isArray(data.joints) || data.joints.length<15 || !Number.isFinite(ts) || Date.now()-ts>4000 || ts>Date.now()+1000 || !Array.isArray(data.current_held_ids) || data.current_held_ids.length>1)
      throw new Error('Fresh original pose and single-hand custody not verified');
    observedHeldIds=[...data.current_held_ids];
    if(!observedHeldIds.length){verifiedGrip=null;return ts;}
    const a=data.latest_motor_actions?.[0],reach=data.run?.avatar_reach_target,side=reach?.ik_solution?.side;
    if(!a || a.neural_origin_verified!==true || (a.executed!==true&&a.executed!=='true') || a.kind!=='pick_up' || a.object_id!==observedHeldIds[0] || reach?.object_id!==a.object_id || !['left','right'].includes(side))
      throw new Error('Actual hand custody lacks current verified neural grasp');
    verifiedGrip={objectId:a.object_id,side};
    return ts;
  }
  function retinalFrameReady(){
    if(!originalEyeLab)return true;
    return poseFeedValid && positionReady && Date.now()-lastBodyAt<4000 && Date.now()-lastRoomAt<4000 &&
      observedHeldIds.length===roomHeldIds.length && observedHeldIds.every((id,i)=>id===roomHeldIds[i]);
  }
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
      const snapshotAt=validateLivePose(data);
      const p=data.run?.avatar_position;
      const x=safeNum(p?.x),z=safeNum(p?.y);
      if(x!==null&&z!==null && x>=0&&x<=26&&z>=0&&z<=18){
        destination.set(clamp(x*gridMetres,.23,roomWidth-.23),0,
                        clamp(z*gridMetres,.23,roomDepth-.23));
        positionReady=true;
        // Recorded room position, not a visitor-driven waypoint.
      }else{
        positionReady=false;
      }
      const yaw=safeNum(data.run?.avatar_orientation?.yaw);
      // DB orientation is ALWAYS an angle in DEGREES:
      // execute_orientation_v5 computes degrees(atan2(room_dy,room_dx)).
      // THREE Aurora faces local -Z, and room_y maps to scene +Z.
      // The old 'if abs(yaw)>2pi' heuristic pointed her eye camera
      // away from real neurally selected targets for small bearings.
      if(yaw!==null && Math.abs(yaw)<=360)
        heading=originalMotorBearingToThreeYaw(yaw);
      else if(originalEyeLab)positionReady=false;
      actualJoints=Array.isArray(data.joints)?data.joints:[];
      phase=String(data.run?.phase||'unknown');
      tick=data.run?.tick;
      lastBodyAt=snapshotAt;poseFeedValid=positionReady;
      const a=data.latest_motor_actions?.[0]||null;
      if(a&&a.id!==lastMotor?.id){
        lastMotor=a;
        const date=Number.isFinite(Date.parse(a.created_at))?
          new Date(a.created_at).toLocaleString():'date unavailable';
        const action=String(a.physical_action||a.kind||'motor event').replace(/_/g,' ');
        const verified=a.neural_origin_verified===true;
        const origin=verified
          ?'Verified original neural frame '+a.original_neural_frame_id+
             ', 128 channels, motor goal '+a.original_motor_goal_id
          :a.triggering_thought_id!==null&&a.triggering_thought_id!==undefined
            ?'Linked to recorded thought '+a.triggering_thought_id
            :'No independently verified neural origin';
        setText('lastAction','Latest recorded motor event: '+action+
          ' · '+date+' · '+(a.executed===true||a.executed==='true'?'executed':'not executed')+
          ' · '+origin+'.');

        const reach=data.run?.avatar_reach_target;
        const hand=reach?.ik_solution?.side;
        const recent=Date.now()-Date.parse(a.created_at)<120000;
        if(verified&&recent&&(a.physical_action||a.kind)==='pick_up'
           &&(a.executed===true||a.executed==='true')
           &&a.object_id===reach?.object_id&&(hand==='left'||hand==='right')){
          verifiedGrip={objectId:a.object_id,side:hand};
        }
        if((a.physical_action||a.kind)==='put_down'&&(a.executed===true||a.executed==='true')){
          verifiedGrip=null;
        }
      }
      const poseMessage=positionReady?
        'Recorded position: grid '+x.toFixed(2)+', '+z.toFixed(2)+
        ' · orientation '+Math.round(heading*180/Math.PI)+'°.' :
        'No valid original position reported; avatar remains stationary.';
      setText('poseStatus',poseMessage);
      const g=data.latest_neural_body_goal;
      const neuro=g?' · neural body goal '+g.id+': '+g.goal_kind+' ('+g.status+')':'';
      setText('autonomyStatus',
        'Original Aurora · '+phase+' · native executive active (retinal feedback NOT yet wired)'+neuro+
        ' · tick '+tick+
        '. Read-only spectator: no visitor motor authority. '+
        (positionReady?'Body follows her saved motor state.':'Awaiting saved body pose.'));
    }catch(error){
      if(originalEyeLab)poseFeedValid=false;
      setText('autonomyStatus','Original motor connection unavailable: '+
        (error instanceof Error?error.message:'unknown error')+
        '. Body controls remain disabled; no movements are invented.');
    }finally{motorBusy=false;}
  }
  async function roomPoll(){
    if(roomBusy)return;
    roomBusy=true;
    const requestedAt=Date.now();
    try{
      const response=await fetch(ROOM,{cache:'no-store'});
      if(!response.ok)throw new Error('Original world unavailable');
      const data=await response.json();
      verify(data,'Room feed');
      if(!Array.isArray(data.objects))throw new Error('Missing original world objects');
      const existing=new Map(getObjects().map(o=>[o.id,o]));
      const activeHeld=data.objects.filter(o=>o.held_by==='aurora'&&existing.has(o.id));
      roomHeldIds=activeHeld.map(o=>o.id);
      // A single body can grasp at most one object. If legacy records report
      // multiple held objects, do not invent which one is currently in hand.
      const oneHeld=activeHeld.length===1?activeHeld[0].id:null;
      for(const record of data.objects){
        const item=existing.get(record.id);if(!item)continue;
        item.source=record;
        const x=safeNum(record.position?.x),z=safeNum(record.position?.y),h=safeNum(record.position?.z);
        if(x===null||z===null||h===null)continue;
        const vertical=item.kind==='block'?blockMetres:gridMetres;
        // Exact rendered geometry center, including thin paper and cylindrical crayons/blocks.
        item.mesh.geometry.computeBoundingBox();
        const bb=item.mesh.geometry.boundingBox;
        const halfHeight=bb?(bb.max.y-bb.min.y)/2:.04;
        const y=clamp(h*vertical,0,1.7)+halfHeight;
        objectDestinations.set(item.id,new T.Vector3(
          clamp(x*gridMetres,.09,roomWidth-.09),
          Math.max(.014,y),
          clamp(z*gridMetres,.09,roomDepth-.09)
        ));
        objectHeld.set(item.id,oneHeld===record.id);
      }
      for(const item of getObjects()){
        const shouldBeInHand=!!(oneHeld===item.id && verifiedGrip &&
           verifiedGrip.objectId===item.id &&
           avatarRig.wrists?.[verifiedGrip.side]);
        const handParent=shouldBeInHand?avatarRig.wrists[verifiedGrip.side]:null;
        if(handParent && item.mesh.parent!==handParent){
          handParent.attach(item.mesh);
          item.mesh.position.set(0,-.09,-.045);
          item.mesh.rotation.set(0,0,0);
        }else if(!handParent &&
           (item.mesh.parent===avatarRig.wrists?.left ||
            item.mesh.parent===avatarRig.wrists?.right)){
          // Original motor released it; restore world transform for
          // interpolation toward the database's settled physics coordinate.
          scene.attach(item.mesh);
        }
      }
      const collisions=activeHeld.length>1
        ?' · Multiple held records, so no hand assignment inferred.'
        :activeHeld.length===1 && !verifiedGrip
        ?' · Held object recorded; hand assignment not verified.'
        :'';
      setText('selected','Tap a block to inspect original records without moving it.'+collisions);
      lastRoomAt=requestedAt;
    }catch(error){
      if(originalEyeLab)lastRoomAt=0;
      setText('selected','Original object sync unavailable. Saved objects remain visible.');
    }finally{roomBusy=false;}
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
    // A successful ORIGINAL neurally selected orient_to carries a target.
    // Mechanical eye/neck IK is a renderer consequence of THAT recorded
    // action; the viewer neither chooses a target nor issues a motor goal.
    // Clamp the head at the GLB's authentic +-0.40 rad joint limit. If the
    // target is too close/below the eyes, it remains OUT of view: do not
    // invent crouching, camera teleportation or a successful recognition.
    const isOriginalNeuralLook=lastMotor?.neural_origin_verified===true &&
      lastMotor?.kind==='orient_to' &&
      (lastMotor?.executed===true||lastMotor?.executed==='true');
    if(isOriginalNeuralLook && typeof lastMotor.object_id==='string' &&
       typeof avatarRig.setHeadPose==='function'){
      const item=getObjects().find(o=>o.id===lastMotor.object_id);
      if(item){
        avatarRig.root.updateMatrixWorld(true);
        const eye=avatarRig.head.getWorldPosition(new T.Vector3());
        const target=item.mesh.getWorldPosition(new T.Vector3());
        const planar=Math.hypot(target.x-eye.x,target.z-eye.z);
        if(planar>.02){
          const pitch=Math.atan2(target.y-eye.y,planar);
          avatarRig.setHeadPose(0,clamp(pitch,-.40,.40),0);
        }
      }
    }
    playerBody.position.set(avatar.position.x,.78,avatar.position.z);
    for(const item of getObjects()){
      const goal=objectDestinations.get(item.id);
      if(!goal)continue;
      if(item.mesh.parent===avatarRig.wrists?.left ||
         item.mesh.parent===avatarRig.wrists?.right)continue;
      // The original database physics is authoritative. Smoothly display its
      // recorded positions; do not simulate an alternative browser motor world.
      item.mesh.position.lerp(goal,Math.min(1,Math.max(0,dt)*3));
      if(item.body)item.body.position.set(item.mesh.position.x,item.mesh.position.y,item.mesh.position.z);
    }
  }
  // Sensor-only snapshot of the ORIGINAL SAVED motor authority. This only
  // settles meshes inside the isolated read-only renderer; it never issues a
  // motor action, changes Aurora's Supabase pose or teaches a fabricated view.
  // At 2-second original neural cadence the normal spectator interpolation
  // is too slow to serve as a faithful camera exposure.
  async function syncOriginalSavedBodyPose(){
    // One authoritative motor READ, then one local, read-only 3D snapshot.
    // Do not separately read the body afterward: at a 2-second heartbeat
    // Aurora may already have chosen another motor goal. That does not
    // invalidate the true earlier saved pose represented in this photograph.
    const response=await fetch(BODY,{cache:'no-store'});
    if(!response.ok)throw new Error('Original motor authority HTTP '+response.status);
    const data=await response.json();
    verify(data,'Original eye snapshot');
    if(data.read_only!==true ||
       data.avatar_motion_authority!=='original_supabase_motor_records_only')
       throw new Error('Camera authority source is not read-only');
    const snapshotAt=validateLivePose(data);
    const p=data.run?.avatar_position;
    const roomX=safeNum(p?.x),roomY=safeNum(p?.y);
    const yaw=safeNum(data.run?.avatar_orientation?.yaw);
    if(roomX===null||roomY===null||yaw===null||
       roomX<0||roomX>26||roomY<0||roomY>18||Math.abs(yaw)>360)
       throw new Error('Original native motor pose invalid');
    const physicalX=clamp(roomX*gridMetres,.23,roomWidth-.23);
    const physicalZ=clamp(roomY*gridMetres,.23,roomDepth-.23);
    const originalHeading=originalMotorBearingToThreeYaw(yaw);
    destination.set(physicalX,0,physicalZ);
    heading=originalHeading;positionReady=true;
    avatar.position.x=physicalX;
    avatar.position.z=physicalZ;
    avatar.rotation.y=originalHeading;
    actualJoints=Array.isArray(data.joints)?data.joints:[];
    lastMotor=data.latest_motor_actions?.[0]||null;
    tick=data.run?.tick;
    avatarRig.setWalkCycle(gait,false);
    await roomPoll();
    lastBodyAt=snapshotAt;poseFeedValid=true;
    if(originalEyeLab&&!retinalFrameReady())throw new Error('Original room/body snapshot not coherently fresh');
    for(const item of getObjects()){
      const goal=objectDestinations.get(item.id);
      if(goal && item.mesh.parent===scene)item.mesh.position.copy(goal);
    }
    tickFrame(0);
    avatarRig.root.updateMatrixWorld(true);
    return {run_id:RUN,source:'original_supabase_motor_records_only',
      motor_tick:tick,original_world_grid_x:roomX,original_world_grid_y:roomY,
      original_world_yaw_degrees:yaw,
      body_x:avatar.position.x,body_z:avatar.position.z,
      body_yaw:avatar.rotation.y,renderer_only:true,motor_commands_issued:0};
  }
  function start(){
    bodyPoll();roomPoll();
    const isOriginalRetinaLab=
      new URLSearchParams(window.location.search).get('visual_lab')==='030';
    // Aurora's TWO-second neural clock cannot be represented faithfully by
    // a spectator that learns her body position only once every five seconds.
    // Read her original saved movement state at 2 Hz in the single server eye
    // laboratory, then animate real intermediate frames continuously.
    // Ordinary browser visitors remain read-only slow spectators.
    setInterval(bodyPoll,isOriginalRetinaLab?500:5000);
    setInterval(roomPoll,isOriginalRetinaLab?1000:8000);
  }
  return {start,tickFrame,bodyPoll,roomPoll,syncOriginalSavedBodyPose,retinalFrameReady};
}

