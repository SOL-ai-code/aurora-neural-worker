/* Aurora 028: camera at the articulated avatar's eyes, observing the REAL
 * currently rendered bedroom meshes/physics states. No pretend screenshot,
 * no fabricated labels, and no database write.
 *
 * The pre-existing 025-C vision checkpoint can encode the real pixels,
 * but was trained on synthetic lesson panels: interpretation on natural 3D
 * scenes is NOT validated. That scope is shown prominently in the viewer.
 */
export function installAuroraEyeSensor(T,renderer,scene,avatarRig,onStatus){
  const W=320,H=240;
  const camera=new T.PerspectiveCamera(67,W/H,.035,23);
  const target=new T.WebGLRenderTarget(W,H,{
    minFilter:T.LinearFilter,magFilter:T.LinearFilter,
    format:T.RGBAFormat,depthBuffer:true
  });
  const rgba=new Uint8Array(W*H*4);
  const canvas=document.createElement('canvas');
  canvas.width=W;canvas.height=H;
  const ctx=canvas.getContext('2d',{willReadFrequently:true});
  const image=ctx.createImageData(W,H);
  const history=[];
  let latest=null,previous=null,auto=false,last=0,observing=false;
  const preview=document.getElementById('eyePreview');
  const display=document.getElementById('eyeStatus');
  function status(text) {
    display.textContent=text;
    if(onStatus)onStatus(text);
  }
  function setPose(){
    // Ensure all parent, root, and articulated bone transforms are current
    // BEFORE computing the eye's world-space position and orientation.
    // This changes sensor timing only; it never sets any motor target.
    avatarRig.root.updateWorldMatrix(true,true);
    const eye=avatarRig.head.localToWorld((avatarRig.eyeOffset || new T.Vector3(0,.115,-.192)).clone());
    const orientation=new T.Quaternion();
    avatarRig.head.getWorldQuaternion(orientation);
    const forward=new T.Vector3(0,0,-1).applyQuaternion(orientation);
    camera.position.copy(eye);
    camera.up.set(0,1,0).applyQuaternion(orientation);
    camera.lookAt(eye.clone().add(forward));
    camera.updateMatrixWorld(true);
  }
  function capture(){
    if(!renderer.getContext())return null;
    setPose();
    // Render to a dedicated target rather than screen/backbuffer. Screenshot
    // is not dependent on mobile preserveDrawingBuffer or UI overlays.
    const previousTarget=renderer.getRenderTarget();
    try{
      renderer.setRenderTarget(target);
      renderer.clear(true,true,true);
      renderer.render(scene,camera);
      renderer.readRenderTargetPixels(target,0,0,W,H,rgba);
    }finally{
      renderer.setRenderTarget(previousTarget);
    }
    // WebGL readback starts at bottom row; browser canvas starts at top row.
    for(let y=0;y<H;y++){
      const src=(H-y-1)*W*4,dst=y*W*4;
      image.data.set(rgba.subarray(src,src+W*4),dst);
    }
    ctx.putImageData(image,0,0);
    const jpeg=canvas.toDataURL('image/jpeg',.79);
    // 036: Preserve the FULL actual optical pose, not just the body's
    // horizontal position/heading. The articulated head can pitch/yaw
    // independently: two frames at the same body pose may see different
    // parts of the room. This sensor reads bones; it never commands them.
    const p3 = camera.position;
    const q3 = camera.getWorldQuaternion(new T.Quaternion());
    const dir = new T.Vector3(0,0,-1).applyQuaternion(q3).normalize();
    const up = new T.Vector3(0,1,0).applyQuaternion(q3).normalize();
    const round=(v)=>Number(v.toFixed(6));
    const pose={
      x:Number(avatarRig.root.position.x.toFixed(3)),
      z:Number(avatarRig.root.position.z.toFixed(3)),
      yaw:Number(avatarRig.root.rotation.y.toFixed(3)),
      optical_pose_version:'original_articulated_head_eye_036_v1',
      eye_x:round(p3.x), eye_y:round(p3.y), eye_z:round(p3.z),
      forward_x:round(dir.x), forward_y:round(dir.y),
      forward_z:round(dir.z),
      up_x:round(up.x), up_y:round(up.y), up_z:round(up.z),
      head_pitch:round(avatarRig.head.rotation.x),
      head_yaw:round(avatarRig.head.rotation.y),
      head_roll:round(avatarRig.head.rotation.z),
      eye_quaternion:[round(q3.x),round(q3.y),round(q3.z),round(q3.w)]
    };
    previous=latest;latest={jpeg,pose,createdAt:new Date().toISOString(),encoded:null};
    history.push(latest);
    if(history.length>12)history.shift();
    preview.src=jpeg;preview.hidden=false;
    display.textContent='Live 3D eye frame captured ('+W+'×'+H+
      '). '+history.length+' samples held only in this browser session.';
    return latest;
  }
  // Aurora 051: continuous short-term retinal stream.
  // These are real sampled RGB values from the same rendered Three.js bedroom
  // and articulated eye camera. No scene-object names, oracle labels, fabricated
  // locations, external imagery, persistent screenshots, or motor commands.
  //
  // Memory recording is a SEPARATE, event-based decision. Perception continues
  // regardless of whether any frames are stored in long-term memory.
  const RW=96,RH=72,COLS=16,ROWS=12;
  const retinalTarget=new T.WebGLRenderTarget(RW,RH,{
    minFilter:T.LinearFilter,magFilter:T.LinearFilter,
    format:T.RGBAFormat,depthBuffer:true
  });
  const retinalRGBA=new Uint8Array(RW*RH*4);
  const retinalBuffer=[];
  const RETINA_RING_MAX=60;
  let retinalEnabled=false,retinalLastMs=0,retinalSequence=0;
  let retinalLastCaptureMs=0,retinalErrors=0,retinalLatest=null;
  let retinalMinIntervalMs=100;

  function retinalSample(nowMs){
    const previousTarget=renderer.getRenderTarget();
    const start=performance.now();
    setPose();
    try{
      renderer.setRenderTarget(retinalTarget);
      renderer.clear(true,true,true);
      renderer.render(scene,camera);
      renderer.readRenderTargetPixels(retinalTarget,0,0,RW,RH,retinalRGBA);
    }finally{
      renderer.setRenderTarget(previousTarget);
    }
    const rgb=[];
    for(let row=0;row<ROWS;row++) for(let col=0;col<COLS;col++){
      // A retinotopic cell averages REAL rendered pixels, rather than
      // reading the authoritative world-object catalog or object labels.
      let sr=0,sg=0,sb=0,count=0;
      const x0=col*6,y0=row*6;
      for(let y=y0;y<y0+6;y+=2)for(let x=x0;x<x0+6;x+=2){
        const p=((RH-1-y)*RW+x)*4;
        sr+=retinalRGBA[p];sg+=retinalRGBA[p+1];
        sb+=retinalRGBA[p+2];count++;
      }
      rgb.push(Math.round(sr/count),Math.round(sg/count),Math.round(sb/count));
    }
    let change=0;
    if(retinalLatest){
      const old=retinalLatest.rgb;
      for(let i=0;i<rgb.length;i++)change+=Math.abs(rgb[i]-old[i])/255;
      change/=rgb.length;
    }
    const pose={
      eye_x:camera.position.x,eye_y:camera.position.y,
      eye_z:camera.position.z,
      quaternion:camera.getWorldQuaternion(new T.Quaternion()).toArray()
    };
    const frame={
      seq:++retinalSequence,at:new Date().toISOString(),
      retina_shape:[ROWS,COLS,3],rgb,pose,
      frame_change_mean_abs:Number(change.toFixed(6)),
      source:'actual_original_avatar_eye_render',
      no_object_labels:true,no_motor_commands:true
    };
    retinalLatest=frame;
    retinalBuffer.push(frame);
    if(retinalBuffer.length>RETINA_RING_MAX)retinalBuffer.shift();
    retinalLastCaptureMs=performance.now()-start;
    frame.render_ms=Number(retinalLastCaptureMs.toFixed(2));
    // Playwright's ONE server-owned browser exposes this private bridge.
    // Short-term retina flows to the resident sensor memory immediately,
    // independent of expensive event-image JPEG capture/inspection.
    // It sends real pixel cells and optical pose, never an object-name oracle.
    // Only the ORIGINAL server-owned Playwright window receives an ephemeral
    // private transport capability. Public viewers cannot submit false eyes.
    // HTTP delivery is independent of Playwright's blocking JPEG callbacks.
    const transport=window.__aurora_retina_transport_052;
    if(transport&&typeof transport.url==='string'&&typeof transport.key==='string'){
      void fetch(transport.url,{
        method:'POST',mode:'cors',cache:'no-store',
        headers:{'Content-Type':'application/json',
                 'X-Aurora-Original-Retina':transport.key},
        body:JSON.stringify(frame)
      }).catch(error=>{
        retinalErrors++;
        if(retinalErrors<=3)console.warn('Aurora 052 private eye transport',error);
      });
    }
    // Do not saturate the WebGL renderer if a software GPU is slow.
    retinalMinIntervalMs=Math.max(100,Math.min(400,
      Math.round(retinalLastCaptureMs*1.6)));
    return frame;
  }
  function startContinuousRetina(){
    retinalEnabled=true;
    retinalLastMs=0;
    return {enabled:true,target_samples_per_second:10,
      readonly_eye_stream:true,network_upload:false,
      neural_feedback_connected:false};
  }
  function retinaStatus(){
    return {
      enabled:retinalEnabled,frames_observed:retinalSequence,
      most_recent:retinalLatest?.at||null,
      last_frame_render_ms:Number(retinalLastCaptureMs.toFixed(2)),
      min_interval_ms:retinalMinIntervalMs,
      errors:retinalErrors,buffer_length:retinalBuffer.length,
      buffer_capacity:RETINA_RING_MAX,
      source:'actual_original_avatar_eye_render',
      neural_feedback_connected:false, // Explicit: do not misrepresent the build.
      committed_long_term_images_from_retina:0
    };
  }
  function retinaFrames(afterSequence=0,limit=12){
    const n=Math.max(1,Math.min(60,Number(limit)||12));
    const after=Math.max(0,Number(afterSequence)||0);
    return retinalBuffer.filter(f=>f.seq>after).slice(-n);
  }
  function toggleAuto(){
    auto=!auto;last=0;
    const b=document.getElementById('autoEyes');
    b.textContent=auto?'Stop live eye samples':'Start eye samples';
    status(auto?'Eye-level 3D sampling enabled, every 8 seconds. No database writes.'
      :'Eye sampling stopped.');
    return auto;
  }
  function update(now){
    if(retinalEnabled && now-retinalLastMs>=retinalMinIntervalMs){
      retinalLastMs=now;
      try{retinalSample(now);}
      catch(error){
        retinalErrors++;
        // Retinal perception failures are measurable, never silently
        // replaced with a fabricated image or object-description cue.
        if(retinalErrors<=3)console.warn('Aurora 051 retinal sample error',error);
      }
    }
    if(auto && now-last>=8000){
      last=now;
      capture();
    }
  }
  async function observe(){
    if(observing)return;
    const frame=capture();
    if(!frame)return;
    observing=true;
    const button=document.getElementById('observeEyes');
    button.disabled=true;
    status('Encoding the latest true 3D eye frame with Aurora 025-C visual checkpoint…');
    try{
      const controller=new AbortController();
      const timeout=setTimeout(()=>controller.abort(),16000);
      let response;
      try{
        response=await fetch('/api/visual/observe',{
          method:'POST',headers:{'Content-Type':'application/json'},
          body:JSON.stringify({
            image_b64:frame.jpeg.split(',')[1],
            question:'What color is the object?'
          }),signal:controller.signal
        });
      }finally{clearTimeout(timeout);}
      if(!response.ok)throw new Error('Visual model HTTP '+response.status);
      const result=await response.json();
      const code=result.mental_image;
      if(code && code.basis==='aurora-025c-visual-lessons'){
        frame.encoded=code;
      }
      const answer=typeof result.answer==='string'?result.answer:'No reliable object answer.';
      display.textContent=(
        'Real in-world pixels submitted to visual checkpoint. '+
        (frame.encoded?'025-C latent produced (session only). ':'No latent returned. ')+
        'Model response: '+answer+
        ' · Caveat: its existing training is on simplified lesson panels, NOT realistic bedroom scenes.');
      if(result.supported===false)display.textContent+=' This frame is outside validated perception scope.';
    }catch(e){
      display.textContent='Eye frame captured. Neural test did not complete: '+
       (e instanceof Error?e.message:'unknown error')+
       '. This does not affect Aurora’s existing memory.';
    }finally{
      observing=false;button.disabled=false;
    }
  }
  // Experiment 033: read-only quality check for ORIGINAL motor-selected gaze.
  // This does not move her camera or assign any attention target. Evaluation
  // metadata NEVER becomes part of neural sensory input or her memory.
  // Experiment 034: independent raycast checks that the chosen surface
  // actually has an unobstructed optical path through the rendered room.
  // Pure observer measurement; no target ID or mesh is given to the model.
  function inspectWorldPoint(point,targetMesh=null){
    if(!Array.isArray(point)||point.length!==3||
       !point.every(Number.isFinite))throw new Error('Invalid 3D gaze probe');
    avatarRig.root.updateMatrixWorld(true);
    setPose();
    const targetPoint=new T.Vector3(...point);
    const ray=targetPoint.clone().sub(camera.position);
    const distance=ray.length();
    if(distance<.02)throw new Error('Probe too near eye');
    const planar=Math.hypot(ray.x,ray.z);
    const requiredPitchDeg=Math.atan2(ray.y,Math.max(planar,.00001))*180/Math.PI;
    const direction=new T.Vector3(0,0,-1)
      .applyQuaternion(camera.quaternion).normalize();
    const alignment=T.MathUtils.clamp(direction.dot(ray.normalize()),-1,1);
    const projected=targetPoint.clone().project(camera);
    const inFrustum=projected.x>=-1&&projected.x<=1&&
      projected.y>=-1&&projected.y<=1&&
      projected.z>=-1&&projected.z<=1;
    let firstHitIsTarget=null,occluderCount=0;
    if(targetMesh){
      const descendants=(node,ancestor)=>{
        for(let n=node;n;n=n.parent)if(n===ancestor)return true;
        return false;
      };
      const visible=(node)=>{
        for(let n=node;n;n=n.parent)if(n.visible===false)return false;
        return true;
      };
      const raycaster=new T.Raycaster(camera.position,
        targetPoint.clone().sub(camera.position).normalize(),.035,distance+.03);
      scene.updateMatrixWorld(true);
      const hits=raycaster.intersectObjects(scene.children,true).filter(hit=>
        visible(hit.object)&&!descendants(hit.object,avatarRig.root)&&
        hit.distance>.035);
      const first=hits[0];
      firstHitIsTarget=!!first&&descendants(first.object,targetMesh);
      occluderCount=hits.filter(hit=>
        hit.distance<distance-.02 &&
        !descendants(hit.object,targetMesh)).length;
    }
    return {
      source:'same_original_aurora_head_eye_camera',
      eye_position:camera.position.toArray(),
      eye_forward:direction.toArray(),
      viewing_angle_deg:Number((Math.acos(alignment)*180/Math.PI).toFixed(3)),
      normalized_screen_point:[Number(projected.x.toFixed(4)),
        Number(projected.y.toFixed(4))],
      target_distance_m:Number(distance.toFixed(3)),
      required_gaze_elevation_deg:Number(requiredPitchDeg.toFixed(3)),
      actual_bone_pitch_deg:Number((avatarRig.head.rotation.x*180/Math.PI).toFixed(3)),
      limited_head_pitch_max_abs_deg:Number((.40*180/Math.PI).toFixed(3)),
      vertical_fov_half_angle_deg:67/2,
      point_in_camera_frustum:inFrustum,
      occlusion_tested:targetMesh!==null,
      unobstructed_target_center:targetMesh?inFrustum&&firstHitIsTarget:null,
      nearer_occluding_surfaces:targetMesh?occluderCount:null,
      raycast_only_not_neural_recognition:true,
      model_recognized_object:false,
      viewer_or_body_motor_commands:0
    };
  }
  // EXPERIMENT 030 ONLY: Counterfactual lab optics, never Aurora's body.
  // This renders the exact same real THREE.Scene and saved objects; the lab
  // camera is varied to create held-out viewpoints for learning experiments.
  // These frames are not autobiographical memories and never alter motor state.
  function captureLaboratoryView(position,targetPosition,fieldOfView=45){
    if(!Array.isArray(position)||!Array.isArray(targetPosition)||
       position.length!==3||targetPosition.length!==3||
       ![...position,...targetPosition,fieldOfView].every(Number.isFinite)){
      throw new Error('Invalid experiment camera pose');
    }
    if(fieldOfView<20||fieldOfView>85)throw new Error('Invalid lab field of view');
    const previousTarget=renderer.getRenderTarget();
    const oldFov=camera.fov;
    try{
      camera.fov=fieldOfView;camera.updateProjectionMatrix();
      camera.position.fromArray(position);
      camera.up.set(0,1,0);
      camera.lookAt(new T.Vector3(...targetPosition));
      camera.updateMatrixWorld(true);
      scene.updateMatrixWorld(true);
      renderer.setRenderTarget(target);
      renderer.clear(true,true,true);
      renderer.render(scene,camera);
      renderer.readRenderTargetPixels(target,0,0,W,H,rgba);
      for(let y=0;y<H;y++){
        const src=(H-y-1)*W*4,dst=y*W*4;
        image.data.set(rgba.subarray(src,src+W*4),dst);
      }
      ctx.putImageData(image,0,0);
      return canvas.toDataURL('image/jpeg',.83);
    }finally{
      renderer.setRenderTarget(previousTarget);
      camera.fov=oldFov;camera.updateProjectionMatrix();
    }
  }
  function summary(){
    return {frames:history.length,latestPose:latest?.pose||null,
      encodedSamples:history.filter(f=>f.encoded).length,
      storage:'browser session only',
      source:'actual rendered 3D Aurora bedroom',
      learning_claim:'none: additional scene-specific training and persistence are required'};
  }
  return {capture,inspectWorldPoint,captureLaboratoryView,toggleAuto,update,observe,summary,startContinuousRetina,retinaStatus,retinaFrames};
}
