import * as THREE from 'three';
import * as CANNON from 'cannon-es';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {Reflector} from 'three/addons/objects/Reflector.js';
import {createAuroraRig} from '/world3d/avatar.js';
import {loadAuroraGLB} from '/world3d/model.js';
import {createFidelityMaterials,enhanceAuroraAppearance} from '/world3d/fidelity.js';
import {RoundedBoxGeometry} from 'three/addons/geometries/RoundedBoxGeometry.js';
import {installAuroraEyeSensor} from '/world3d/eyes.js';
import {createAuroraSpectator} from '/world3d/spectator.js';

const API='https://ouoqxwbuitqonshvryfp.supabase.co/functions/v1/aurora-room-physics-v1';
const byId=id=>document.getElementById(id);
const msg=s=>{byId('status').textContent=s};
const clamp=(v,min,max)=>Math.max(min,Math.min(max,v));
// The Supabase room is measured in grid units, not metres.
// Keep the original run untouched; convert at rendering/physics boundary.
const GRID_METRES=.25, BLOCK_METRES=.085;
const ROOM_W=26*GRID_METRES, ROOM_D=18*GRID_METRES, ROOM_H=2.65;
const collisionFootprint=[];
function canStand(x,z){
 if(x<.22||z<.22||x>ROOM_W-.22||z>ROOM_D-.22)return false;
 return !collisionFootprint.some(b=>Math.abs(x-b.x)<b.w/2+.19&&Math.abs(z-b.z)<b.d/2+.19);
}
const scene=new THREE.Scene();
scene.background=new THREE.Color(0xb6c4cc);
scene.fog=new THREE.Fog(0xb6c4cc,9,20);
const camera=new THREE.PerspectiveCamera(56,window.innerWidth/window.innerHeight,.025,35);
camera.position.set(5.3,3.5,6.1);
const retinaLabRenderer=new URLSearchParams(window.location.search).get('visual_lab')==='030';
// Render pixels from exactly the SAME physical 3D room in the server-owned
// retina. Limit the hidden debug viewport and shadow-map cost on Railway's
// CPU SwiftShader; public visitor graphics retain their original quality.
const renderer=new THREE.WebGLRenderer({antialias:!retinaLabRenderer,powerPreference:'high-performance'});
renderer.setPixelRatio(Math.min(window.devicePixelRatio||1,1.7));
renderer.setSize(window.innerWidth,window.innerHeight);
renderer.outputColorSpace=THREE.SRGBColorSpace;
renderer.toneMapping=THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure=1.07;
// The headless retinal renderer must prioritize seeing moving geometry.
 // CPU SwiftShader shadows cost >500ms per frame; public viewer keeps them.
 // Retinal source remains actual 3D room geometry, not database descriptions.
renderer.shadowMap.enabled=!retinaLabRenderer;
renderer.shadowMap.type=THREE.PCFSoftShadowMap;
byId('world').appendChild(renderer.domElement);
const controls=new OrbitControls(camera,renderer.domElement);
controls.target.set(ROOM_W/2,.9,ROOM_D/2);controls.maxPolarAngle=Math.PI*.49;
controls.minDistance=.65;controls.maxDistance=15;
controls.enableDamping=true;controls.dampingFactor=.08;controls.update();
scene.add(new THREE.HemisphereLight(0xfff6e5,0x9facb6,1.50));
const roomBounce=new THREE.PointLight(0xffd9a6,.55,7,2);
roomBounce.position.set(5.8,2.10,2.3);scene.add(roomBounce);
const sun=new THREE.DirectionalLight(0xffe6be,1.95);
sun.position.set(2.6,7,5.1);sun.castShadow=!retinaLabRenderer;
const shadowPixels=retinaLabRenderer?256:(window.innerWidth>800?2048:1024);
sun.shadow.mapSize.set(shadowPixels,shadowPixels);
sun.shadow.camera.left=-8;sun.shadow.camera.right=8;
sun.shadow.camera.top=8;sun.shadow.camera.bottom=-8;sun.shadow.bias=-.00025;scene.add(sun);
const world=new CANNON.World({gravity:new CANNON.Vec3(0,-9.81,0)});
world.broadphase=new CANNON.SAPBroadphase(world);
world.solver.iterations=12;world.allowSleep=true;
world.defaultContactMaterial.friction=.58;world.defaultContactMaterial.restitution=.18;
const mat=(color,roughness=.86)=>new THREE.MeshStandardMaterial({color,roughness});
const fidelity=createFidelityMaterials(THREE);
const cream=fidelity.wall,wood=fidelity.timber,lightWood=fidelity.lightTimber;
const navy=mat(0x38465a),skin=mat(0xf1bb99),darkHair=mat(0x3b2527);
const gold=mat(0xb99353),glass=new THREE.MeshPhysicalMaterial({color:0xcee8f0,transparent:true,opacity:.27,roughness:.13,metalness:.1});
const palette={red:0xdb5e5a,blue:0x648fc8,yellow:0xe6c05d,green:0x72a875,orange:0xd79b67,purple:0x9989bc,teal:0x5faaa4,pink:0xce94aa,brown:0x9b7755};
const makeBox=(w,h,d,material,x,y,z,parent=scene)=>{
  const edge=Math.min(.018,Math.min(w,h,d)*.13);
  const o=new THREE.Mesh(new RoundedBoxGeometry(w,h,d,3,Math.max(.002,edge)),material);
  o.position.set(x,y,z);o.castShadow=true;o.receiveShadow=true;parent.add(o);return o;
};
function makeSphere(radius,material,x,y,z,parent=scene) {
 const o=new THREE.Mesh(new THREE.SphereGeometry(radius,28,20),material);
 o.position.set(x,y,z);o.castShadow=true;parent.add(o);return o;
}
function obstacle(x,y,z,w,h,d) {
 const b=new CANNON.Body({mass:0,shape:new CANNON.Box(new CANNON.Vec3(w/2,h/2,d/2))});
 b.position.set(x,y,z);world.addBody(b);collisionFootprint.push({x,z,w,d});return b;
}
const floor=makeBox(ROOM_W,.08,ROOM_D,fidelity.floor,ROOM_W/2,-.08,ROOM_D/2);
floor.castShadow=false;
const ground=new CANNON.Body({mass:0,shape:new CANNON.Plane()});
ground.quaternion.setFromEuler(-Math.PI/2,0,0);world.addBody(ground);
for(const [x,z,w,d] of [
 [ROOM_W/2,0,ROOM_W,.09],[ROOM_W/2,ROOM_D,ROOM_W,.09],
 [0,ROOM_D/2,.09,ROOM_D],[ROOM_W,ROOM_D/2,.09,ROOM_D]]) {
 makeBox(w,ROOM_H,d,cream,x,ROOM_H/2,z);
 obstacle(x,ROOM_H/2,z,w,ROOM_H,d);
}
const ceiling=makeBox(ROOM_W,.07,ROOM_D,mat(0xf5f1e9),
 ROOM_W/2,ROOM_H+.04,ROOM_D/2);
ceiling.visible=false;
function rug(x,z,w,d,color) {
 const o=new THREE.Mesh(new THREE.PlaneGeometry(w,d),fidelity.carpet(color));
 o.rotation.x=-Math.PI/2;o.position.set(x,.014,z);scene.add(o);o.receiveShadow=true;
}
rug(1.5,3.05,1.65,1.10,0x9db6a7);
rug(4.5,1.0,1.3,.95,0xdfbfa2);
rug(5.65,2.5,.92,.88,0xb7acbf);
function station(name,x,z) {
 if(name==='art_table'){
  makeBox(1.1,.05,.62,lightWood,x,.73,z);
  for(const a of [-.46,.46])for(const b of [-.24,.24])
    makeBox(.045,.66,.045,wood,x+a,.37,z+b);
  obstacle(x,.4,z,1.1,.8,.62);
 }else if(name==='low_shelf'){
  makeBox(1.04,1.4,.34,wood,x,.70,z);
  for(const y of [.3,.7,1.1])makeBox(1.02,.045,.34,lightWood,x,y,z);
  obstacle(x,.7,z,1.04,1.4,.34);
 }else if(name==='music_corner'){
  makeBox(.9,.05,.39,navy,x,.73,z);
  for(let i=0;i<14;i++)makeBox(.047,.02,.20,mat(i%7<5?0xf7f7f0:0x343946),
     x-.40+i*.061,.77,z);
  for(const a of [-.37,.37])makeBox(.05,.67,.05,wood,x+a,.37,z);
 }else if(name==='reading_nook'){
  makeBox(.83,.25,.58,mat(0x8f9fa8),x,.25,z);
  makeBox(.83,.63,.09,mat(0x8f9fa8),x,.43,z+.26);
  obstacle(x,.36,z,.83,.72,.58);
 }else if(name==='drawing_easel'){
  const board=makeBox(.63,.74,.03,mat(0xede1c5),x,1.01,z);
  board.rotation.x=-.12;
  for(const a of [-.25,.25])makeBox(.045,1.22,.045,wood,x+a,.61,z+.1);
 }
}
function decor(){
 for(const x of [1.55,4.95]){
  makeBox(1.1,.86,.04,mat(0xf5f4ed),x,1.64,ROOM_D-.07);
  const gardenView=new THREE.Mesh(new THREE.PlaneGeometry(1.015,.78),
    new THREE.MeshBasicMaterial({map:fidelity.garden,side:THREE.DoubleSide}));
  gardenView.position.set(x,1.64,ROOM_D-.103);scene.add(gardenView);
  makeBox(1.01,.77,.05,glass,x,1.64,ROOM_D-.10);
  makeBox(.035,.77,.06,wood,x,1.64,ROOM_D-.13);
  makeBox(1.01,.035,.06,wood,x,1.64,ROOM_D-.13);
 }
 // Human-size bed, not toy-block-size.
 makeBox(1.86,.30,.95,wood,1.1,.30,.89);
 makeBox(1.78,.19,.89,mat(0xb7c1c4),1.1,.52,.89);
 makeBox(1.70,.04,.60,mat(0xb5a5c6),1.1,.64,1.04);
 obstacle(1.1,.38,.89,1.86,.76,.95);
 station('art_table',4.5,1.0);
 station('low_shelf',5.5,.76);
 station('music_corner',4.5,3.0);
 station('reading_nook',5.8,2.5);
 station('drawing_easel',5.5,1.5);
}
decor();

// Actual reflector for the one physical Aurora avatar.
makeBox(1.13,2.03,.07,wood,2.08,1.24,.13);
const mirror=new Reflector(new THREE.PlaneGeometry(1.02,1.91),{
 textureWidth:512,textureHeight:512,clipBias:.003,color:0x8f9295
});
mirror.position.set(2.08,1.24,.18);scene.add(mirror);
// Wardrobe is adult-sized and separated from the core face identity.
makeBox(1.05,2.05,.48,wood,3.33,1.03,.40);
makeBox(.46,1.84,.045,lightWood,3.08,1.02,.65);
makeBox(.46,1.84,.045,lightWood,3.58,1.02,.65);
makeSphere(.026,gold,3.26,1.04,.67);
makeSphere(.026,gold,3.40,1.04,.67);
obstacle(3.33,1.03,.40,1.05,2.05,.48);

// Single Aurora with modular neutral adult base, separate garments/hair,
// individually articulated fingers and responsive face controls.
const avatarRig=createAuroraRig(THREE);
const fidelityReport=enhanceAuroraAppearance(THREE,avatarRig,fidelity);
const eyeSensor=installAuroraEyeSensor(THREE,renderer,scene,avatarRig,()=>{});
loadAuroraGLB(THREE,avatarRig,msg)
 .then(result=>{
   updateAppearance();
   byId('metrics').textContent+=' · Skinned GLB avatar loaded';
   byId('modelStatus').textContent='Aurora 029: real skinned GLB body active, face morphs & finger bones';
 })
 .catch(error=>{
   byId('modelStatus').textContent='Aurora GLB asset unavailable; using procedural fallback ('+
     (error?.message||'asset validation failed')+')';
   console.error('Aurora 029 model load failed',error);
 });
const avatar=avatarRig.root;
avatar.position.set(5*GRID_METRES,0,10*GRID_METRES);
scene.add(avatar);
const playerBody=new CANNON.Body({
 mass:0,type:CANNON.Body.KINEMATIC,
 shape:new CANNON.Cylinder(.20,.20,1.54,12)
});
playerBody.position.set(avatar.position.x,.78,avatar.position.z);
world.addBody(playerBody);
let outfitIndex=0,hairIndex=0;
function updateAppearance(){
 const s=avatarRig.styleState();
 byId('appearance').textContent='Brown eyes, freckles · '+s.hair+
   ' · '+s.outfit+' · 10 articulated fingers';
}
function changeOutfit(){avatarRig.changeOutfit();updateAppearance();}
function changeHair(){avatarRig.changeHair();updateAppearance();}
updateAppearance();

let selected=null,objects=[],viewMode='third',focusMode='body';
const dynamic=[],clickable=[],materials=[];
// Optional external world-scene renderer, strictly read-only; no authority over the avatar.
let externalSceneLayer=null;
const externalSceneReady=import(API+'?asset=world-lessons-v1').then(m=>{
 externalSceneLayer=m.createWorldLessonRenderer(THREE,{scene,getObjects:()=>objects,api:API});
 return externalSceneLayer;
}).catch(error=>{console.warn('Optional world scene layer unavailable',error);return null;});
const sourceColors=kind=>({book:0x557c9a,toy:0xc98b9a,crayon:0xe3be5b,paper:0xf4efe1,
 furniture:0x97795c,instrument:0x7874a6,puzzle:0x73a89f,communication_screen:0x4b8295})[kind]||0x8896a3;
function disposeObjects(){
  for(const item of objects){item.mesh.removeFromParent();if(item.body)world.removeBody(item.body);}
 objects=[];dynamic.length=0;clickable.length=0;selected=null;
}
function shapeFor(info){
 const kind=String(info.kind||'toy');
 const shape=String(info.properties?.shape||'').toLowerCase();
 // Source block dimensions are simulation-grid units; each block unit
 // represents 8.5cm in this adult-scale bedroom, not a whole metre.
 let w=clamp(Number(info.width)||1,.4,1.8)*BLOCK_METRES;
 let h=clamp(Number(info.height)||1,.4,1.8)*BLOCK_METRES;
 let d=clamp(Number(info.depth)||1,.4,1.8)*BLOCK_METRES;
 if(kind==='toy'){w=.17;h=.15;d=.17;}
 if(kind==='puzzle'){w=.18;h=.045;d=.18;}
 if(kind==='instrument'){w=.23;h=.10;d=.15;}
 if(kind==='book'){w=.19;h=.025;d=.24;}
 if(kind==='paper'){w=.21;h=.004;d=.29;}
 if(kind==='crayon'){w=.015;h=.105;d=.015;}
 if(kind==='communication_screen'){w=.35;h=.23;d=.06;}
 if(kind==='furniture'){
   const label=String(info.properties?.display_name||'').toLowerCase();
   const sizes={'work table':[1.10,.72,.62],'toy chest':[.73,.50,.52],
     'bedroom door':[.065,2.03,.82],'low climbing frame':[.90,.84,.80],
     'storage cabinet':[.88,1.49,.45]};
   [w,h,d]=sizes[label]||[.75,.78,.52];
 }
 let geometry,phys;
 if(kind==='block'&&shape==='cylinder'){
   geometry=new THREE.CylinderGeometry(w/2,w/2,h,16);
   phys=new CANNON.Cylinder(w/2,w/2,h,12);
 }else if(kind==='block'&&(shape==='sphere'||shape==='ball')){
   geometry=new THREE.SphereGeometry(w/2,16,12);
   phys=new CANNON.Sphere(w/2);
 }else if(kind==='block'&&shape==='triangular_prism'){
   geometry=new THREE.CylinderGeometry(w/2,w/2,h,3);
   const v=[];
   for(const y of [-h/2,h/2])for(let i=0;i<3;i++){
     const a=i*Math.PI*2/3;
     v.push(new CANNON.Vec3(Math.cos(a)*w/2,y,Math.sin(a)*w/2));
   }
   phys=new CANNON.ConvexPolyhedron({vertices:v,
    faces:[[0,1,2],[3,5,4],[0,3,4,1],[1,4,5,2],[2,5,3,0]]});
 }else if(kind==='crayon'){
   geometry=new THREE.CylinderGeometry(w/2,w/2,h,10);
   phys=new CANNON.Cylinder(w/2,w/2,h,10);
 }else {
   geometry=kind==='block'?new RoundedBoxGeometry(w,h,d,3,Math.min(.012,w*.12)):new THREE.BoxGeometry(w,h,d);
   phys=new CANNON.Box(new CANNON.Vec3(w/2,h/2,d/2));
 }
 return {w,h,d,geometry,phys,vertical:h};
}
function renderSavedObject(info,index){
 const kind=info.kind||'toy',form=shapeFor(info);
 let col=palette[String(info.properties?.color||'').toLowerCase()]||sourceColors(kind);
 const m=kind==='block'?fidelity.paintedBlock(col):mat(col,.78);
 const mesh=new THREE.Mesh(form.geometry,m);
 mesh.castShadow=kind!=='paper';mesh.receiveShadow=true;
 const p=info.position||{};
 let x=clamp((Number(p.x)||0)*GRID_METRES,.14,ROOM_W-.14);
 let z=clamp((Number(p.y)||0)*GRID_METRES,.14,ROOM_D-.14);
 let base=clamp((Number(p.z)||0)*(kind==='block'?BLOCK_METRES:GRID_METRES),0,1.8);
 const heldOriginal=info.held_by==='aurora';
 // A held flag does not authorize us to fabricate a grip or move an object.
 // Render exactly its last recorded physical coordinate until an updated
 // original-world record arrives.
 const centerY=base+form.vertical/2;
 mesh.position.set(x,centerY,z);mesh.userData.itemId=info.id;
 scene.add(mesh);
 let mass=clamp(Number(info.mass)||.7,.10,2)*.10; // typical 70g wooden block
 // Art sheets, crayons and room furniture are positioned 3D props;
 // movable blocks, books and toys get their own collision bodies.
 const movable=['block','toy','book','puzzle','instrument'].includes(kind);
 const body=new CANNON.Body({
  mass:movable?mass:0,
  shape:form.phys,
  material:new CANNON.Material({friction:clamp(Number(info.friction)||.58,0,1),
       restitution:clamp(Number(info.restitution)||.18,0,1)})
 });
 body.position.set(x,centerY,z);
 body.allowSleep=true;body.sleepSpeedLimit=.12;body.sleepTimeLimit=1.3;
 world.addBody(body);
 const item={id:info.id,kind,mesh,body,source:info,movable,heldOriginal};
 objects.push(item);clickable.push(mesh);
 if(item.movable)dynamic.push(item);
 if(kind==='furniture')collisionFootprint.push({x,z,w:form.w,d:form.d});
}
async function loadSavedWorld(){
 msg('Loading Aurora’s actual 3D objects...');
 const response=await fetch(API,{cache:'no-store'});
 if(!response.ok)throw Error('Saved world '+response.status);
 const data=await response.json();
 if(data.run_id!=='bd873088-c812-4392-9098-ba608f3a338a')throw Error('Original Aurora identity mismatch');
 if(!Array.isArray(data.objects)||!data.room?.geometry)throw Error('Missing world data');
 disposeObjects();
 data.objects.forEach(renderSavedObject);
 const externalLayer=await externalSceneReady;
 if(externalLayer){externalLayer.sync(data);externalLayer.start();}
 const kinds=[...new Set(objects.map(o=>o.kind))];
 byId('count').textContent=objects.length+' saved objects represented in 3D; '+objects.filter(o=>o.kind==='block').length+' blocks. '+kinds.length+' object categories.';
 byId('metrics').textContent='Saved grid 26 × 18 × 4 · physical room '+ROOM_W.toFixed(1)+' × '+ROOM_D.toFixed(1)+' × '+ROOM_H.toFixed(2)+' m';
 byId('loading').style.display='none';
 msg('Original Aurora bedroom loaded · read-only spectator, waiting for her recorded motor state');
}
// Experiment 030: observable rendered pixels from actual saved geometry.
 // This API exists only on explicit laboratory URLs. The target id and shape
 // metadata are held by the benchmark collector, not provided to the model.
 // A lab camera does not simulate Aurora moving or alter original memories.
if(new URLSearchParams(window.location.search).get('visual_lab')==='030'){
  window.__aurora_visual_lab_030={
    source:'original_aurora_v2_world',
    runId:'bd873088-c812-4392-9098-ba608f3a338a',
    list:()=>objects.filter(o=>o.kind==='block').map(o=>({
      id:o.id,kind:o.kind,color:o.source.properties?.color||null,
      shape:o.source.properties?.shape||null,
      position:o.mesh.getWorldPosition(new THREE.Vector3()).toArray()
    })),
    captureEye:()=>{
      if(!spectator.retinalFrameReady())return null;
      const frame=eyeSensor.capture();
      return frame?{image:frame.jpeg,pose:frame.pose,createdAt:frame.createdAt}:null;
    },
    retinalStatus:()=>eyeSensor.retinaStatus(),
    retinalFrames:(afterSeq=0,limit=12)=>eyeSensor.retinaFrames(afterSeq,limit),
    // Only syncs the isolated renderer to Aurora's independently saved body
    // authority. No external user may choose a pose or issue a motor action.
    syncOriginalSavedBodyPose:()=>spectator.syncOriginalSavedBodyPose(),
    // Read-only optical alignment of an original motor-selected room
    // object. Only used as experiment QA; never feeds a label to her brain.
    inspectEyeTarget:(id)=>{
      const item=objects.find(o=>o.id===id);
      if(!item)throw new Error('Recorded motor target not in original world');
      const center=item.mesh.getWorldPosition(new THREE.Vector3());
      return {...eyeSensor.inspectWorldPoint(center.toArray(),item.mesh),
        source_object_id_for_evaluation_only:id};
    },
    captureRelocated:(id,angle,deltaX,deltaZ)=>{
      const o=objects.find(o=>o.id===id&&o.kind==='block');
      if(!o)throw new Error('Original room block unavailable');
      if(![angle,deltaX,deltaZ].every(Number.isFinite)||
          Math.abs(deltaX)>.85||Math.abs(deltaZ)>.85)
        throw new Error('Invalid counterfactual relocation');
      const original=o.mesh.position.clone();
      try{
        // Temporary VIRTUAL test object pose. Never touches Supabase,
        // physics body, real avatar, or original motor decisions.
        const moved=original.clone().add(new THREE.Vector3(deltaX,0,deltaZ));
        moved.x=clamp(moved.x,.35,ROOM_W-.35);
        moved.z=clamp(moved.z,.35,ROOM_D-.35);
        o.mesh.position.copy(moved);
        o.mesh.updateMatrixWorld(true);
        const observer=moved.clone().add(new THREE.Vector3(
          Math.cos(angle)*.30,.48,Math.sin(angle)*.30));
        observer.x=clamp(observer.x,.15,ROOM_W-.15);
        observer.z=clamp(observer.z,.15,ROOM_D-.15);
        observer.y=clamp(observer.y,.2,ROOM_H-.16);
        return {image:eyeSensor.captureLaboratoryView(
                    observer.toArray(),moved.toArray(),33),
                source:'counterfactual_room_geometry_relocation_not_actual_experience',
                position:moved.toArray(),observer:observer.toArray()};
      }finally{
        o.mesh.position.copy(original);
        o.mesh.updateMatrixWorld(true);
      }
    },
    captureLab:(id,angle,radius=.30,height=.48)=>{
      const o=objects.find(o=>o.id===id && o.kind==='block');
      if(!o)throw new Error('Original world block not found');
      if(![angle,radius,height].every(Number.isFinite)||radius<.24||
          radius>.90||height<.18||height>1.3)throw new Error('Invalid laboratory optics');
      const target=o.mesh.getWorldPosition(new THREE.Vector3());
      const pos=target.clone().add(new THREE.Vector3(
        Math.cos(angle)*radius,height,Math.sin(angle)*radius));
      pos.x=clamp(pos.x,.16,ROOM_W-.16);
      pos.z=clamp(pos.z,.16,ROOM_D-.16);
      pos.y=clamp(pos.y,.18,ROOM_H-.16);
      return {image:eyeSensor.captureLaboratoryView(pos.toArray(),target.toArray(),33),
              source:'rendered_3d_lab_view_not_autobiographical',
              pose:pos.toArray(),target:target.toArray()};
    }
  };
  // The stream must not report the empty starting room or default
  // avatar placement as Aurora's actual visual experience.
}
// Room geometry readiness and retina motor-pose synchronization are distinct
// dependencies. Failure to settle an eye pose must NEVER erase the real
// saved room or claim the original geometry was unavailable.
loadSavedWorld().then(()=>{
  if(!window.__aurora_visual_lab_030)return;
  let retries=0;
  const establishActualEye=async()=>{
    try{
      await spectator.syncOriginalSavedBodyPose();
      eyeSensor.startContinuousRetina();
      msg('Original saved room and native body pose verified for head-eye retina');
    }catch(error){
      retries++;
      if(retries<=3)console.warn('Original retinal authority sync',error);
      // Retrying observation is not moving her body or storing an image.
      // Fail closed: NEVER create retinal frames at an unverified pose.
      setTimeout(establishActualEye,Math.min(1500,retries*200+400));
    }
  };
  void establishActualEye();
}).catch(e=>{
  byId('loading').style.display='none';
  msg('Original bedroom objects unavailable: '+e.message);
  byId('count').textContent='The original room data is unavailable; no substitute objects were invented.';
});
// Spectator input can ONLY inspect. It cannot set avatar destinations,
 // move hands, pick blocks, trigger expressions or overwrite motor state.
const ray=new THREE.Raycaster(),pointer=new THREE.Vector2();
let pointerDown=null;
renderer.domElement.addEventListener('pointerdown',e=>{
 pointerDown={x:e.clientX,y:e.clientY};
});
renderer.domElement.addEventListener('pointerup',e=>{
 if(!pointerDown || Math.hypot(e.clientX-pointerDown.x,e.clientY-pointerDown.y)>8){
   pointerDown=null;return;
 }
 pointerDown=null;
 const rect=renderer.domElement.getBoundingClientRect();
 pointer.set((e.clientX-rect.left)/rect.width*2-1,
             -(e.clientY-rect.top)/rect.height*2+1);
 ray.setFromCamera(pointer,camera);
 const hits=ray.intersectObjects(clickable,false);
 if(!hits.length)return;
 selected=objects.find(o=>o.mesh===hits[0].object)||null;
 if(selected){
   const parts=selected.source.properties||{};
   byId('selected').textContent='Original object: '+selected.kind+
     ' · '+(parts.color||'unspecified color')+
     ' · '+(parts.shape||'unspecified shape')+
     '. No interaction command was sent.';
 }
});
const spectator=createAuroraSpectator(THREE,{
  avatarRig,avatar,playerBody,world,scene,
  getObjects:()=>objects,gridMetres:GRID_METRES,blockMetres:BLOCK_METRES,
  roomWidth:ROOM_W,roomDepth:ROOM_D,byId
});
spectator.start();
function setEyes(){
 viewMode='eye';focusMode='eyes';controls.enabled=false;
 byId('eye').classList.add('on');byId('orbit').classList.remove('on');
 msg('Actual head-eye view of Aurora’s 3D room. Visual feedback is NOT yet connected to her neural decision system.');
}
function setThird(){
 viewMode='third';focusMode='body';controls.enabled=true;
 camera.position.set(avatar.position.x+.85,1.75,Math.max(.18,avatar.position.z-2.18));
 controls.target.set(avatar.position.x,.9,avatar.position.z);controls.update();
 byId('eye').classList.remove('on');byId('orbit').classList.add('on');
 msg('Watching Aurora from third-person · body controls are disabled');
}
byId('eye').onclick=setEyes;
byId('orbit').onclick=setThird;
byId('faceClose').onclick=()=>{
 setThird();focusMode='face';
 const face=new THREE.Vector3();
 avatarRig.head.getWorldPosition(face);
 controls.target.copy(face);
 camera.position.copy(face).add(new THREE.Vector3(.20,.065,-.72));
 controls.update();msg('GLB facial close-up: follow her head while she moves.');
};
byId('handClose').onclick=()=>{
 setThird();focusMode='hand';
 const hand=new THREE.Vector3();
 avatarRig.wrists.right.getWorldPosition(hand);
 controls.target.copy(hand);
 camera.position.copy(hand).add(new THREE.Vector3(.28,.18,-.48));
 controls.update();msg('Watching Aurora’s recorded hand movement.');
};
byId('toggleControls').onclick=()=>{
 const panel=byId('controlPanel'),open=panel.classList.toggle('open');
 byId('toggleControls').setAttribute('aria-expanded',String(open));
 byId('toggleControls').textContent=open?'Close views':'Views';
};
byId('captureEyes').onclick=()=>{
 try{eyeSensor.capture();}
 catch(e){byId('eyeStatus').textContent='Visual sensor error: '+e.message;}
};
setThird();
let before=performance.now();
function loop(now){
 requestAnimationFrame(loop);
 const dt=Math.min((now-before)/1000,.045);before=now;
 spectator.tickFrame(dt);
 avatarRig.tick(dt,now);
 externalSceneLayer?.tick(now);
 if(viewMode==='eye'){
  camera.position.set(avatar.position.x-Math.sin(avatar.rotation.y)*.20,1.57,avatar.position.z-Math.cos(avatar.rotation.y)*.20);
  camera.lookAt(avatar.position.x-Math.sin(avatar.rotation.y)*2,1.55,avatar.position.z-Math.cos(avatar.rotation.y)*2);
 }else{
  const goal=new THREE.Vector3(avatar.position.x,.86,avatar.position.z);
  if(focusMode==='face')avatarRig.head.getWorldPosition(goal);
  if(focusMode==='hand')avatarRig.wrists.right.getWorldPosition(goal);
  const shift=goal.clone().sub(controls.target);
  controls.target.add(shift);camera.position.add(shift);
  controls.update();
 }
 // No second full-screen spectator render in server-side eye lab.
 // The original head-anchored retina still renders genuine room pixels.
 if(!retinaLabRenderer)renderer.render(scene,camera);
 if(!retinaLabRenderer || spectator.retinalFrameReady())eyeSensor.update(now);
}
requestAnimationFrame(loop);
window.addEventListener('resize',()=>{
 camera.aspect=window.innerWidth/window.innerHeight;camera.updateProjectionMatrix();
 renderer.setSize(window.innerWidth,window.innerHeight);
});
