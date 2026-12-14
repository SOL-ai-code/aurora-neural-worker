import * as THREE from 'three';
import * as CANNON from 'cannon-es';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {Reflector} from 'three/addons/objects/Reflector.js';
import {createAuroraRig} from '/world3d/avatar.js';
import {loadAuroraGLB} from '/world3d/model.js';
import {createFidelityMaterials,enhanceAuroraAppearance} from '/world3d/fidelity.js';
import {RoundedBoxGeometry} from 'three/addons/geometries/RoundedBoxGeometry.js';
import {installAuroraEyeSensor} from '/world3d/eyes.js';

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
const renderer=new THREE.WebGLRenderer({antialias:true,powerPreference:'high-performance'});
renderer.setPixelRatio(Math.min(window.devicePixelRatio||1,1.7));
renderer.setSize(window.innerWidth,window.innerHeight);
renderer.outputColorSpace=THREE.SRGBColorSpace;
renderer.toneMapping=THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure=1.07;
renderer.shadowMap.enabled=true;
renderer.shadowMap.type=THREE.PCFSoftShadowMap;
byId('world').appendChild(renderer.domElement);
const controls=new OrbitControls(camera,renderer.domElement);
controls.target.set(ROOM_W/2,.9,ROOM_D/2);controls.maxPolarAngle=Math.PI*.49;
controls.minDistance=.65;controls.maxDistance=15;
controls.enableDamping=true;controls.dampingFactor=.08;controls.update();
scene.add(new THREE.HemisphereLight(0xfff6e5,0x9facb6,1.24));
const roomBounce=new THREE.PointLight(0xffd9a6,.42,7,2);
roomBounce.position.set(5.8,2.10,2.3);scene.add(roomBounce);
const sun=new THREE.DirectionalLight(0xffe6be,2.45);
sun.position.set(2.6,7,5.1);sun.castShadow=true;sun.shadow.mapSize.set(window.innerWidth>800?2048:1024,window.innerWidth>800?2048:1024);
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

let held=null,selected=null,objects=[],viewMode='third',focusMode='body',paused=false,target=null;
const dynamic=[],clickable=[],materials=[];
const sourceColors=kind=>({book:0x557c9a,toy:0xc98b9a,crayon:0xe3be5b,paper:0xf4efe1,
 furniture:0x97795c,instrument:0x7874a6,puzzle:0x73a89f,communication_screen:0x4b8295})[kind]||0x8896a3;
function disposeObjects(){
 if(held){held.mesh.removeFromParent();held=null;}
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
 // Multiple legacy entries indicate 'held'. One avatar can't hold four
 // simultaneously: physically stage them on her carpet in the viewer,
 // without modifying the recorded held_by values in Supabase.
 if(heldOriginal){x=1.65+(index%4)*.14;z=3.10;base=0;}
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
function nearestBlock(){
 const candidates=objects.filter(o=>o.kind==='block'&&o.movable&&o!==held);
 candidates.sort((a,b)=>a.mesh.position.distanceToSquared(avatar.position)-b.mesh.position.distanceToSquared(avatar.position));
 const first=candidates[0];
 return first&&Math.hypot(first.mesh.position.x-avatar.position.x,first.mesh.position.z-avatar.position.z)<.78?first:null;
}
function pick(){
 if(held){msg('Aurora is already holding a block in the sandbox.');return;}
 const item=selected&&selected.kind==='block'&&selected.movable&&Math.hypot(selected.mesh.position.x-avatar.position.x,selected.mesh.position.z-avatar.position.z)<.78?selected:nearestBlock();
 if(!item){msg('Move closer to a block to pick it up.');return;}
 held=item;
 world.removeBody(item.body);item.movable=false;
 item.mesh.removeFromParent();avatarRig.wrists.right.add(item.mesh);
 item.mesh.position.set(0,-.125,-.075);item.mesh.rotation.set(0,0,0);
 avatarRig.setAllFingers('right',.64);
 msg('Block held in sandbox · '+(item.source.properties?.color||'wooden')+' '+(item.source.properties?.shape||'block'));
}
function drop(){
 if(!held){msg('There is no block in her hand.');return;}
 const item=held;
 const p=new THREE.Vector3(),q=new THREE.Quaternion();
 item.mesh.getWorldPosition(p);item.mesh.getWorldQuaternion(q);
 item.body.position.set(p.x,p.y,p.z);
 item.body.quaternion.set(q.x,q.y,q.z,q.w);
 item.mesh.removeFromParent();scene.add(item.mesh);
 item.mesh.position.copy(p);item.mesh.quaternion.copy(q);
 world.addBody(item.body);
 item.body.velocity.set(-Math.sin(avatar.rotation.y)*.2,0,-Math.cos(avatar.rotation.y)*.2);
 item.body.wakeUp();
 item.movable=true;if(!dynamic.includes(item))dynamic.push(item);held=null;
 avatarRig.setAllFingers('right',0);
 msg('Block released · gravity and collisions are active.');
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
 const kinds=[...new Set(objects.map(o=>o.kind))];
 byId('count').textContent=objects.length+' saved objects represented in 3D; '+objects.filter(o=>o.kind==='block').length+' blocks. '+kinds.length+' object categories.';
 byId('metrics').textContent='Saved grid 26 × 18 × 4 · physical room '+ROOM_W.toFixed(1)+' × '+ROOM_D.toFixed(1)+' × '+ROOM_H.toFixed(2)+' m';
 byId('loading').style.display='none';
 msg('Enhanced real-time 3D bedroom + Aurora 028 rendering · original world objects preserved');
}
let first=false;
loadSavedWorld().then(()=>first=true).catch(e=>{
 byId('loading').style.display='none';
 msg('3D room shell loaded; saved objects unavailable ('+e.message+')');
 byId('count').textContent='The source world could not be loaded. Original objects were not invented.';
});
const keyName={ArrowUp:'forward',ArrowDown:'back',ArrowLeft:'left',ArrowRight:'right',
 w:'forward',W:'forward',s:'back',S:'back',a:'left',A:'left',d:'right',D:'right'};
const keys=new Set();
window.addEventListener('keydown',e=>{const dir=keyName[e.key];if(dir){keys.add(dir);e.preventDefault();target=null;}});
window.addEventListener('keyup',e=>{const dir=keyName[e.key];if(dir){keys.delete(dir);e.preventDefault();}});
window.addEventListener('blur',()=>keys.clear());
for(const b of document.querySelectorAll('[data-move]')){
 const k=b.dataset.move;
 b.addEventListener('pointerdown',e=>{e.preventDefault();b.setPointerCapture(e.pointerId);keys.add(k);target=null;});
 const up=e=>{e.preventDefault();keys.delete(k);};
 b.addEventListener('pointerup',up);b.addEventListener('pointercancel',up);
}
const ray=new THREE.Raycaster(),pointer=new THREE.Vector2(),plane=new THREE.Plane(new THREE.Vector3(0,1,0),0);
let down=null;
renderer.domElement.addEventListener('pointerdown',e=>{down={x:e.clientX,y:e.clientY};});
renderer.domElement.addEventListener('pointerup',e=>{
 if(!down||Math.hypot(e.clientX-down.x,e.clientY-down.y)>8){down=null;return;}
 down=null;
 const rect=renderer.domElement.getBoundingClientRect();
 pointer.set((e.clientX-rect.left)/rect.width*2-1,-(e.clientY-rect.top)/rect.height*2+1);
 ray.setFromCamera(pointer,camera);
 const hits=ray.intersectObjects(clickable,false);
 if(hits.length){
  selected=objects.find(o=>o.mesh===hits[0].object)||null;
  if(selected) {
   byId('selected').textContent='Selected: '+(selected.source.properties?.color||selected.kind)+' '+(selected.source.properties?.shape||selected.kind);
   msg('Selected original object '+selected.kind+' · '+selected.id.slice(0,8));
  }
  return;
 }
 const location=new THREE.Vector3();
 if(ray.ray.intersectPlane(plane,location)){
  target={x:clamp(location.x,.23,ROOM_W-.23),z:clamp(location.z,.23,ROOM_D-.23)};
  msg('Walking to selected 3D floor position (sandbox).');
 }
});
let t=0;
function walking(delta){
 let dx=(keys.has('right')?1:0)-(keys.has('left')?1:0);
 let dz=(keys.has('back')?1:0)-(keys.has('forward')?1:0);
 if(dx===0&&dz===0&&target){
  const cx=target.x-avatar.position.x,cz=target.z-avatar.position.z;
  if(Math.hypot(cx,cz)<.09)target=null;
  else {dx=cx;dz=cz;}
 }
 const speed=Math.hypot(dx,dz);
 if(speed<1e-5){avatarRig.setWalkCycle(t,false);return;}
 dx/=speed;dz/=speed;
 const step=delta*1.15; // comfortable 1.15 m/s walking speed
 const nx=avatar.position.x+dx*step,nz=avatar.position.z+dz*step;
 if(canStand(nx,avatar.position.z))avatar.position.x=nx;
 if(canStand(avatar.position.x,nz))avatar.position.z=nz;
 playerBody.position.set(avatar.position.x,.78,avatar.position.z);
 avatar.rotation.y=Math.atan2(-dx,-dz);
 t+=delta*7;
 avatarRig.setWalkCycle(t,true);
}
function setEyes(){
 viewMode='eye';focusMode='eyes';controls.enabled=false;
 byId('eye').classList.add('on');byId('orbit').classList.remove('on');
 msg('First-person view through avatar eyes · not neural perception yet');
}
function setThird(){
 viewMode='third';focusMode='body';controls.enabled=true;
 camera.position.set(avatar.position.x+.85,1.75,Math.max(.18,avatar.position.z-2.18));
 controls.target.set(avatar.position.x,.9,avatar.position.z);controls.update();
 byId('eye').classList.remove('on');byId('orbit').classList.add('on');
 msg('Third-person 3D view');
}
function visit(x,z,title){target={x,z};msg('Walking to '+title+' (sandbox movement).');}
byId('eye').onclick=setEyes;byId('orbit').onclick=setThird;
byId('mirror').onclick=()=>{setThird();visit(2.08,.87,'mirror');};
byId('closet').onclick=()=>{setThird();visit(3.33,1.15,'wardrobe');};
byId('pick').onclick=pick;byId('drop').onclick=drop;
byId('outfit').onclick=()=>{changeOutfit();msg('Outfit changed in the 3D sandbox · not saved yet.');};
byId('hair').onclick=()=>{changeHair();msg('Hair changed in the 3D sandbox · not saved yet.');};
byId('baseMesh').onclick=()=>{
 const s=avatarRig.toggleClothing();updateAppearance();
 msg(s.outfit==='neutral base mannequin'
   ?'Showing neutral anatomical-free base mannequin. Garments hidden, not removed from rig.'
   :'Garment layer restored.');
};
for(const [id,expression] of Object.entries({smileFace:'smile',surpriseFace:'surprised',
 thoughtfulFace:'thoughtful',neutralFace:'neutral'})){
 byId(id).onclick=()=>{avatarRig.setExpression(expression);msg('Facial expression: '+expression);};
}
byId('blinkFace').onclick=()=>{avatarRig.blink();msg('Aurora blinked.');};
byId('talkFace').onclick=()=>{
 const speaking=avatarRig.speakTest();
 byId('talkFace').textContent=speaking?'Stop jaw demo':'Speech jaw demo';
 msg(speaking?'Lip/jaw movement demonstration running (no speech audio).':'Jaw movement stopped.');
};
byId('waveHand').onclick=()=>{
 const waving=avatarRig.toggleWave();
 byId('waveHand').textContent=waving?'Stop waving':'Wave hand';
 msg(waving?'Right shoulder, elbow, wrist and hand are moving.':'Wave stopped.');
};
byId('openHand').onclick=()=>{
 const side=byId('handChoice').value;
 avatarRig.setAllFingers(side,0);msg(side+' fingers opened individually.');
};
byId('closeHand').onclick=()=>{
 const side=byId('handChoice').value;
 avatarRig.setAllFingers(side,1);msg(side+' fingers curled at their joints.');
};
byId('curlFinger').onclick=()=>{
 const side=byId('handChoice').value,finger=byId('fingerChoice').value;
 const next=avatarRig.getFingerCurl(side,finger)>.5?0:1;
 avatarRig.setFingerCurl(side,finger,next);
 msg(side+' '+finger+' · '+(next?'three joints curled':'three joints opened'));
};
for(const [id,key] of Object.entries({jawSlider:'jaw',browSlider:'brow',
 gazeXSlider:'gazeX',gazeYSlider:'gazeY',smileSlider:'smile'})){
 byId(id).addEventListener('input',e=>{
   avatarRig.facialControl({[key]:Number(e.target.value)});
 });
}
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
 controls.update();msg('Close-up of individually articulated GLB fingers.');
};
byId('toggleControls').onclick=()=>{
 const panel=byId('controlPanel');const open=panel.classList.toggle('open');
 byId('toggleControls').setAttribute('aria-expanded',String(open));
 byId('toggleControls').textContent=open?'Close controls':'Controls';
};
byId('captureEyes').onclick=()=>{
 try{eyeSensor.capture();}catch(e){byId('eyeStatus').textContent='Visual sensor error: '+e.message;}
};
byId('autoEyes').onclick=()=>eyeSensor.toggleAuto();
byId('observeEyes').onclick=()=>eyeSensor.observe();
byId('pause').onclick=()=>{paused=!paused;byId('pause').textContent=paused?'Resume physics':'Pause physics';msg(paused?'Local physics paused':'Local physics resumed');};
byId('reset').onclick=()=>{loadSavedWorld().catch(e=>msg('Reload failed: '+e.message));};
setThird();
let before=performance.now();
function loop(now){
 requestAnimationFrame(loop);
 const dt=Math.min((now-before)/1000,.045);before=now;
 walking(dt);
 avatarRig.tick(dt,now);
 if(!paused&&first)world.step(1/90,dt,5);
 for(const item of dynamic) {
  if(!item.movable)continue;
  item.mesh.position.copy(item.body.position);
  item.mesh.quaternion.copy(item.body.quaternion);
 }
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
 renderer.render(scene,camera);
 eyeSensor.update(now);
}
requestAnimationFrame(loop);
window.addEventListener('resize',()=>{
 camera.aspect=window.innerWidth/window.innerHeight;camera.updateProjectionMatrix();
 renderer.setSize(window.innerWidth,window.innerHeight);
});
