import * as THREE from 'three';
import * as CANNON from 'cannon-es';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {Reflector} from 'three/addons/objects/Reflector.js';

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
renderer.setPixelRatio(Math.min(window.devicePixelRatio||1,1.5));
renderer.setSize(window.innerWidth,window.innerHeight);
renderer.outputColorSpace=THREE.SRGBColorSpace;
renderer.toneMapping=THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure=1.18;
renderer.shadowMap.enabled=true;
renderer.shadowMap.type=THREE.PCFSoftShadowMap;
byId('world').appendChild(renderer.domElement);
const controls=new OrbitControls(camera,renderer.domElement);
controls.target.set(ROOM_W/2,.9,ROOM_D/2);controls.maxPolarAngle=Math.PI*.49;
controls.minDistance=.65;controls.maxDistance=15;
controls.enableDamping=true;controls.dampingFactor=.08;controls.update();
scene.add(new THREE.HemisphereLight(0xf7f1e6,0x8e9faa,1.9));
const sun=new THREE.DirectionalLight(0xffedcb,2.6);
sun.position.set(2.6,7,5.1);sun.castShadow=true;sun.shadow.mapSize.set(1024,1024);
sun.shadow.camera.left=-8;sun.shadow.camera.right=8;
sun.shadow.camera.top=8;sun.shadow.camera.bottom=-8;sun.shadow.bias=-.00025;scene.add(sun);
const world=new CANNON.World({gravity:new CANNON.Vec3(0,-9.81,0)});
world.broadphase=new CANNON.SAPBroadphase(world);
world.solver.iterations=12;world.allowSleep=true;
world.defaultContactMaterial.friction=.58;world.defaultContactMaterial.restitution=.18;
const mat=(color,roughness=.86)=>new THREE.MeshStandardMaterial({color,roughness});
const cream=mat(0xf0e5d3),wood=mat(0x9b795e),lightWood=mat(0xd6b795);
const navy=mat(0x38465a),skin=mat(0xf1bb99),darkHair=mat(0x3b2527);
const gold=mat(0xb99353),glass=new THREE.MeshPhysicalMaterial({color:0xcee8f0,transparent:true,opacity:.27,roughness:.13,metalness:.1});
const palette={red:0xdb5e5a,blue:0x648fc8,yellow:0xe6c05d,green:0x72a875,orange:0xd79b67,purple:0x9989bc,teal:0x5faaa4,pink:0xce94aa,brown:0x9b7755};
const makeBox=(w,h,d,material,x,y,z,parent=scene)=>{
  const o=new THREE.Mesh(new THREE.BoxGeometry(w,h,d),material);
  o.position.set(x,y,z);o.castShadow=true;o.receiveShadow=true;parent.add(o);return o;
};
function makeSphere(radius,material,x,y,z,parent=scene) {
 const o=new THREE.Mesh(new THREE.SphereGeometry(radius,18,14),material);
 o.position.set(x,y,z);o.castShadow=true;parent.add(o);return o;
}
function obstacle(x,y,z,w,h,d) {
 const b=new CANNON.Body({mass:0,shape:new CANNON.Box(new CANNON.Vec3(w/2,h/2,d/2))});
 b.position.set(x,y,z);world.addBody(b);collisionFootprint.push({x,z,w,d});return b;
}
const floor=makeBox(ROOM_W,.08,ROOM_D,mat(0xc9b9a7),ROOM_W/2,-.08,ROOM_D/2);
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
 const o=new THREE.Mesh(new THREE.PlaneGeometry(w,d),mat(color));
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

// Procedural 3D avatar: inspired by portrait, not a generated rigged scan.
const avatar=new THREE.Group();
avatar.position.set(5*GRID_METRES,0,10*GRID_METRES);
avatar.scale.setScalar(.76); // ~1.68m tall, rather than 2.2 grid metres.
scene.add(avatar);
// Physical kinematic body for interactions with small rigid blocks.
const playerBody=new CANNON.Body({
 mass:0,type:CANNON.Body.KINEMATIC,
 shape:new CANNON.Cylinder(.19,.19,1.52,12)
});
playerBody.position.set(avatar.position.x,.76,avatar.position.z);
world.addBody(playerBody);
const leftLeg=new THREE.Group(),rightLeg=new THREE.Group();
leftLeg.position.set(-.17,.66,0);rightLeg.position.set(.17,.66,0);
avatar.add(leftLeg,rightLeg);
for(const [g,sgn] of [[leftLeg,-1],[rightLeg,1]]){
 makeBox(.22,.58,.25,navy,0,-.31,0,g);
 makeBox(.25,.13,.4,mat(0x5f5558),0,-.60,-.095,g);
}
const torso=makeSphere(.47,navy,0,1.09,0,avatar);torso.scale.set(.86,1.12,.58);
const neck=makeSphere(.13,skin,0,1.50,0,avatar);
const face=makeSphere(.272,skin,0,1.72,-.02,avatar);
face.scale.set(.95,1.14,.92);
const eyesMaterial=mat(0x65442d,.28);
for(const sign of [-1,1]){
 const eye=makeSphere(.036,eyesMaterial,.095*sign,1.75,-.258,avatar);
 eye.scale.set(.9,1.1,.60);
 makeSphere(.012,mat(0xffffff,.2),.095*sign-.008,1.763,-.285,avatar);
 for(let i=0;i<3;i++)makeSphere(.008,mat(0xbf7e62),sign*(.09+i*.028),1.65-(i%2)*.02,-.260,avatar);
}
makeSphere(.034,mat(0xc78078),0,1.612,-.261,avatar).scale.set(1.0,.18,.38);
const hairGroup=new THREE.Group();avatar.add(hairGroup);
const hairCap=makeSphere(.292,darkHair,0,1.895,.012,hairGroup);
hairCap.scale.set(1.02,.62,1.05);
const bun=makeSphere(.19,darkHair,.08,2.03,.19,hairGroup);
for(let i=0;i<4;i++){
 const t=makeSphere(.045,darkHair,(i%2?1:-1)*(.22+i*.007),1.85-i*.085,-.14,hairGroup);
 t.scale.set(.66,1.35,.83);
}
const arms=[];
for(const sign of [-1,1]){
 const joint=new THREE.Group();joint.position.set(sign*.38,1.37,0);
 avatar.add(joint);
 makeBox(.17,.62,.17,navy,sign*.025,-.33,0,joint);
 makeSphere(.085,skin,sign*.025,-.68,0,joint);
 arms.push(joint);
}
let outfitIndex=0,hairIndex=0;
const outfits=[['navy sweater',0x38465a],['forest-green sweater',0x477b66],['burgundy jacket',0x874a60],['cream cardigan',0xd7c5a5]];
function changeOutfit(){
 outfitIndex=(outfitIndex+1)%outfits.length;
 const m=mat(outfits[outfitIndex][1]);
 torso.material=m;arms.forEach(j=>j.children[0].material=m);
 updateAppearance();
}
function changeHair(){
 hairIndex=(hairIndex+1)%3;
 bun.visible=hairIndex===0;
 hairCap.scale.y=hairIndex===2?1.2:.62;
 hairGroup.children.slice(2).forEach((h,i)=>{h.scale.y=hairIndex===1?2:1.35;});
 updateAppearance();
}
function updateAppearance(){
 const names=['messy bun','loose waves','short waves'];
 byId('appearance').textContent='Brown eyes, freckles · '+names[hairIndex]+' · '+outfits[outfitIndex][0];
}
updateAppearance();

let held=null,selected=null,objects=[],viewMode='third',paused=false,target=null;
const dynamic=[],clickable=[],materials=[];
const sourceColors=kind=>({book:0x557c9a,toy:0xc98b9a,crayon:0xe3be5b,paper:0xf4efe1,
 furniture:0x97795c,instrument:0x7874a6,puzzle:0x73a89f,communication_screen:0x4b8295})[kind]||0x8896a3;
function disposeObjects(){
 if(held){held.mesh.removeFromParent();held=null;}
 for(const item of objects){item.mesh.removeFromParent();if(item.body)world.removeBody(item.body);}
 objects=[];dynamic.length=0;clickable.length=0;selected=null;
}
function shapeFor(info){
 const w=clamp(Number(info.width)||1,.08,3.8),h=clamp(Number(info.height)||1,.04,3.8),d=clamp(Number(info.depth)||1,.08,3.8);
 const kind=info.kind;const s=info.properties?.shape;
 let geometry,phys;
 if(s==='cylinder'){
  geometry=new THREE.CylinderGeometry(w/2,w/2,h,20);
  phys=new CANNON.Cylinder(w/2,w/2,h,12);
 }else if(s==='sphere'||s==='ball'){
  geometry=new THREE.SphereGeometry(w/2,14,12);phys=new CANNON.Sphere(w/2);
 }else if(s==='triangular_prism'){
  geometry=new THREE.CylinderGeometry(w*.52,w*.52,h,3);
  phys=new CANNON.Box(new CANNON.Vec3(w/2,h/2,d/2)); // documented proxy
 }else{
  geometry=new THREE.BoxGeometry(w,h,d);
  phys=new CANNON.Box(new CANNON.Vec3(w/2,h/2,d/2));
 }
 if(kind==='crayon'){
  geometry=new THREE.CylinderGeometry(.06,.06,.55,9);phys=new CANNON.Cylinder(.06,.06,.55,9);
 }
 if(kind==='paper'){
  geometry=new THREE.BoxGeometry(.8,.012,1.05);phys=new CANNON.Box(new CANNON.Vec3(.4,.006,.525));
 }
 if(kind==='book'){
  geometry=new THREE.BoxGeometry(.64,.13,.83);phys=new CANNON.Box(new CANNON.Vec3(.32,.065,.415));
 }
 if(kind==='communication_screen'){
  geometry=new THREE.BoxGeometry(1.3,.75,.12);
  phys=new CANNON.Box(new CANNON.Vec3(.65,.375,.06));
 }
 return {w,h,d,geometry,phys,vertical:kind==='crayon'?.55:kind==='paper'?.012:kind==='book'?.13:kind==='communication_screen'?.75:h};
}
function renderSavedObject(info,index){
 const kind=info.kind||'toy',form=shapeFor(info);
 let col=palette[String(info.properties?.color||'').toLowerCase()]||sourceColors(kind);
 const m=mat(col,kind==='block'?.76:.88);
 const mesh=new THREE.Mesh(form.geometry,m);
 mesh.castShadow=kind!=='paper';mesh.receiveShadow=true;
 const p=info.position||{};
 let x=clamp(Number(p.x)||0,.4,25.6);
 let z=clamp(Number(p.y)||0,.4,17.6);
 let base=clamp(Number(p.z)||0,0,3.4);
 const heldOriginal=info.held_by==='aurora';
 if(heldOriginal){x=4.1+(index%4)*.26;z=9.0; base=0;}
 const centerY=base+form.vertical/2;
 mesh.position.set(x,centerY,z);mesh.userData.itemId=info.id;
 scene.add(mesh);
 let mass=clamp(Number(info.mass)||.7,.05,10);
 // Art sheets, crayons and room furniture are positioned 3D props;
 // movable blocks, books and toys get their own collision bodies.
 const movable=['block','toy','book','puzzle','instrument'].includes(kind);
 if(heldOriginal)mass=0;
 const body=new CANNON.Body({
  mass:movable?mass:0,
  shape:form.phys,
  material:new CANNON.Material({friction:clamp(Number(info.friction)||.58,0,1),
       restitution:clamp(Number(info.restitution)||.18,0,1)})
 });
 body.position.set(x,centerY,z);
 body.allowSleep=true;body.sleepSpeedLimit=.12;body.sleepTimeLimit=1.3;
 world.addBody(body);
 const item={id:info.id,kind,mesh,body,source:info,movable:movable&&!heldOriginal,heldOriginal};
 objects.push(item);clickable.push(mesh);
 if(item.movable)dynamic.push(item);
}
function nearestBlock(){
 const candidates=objects.filter(o=>o.kind==='block'&&o.movable&&o!==held);
 candidates.sort((a,b)=>a.mesh.position.distanceToSquared(avatar.position)-b.mesh.position.distanceToSquared(avatar.position));
 const first=candidates[0];
 return first&&Math.hypot(first.mesh.position.x-avatar.position.x,first.mesh.position.z-avatar.position.z)<2.6?first:null;
}
function pick(){
 if(held){msg('Aurora is already holding a block in the sandbox.');return;}
 const item=selected&&selected.kind==='block'&&selected.movable&&Math.hypot(selected.mesh.position.x-avatar.position.x,selected.mesh.position.z-avatar.position.z)<2.6?selected:nearestBlock();
 if(!item){msg('Move closer to a block to pick it up.');return;}
 held=item;
 world.removeBody(item.body);item.movable=false;
 item.mesh.removeFromParent();avatar.add(item.mesh);
 item.mesh.position.set(.35,.98,-.55);item.mesh.rotation.set(0,0,0);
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
 item.body.velocity.set(-Math.sin(avatar.rotation.y)*.55,0,-Math.cos(avatar.rotation.y)*.55);
 item.body.wakeUp();
 item.movable=true;dynamic.push(item);held=null;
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
 byId('metrics').textContent='Tick '+data.run?.tick+' · 3D room 26 × 18 × 4';
 byId('loading').style.display='none';
 msg('3D world loaded from original Aurora · browser physics sandbox');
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
  target={x:clamp(location.x,.8,25.2),z:clamp(location.z,.8,17.2)};
  msg('Walking to selected 3D floor position (sandbox).');
 }
});
let t=0;
function walking(delta){
 let dx=(keys.has('right')?1:0)-(keys.has('left')?1:0);
 let dz=(keys.has('back')?1:0)-(keys.has('forward')?1:0);
 if(dx===0&&dz===0&&target){
  const cx=target.x-avatar.position.x,cz=target.z-avatar.position.z;
  if(Math.hypot(cx,cz)<.17)target=null;
  else {dx=cx;dz=cz;}
 }
 const speed=Math.hypot(dx,dz);
 if(speed<1e-5){arms.forEach(a=>a.rotation.x*=.86);leftLeg.rotation.x*=.86;rightLeg.rotation.x*=.86;return;}
 dx/=speed;dz/=speed;
 avatar.position.x=clamp(avatar.position.x+dx*delta*2.2,.65,25.35);
 avatar.position.z=clamp(avatar.position.z+dz*delta*2.2,.65,17.35);
 avatar.rotation.y=Math.atan2(-dx,-dz);
 t+=delta*7;
 leftLeg.rotation.x=Math.sin(t)*.30;rightLeg.rotation.x=-Math.sin(t)*.30;
 arms[0].rotation.x=-Math.sin(t)*.24;arms[1].rotation.x=Math.sin(t)*.24;
}
function setEyes(){
 viewMode='eye';controls.enabled=false;
 byId('eye').classList.add('on');byId('orbit').classList.remove('on');
 msg('First-person view through avatar eyes · not neural perception yet');
}
function setThird(){
 viewMode='third';controls.enabled=true;
 camera.position.set(avatar.position.x+6,avatar.position.y+5,avatar.position.z+8);
 controls.target.set(avatar.position.x,1,avatar.position.z);controls.update();
 byId('eye').classList.remove('on');byId('orbit').classList.add('on');
 msg('Third-person 3D view');
}
function visit(x,z,title){target={x,z};msg('Walking to '+title+' (sandbox movement).');}
byId('eye').onclick=setEyes;byId('orbit').onclick=setThird;
byId('mirror').onclick=()=>{setThird();visit(8.5,2.0,'mirror');};
byId('closet').onclick=()=>{setThird();visit(12,2.6,'wardrobe');};
byId('pick').onclick=pick;byId('drop').onclick=drop;
byId('outfit').onclick=()=>{changeOutfit();msg('Outfit changed in the 3D sandbox · not saved yet.');};
byId('hair').onclick=()=>{changeHair();msg('Hair changed in the 3D sandbox · not saved yet.');};
byId('pause').onclick=()=>{paused=!paused;byId('pause').textContent=paused?'Resume physics':'Pause physics';msg(paused?'Local physics paused':'Local physics resumed');};
byId('reset').onclick=()=>{loadSavedWorld().catch(e=>msg('Reload failed: '+e.message));};
setThird();
let before=performance.now();
function loop(now){
 requestAnimationFrame(loop);
 const dt=Math.min((now-before)/1000,.045);before=now;
 walking(dt);
 if(!paused&&first)world.step(1/60,dt,3);
 for(const item of dynamic) {
  if(!item.movable)continue;
  item.mesh.position.copy(item.body.position);
  item.mesh.quaternion.copy(item.body.quaternion);
 }
 if(viewMode==='eye'){
  camera.position.set(avatar.position.x-Math.sin(avatar.rotation.y)*.32,1.72,avatar.position.z-Math.cos(avatar.rotation.y)*.32);
  camera.lookAt(avatar.position.x-Math.sin(avatar.rotation.y)*4,1.65,avatar.position.z-Math.cos(avatar.rotation.y)*4);
 }else{
  const goal=new THREE.Vector3(avatar.position.x,1,avatar.position.z);
  const shift=goal.clone().sub(controls.target);
  controls.target.add(shift);camera.position.add(shift);
  controls.update();
 }
 renderer.render(scene,camera);
}
requestAnimationFrame(loop);
window.addEventListener('resize',()=>{
 camera.aspect=window.innerWidth/window.innerHeight;camera.updateProjectionMatrix();
 renderer.setSize(window.innerWidth,window.innerHeight);
});
