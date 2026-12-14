/* Aurora 029: GLB humanoid loader. Replaces visible primitive avatar while
 * preserving the *same* world entity, pose controller and neural camera.
 * If GLB fails validation, original procedural model remains intact.
 */
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';

export async function loadAuroraGLB(T, avatarRig, report){
 const loader=new GLTFLoader();
 const gltf=await loader.loadAsync('/world3d/aurora-v029.glb?revision=029-feathered');
 const imported=gltf.scene;
 imported.scale.setScalar(.94); // Adult proportion near 1.63m, including curly bun.
 const names={};
 imported.traverse(o=>{if(o.name)names[o.name]=o;});
 for(const req of ['Head','LeftHand','RightHand','LeftUpperArm','RightUpperArm',
  'LeftUpperLeg','RightUpperLeg','HairCurlyLocks','Aurora_Face_Skinned']){
   if(!names[req])throw new Error('Missing required GLB part '+req);
 }
 const oldMeshVisibility=[];
 avatarRig.root.traverse(o=>{if(o.isMesh){oldMeshVisibility.push([o,o.visible]);o.visible=false;}});
 imported.name='AuroraGLB_ActualSkinnedCharacter';
 avatarRig.root.add(imported);
 imported.traverse(o=>{
  if(o.isMesh){
    const softOverlay=o.name.startsWith('Blush_')||o.name==='HairBase_Replaceable';
    o.castShadow=!softOverlay;
    o.receiveShadow=!softOverlay;
    if(o.material){
      o.material.side=T.FrontSide;
      if(o.material.map) o.material.map.anisotropy=8;
    }
  }
 });
 const outfits=['navy sweater','forest-green sweater','burgundy sweater','cream cardigan'];
 const topColors=[0x30344d,0x4c715b,0x81495a,0xd3c1a0];
 const pantsColors=[0x57545c,0x515457,0x42494e,0x60666a];
 const garment=Object.values(names).filter(o=>o.isMesh &&
      (o.name.startsWith('Sweater')||o.name.includes('_SweaterSleeve_')||
       o.name.includes('_Pants_')||o.name.includes('_Sneaker')||
       o.name.includes('_ShoeLace')||o.name.includes('_SoleTrim')||
       o.name.includes('_ToeCap')||o.name.includes('SunRay')||
       o.name.includes('Golden_Sun')));
 const tops=garment.filter(o=>o.name.includes('Sweater'));
 const pants=garment.filter(o=>o.name.includes('_Pants_'));
 const hair=Object.values(names).filter(o=>o.isMesh &&
      (o.name.includes('Hair')||o.name.includes('MessyBun')));
 const morphs=[];
 imported.traverse(o=>{
   if(o.isMesh && o.morphTargetDictionary) morphs.push(o);
 });
 let clothed=true,style=0,hairStyle=0;
 let walking=false,wave=false,talking=false;
 let blinkClock=0,elapsed=0;
 const fingerPos={left:{},right:{}};
 let desired={smile:.17,jawOpen:0,blinkLeft:0,blinkRight:0,browUp:0};
 let actual={...desired};
 function putMorph(name,value){
  for(const mesh of morphs){
    const idx=mesh.morphTargetDictionary?.[name];
    if(idx!==undefined)mesh.morphTargetInfluences[idx]=value;
  }
 }
 function setAllMorph(values){Object.assign(desired,values);}
 function applyClothes(){
  for(const mesh of garment)mesh.visible=clothed;
 }
 function setOutfit(){
  for(const mesh of tops){
    const base=mesh.material?.clone();
    if(!base)continue;
    base.color.setHex(topColors[style]);mesh.material=base;
  }
  for(const mesh of pants){
    const base=mesh.material?.clone();
    if(!base)continue;
    base.color.setHex(pantsColors[style]);mesh.material=base;
  }
  applyClothes();
 }
 function changeOutfit(){style=(style+1)%outfits.length;clothed=true;setOutfit();return styleState();}
 function toggleClothing(){clothed=!clothed;applyClothes();return styleState();}
 function applyHair(){
  const bunParts=Object.values(names).filter(o=>o.name.startsWith('MessyBun_'));
  for(const b of bunParts)b.visible=hairStyle===0||hairStyle===2;
  // Morph-driven 3D hair in bind-space must not scale individual world-space
  // meshes or it will detach them from Aurora's skull. Only swap variants.
  const highlights=names.HairHighlights;
  if(highlights)highlights.visible=true;
 }
 function changeHair(){hairStyle=(hairStyle+1)%3;applyHair();return styleState();}
 function styleState(){
  return {physical_identity:'Aurora skinned GLB • original run',
   outfit:clothed?outfits[style]:'featureless base mannequin',
   hair:['curly messy bun','long loose curls','shorter curly bun'][hairStyle],
   clothing_separate:true,hair_separate:true};
 }
 function setFingerCurl(side,finger,value){
  const f=side==='left'?'Left':'Right';
  const n=finger.charAt(0).toUpperCase()+finger.slice(1);
  const v=Math.max(0,Math.min(1,Number(value)||0));
  for(let k=1;k<=3;k++){
    const bone=names[f+n+k];
    if(!bone)return false;
    bone.rotation.x=v*(k===2?1.03:.76);
  }
  fingerPos[side][finger]=v;return true;
 }
 function setAllFingers(side,value){
  for(const name of ['thumb','index','middle','ring','pinky'])setFingerCurl(side,name,value);
 }
 function getFingerCurl(side,finger){return fingerPos?.[side]?.[finger]||0;}
 function setExpression(expression){
  const moods={
    neutral:{smile:.17,jawOpen:0,browUp:0},
    smile:{smile:.95,jawOpen:.06,browUp:.12},
    surprised:{smile:0,jawOpen:.7,browUp:.78},
    thoughtful:{smile:.05,jawOpen:0,browUp:.22}
  };
  if(!moods[expression])return false;
  setAllMorph(moods[expression]);return true;
 }
 let gazeX=0,gazeY=0;
 function facialControl(pose){
  if(pose.smile!==undefined)setAllMorph({smile:Math.max(0,Math.min(1,+pose.smile||0))});
  if(pose.jaw!==undefined)setAllMorph({jawOpen:Math.max(0,Math.min(1,+pose.jaw||0))});
  if(pose.brow!==undefined)setAllMorph({browUp:Math.max(0,Math.min(1,+pose.brow||0))});
  if(pose.gazeX!==undefined)gazeX=Math.max(-1,Math.min(1,Number(pose.gazeX)||0));
  if(pose.gazeY!==undefined)gazeY=Math.max(-1,Math.min(1,Number(pose.gazeY)||0));
  for(const side of ['Left','Right']){
    for(const part of ['Iris_Brown','Pupil','EyeCatchlight']){
      const mesh=names[side+'_'+part];
      if(mesh){mesh.position.x=gazeX*.007;mesh.position.y=gazeY*.004;}
    }
  }
 }
 function blink(){blinkClock=.19;}
 function speakTest(){talking=!talking;return talking;}
 function toggleWave(){wave=!wave;return wave;}
 function setHeadPose(yaw=0,pitch=0,roll=0){
  const b=names.Head;
  b.rotation.set(Math.max(-.40,Math.min(.40,pitch)),Math.max(-.6,Math.min(.6,yaw)),
    Math.max(-.3,Math.min(.3,roll)));
 }
 function setWalkCycle(phase,active){
  walking=active;
  for(const side of ['Left','Right']){
    const sg=side==='Left'?1:-1;
    const thigh=names[side+'UpperLeg'];
    const shin=names[side+'LowerLeg'];
    const arm=names[side+'UpperArm'];
    if(thigh)thigh.rotation.x=active?sg*Math.sin(phase)*.29:thigh.rotation.x*.80;
    if(shin)shin.rotation.x=active?Math.max(0,sg*Math.sin(phase+.3))*.22:shin.rotation.x*.80;
    if(arm && !(side==='Right'&&wave))
      arm.rotation.x=active?-sg*Math.sin(phase)*.23:arm.rotation.x*.84;
  }
 }
 function tick(dt){
  elapsed+=Math.min(dt,.06);
  const alpha=Math.min(1,dt*12);
  const current={...desired};
  if(blinkClock>0){
    current.blinkLeft=current.blinkRight=Math.sin(
       ((.19-blinkClock)/.19)*Math.PI);
    blinkClock=Math.max(0,blinkClock-dt);
  }
  if(talking)current.jawOpen=.16+.32*Math.abs(Math.sin(elapsed*9));
  for(const key of Object.keys(actual)){
    actual[key]+=(current[key]-actual[key])*alpha;
    putMorph(key,actual[key]);
  }
  const right=names.RightUpperArm;
  if(right){
    if(wave){right.rotation.z=1.05;names.RightLowerArm.rotation.z=-.4;
      names.RightHand.rotation.z=Math.sin(elapsed*7.4)*.21;}
    else{right.rotation.z*=.85;names.RightLowerArm.rotation.z*=.84;
      names.RightHand.rotation.z*=.83;}
  }
 }
 // Joint poses originate from her original Supabase avatar_body_joints.
 // This is a renderer, not a new action planner, scripted actor, or manual IK.
 function applyRecordedJoints(joints){
  if(!Array.isArray(joints))return false;
  const byKey=new Map(joints.filter(j=>j&&typeof j.joint_key==='string')
    .map(j=>[j.joint_key,j.current_pose||{}]));
  const deg=x=>Math.max(-145,Math.min(145,Number(x)||0))*Math.PI/180;
  const mapping=[
    ['neck','Neck'],
    ['left_shoulder','LeftUpperArm'],['right_shoulder','RightUpperArm'],
    ['left_wrist','LeftHand'],['right_wrist','RightHand'],
    ['left_hip','LeftUpperLeg'],['right_hip','RightUpperLeg'],
    ['left_ankle','LeftFoot'],['right_ankle','RightFoot']
  ];
  for(const [original,bone] of mapping){
    const pose=byKey.get(original),node=names[bone];
    if(!pose||!node)continue;
    if(Number.isFinite(Number(pose.pitch)))node.rotation.x=deg(pose.pitch);
    if(Number.isFinite(Number(pose.yaw)))node.rotation.y=deg(pose.yaw);
    if(Number.isFinite(Number(pose.roll)))node.rotation.z=deg(pose.roll);
  }
  for(const side of ['left','right']){
    const capital=side==='left'?'Left':'Right';
    const elbow=byKey.get(side+'_elbow');
    if(elbow&&Number.isFinite(Number(elbow.angle))){
      const node=names[capital+'LowerArm'];
      if(node)node.rotation.x=Math.max(0,Math.min(Math.PI,
        (180-Number(elbow.angle))*Math.PI/180));
    }
    const knee=byKey.get(side+'_knee');
    if(knee&&Number.isFinite(Number(knee.angle))){
      const node=names[capital+'LowerLeg'];
      if(node)node.rotation.x=Math.max(0,Math.min(Math.PI*.8,
        Number(knee.angle)*Math.PI/180));
    }
    const hand=byKey.get(side+'_hand');
    if(hand&&Number.isFinite(Number(hand.grip))){
      const curl=Math.max(0,Math.min(1,Number(hand.grip)));
      setAllFingers(side,curl);
    }
  }
  return true;
 }
 // Install controls onto the SAME Aurora rig facade. Original root and
 // neural eye sensor references continue pointing at one Aurora.
 Object.assign(avatarRig,{
   head:names.Head,
   wrists:{left:names.LeftHand,right:names.RightHand},
   applyRecordedJoints,
   setWalkCycle,setFingerCurl,setAllFingers,getFingerCurl,
   setExpression,facialControl,blink,speakTest,toggleWave,
   setHeadPose,tick,changeOutfit,toggleClothing,changeHair,styleState,
   eyeOffset:new T.Vector3(0,.007,-.144),
   metrics:{
     basis:'skinned-GLB-v029', boneNames:Object.keys(names).length,
     morphTargets:['smile','jawOpen','blinkLeft','blinkRight','browUp'],
     clothingSeparate:true,hairSeparate:true}
 });
 // Make the new model visible only after bones/materials are validated.
 setOutfit();applyHair();putMorph('smile',actual.smile);
 report?.('Real skinned Aurora GLB loaded; original neural world and memory preserved.');
 return {ok:true,rig:avatarRig,model:imported,
         skinnedMeshes:Object.values(names).filter(o=>o.isSkinnedMesh).length,
         morphMeshes:morphs.length};
}
