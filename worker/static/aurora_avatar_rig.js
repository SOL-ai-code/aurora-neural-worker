/* Aurora 027 - neutral adult avatar and articulated facial/hand rig.
   A single procedural character. Smooth, featureless torso/pelvis, no intimate anatomy.
   Separate hairstyle and garments. All measurements are metres. This is a rig
   for the existing bedroom browser viewer, not an additional AI model.
*/
export function createAuroraRig(T) {
  const root = new T.Group();
  root.name = 'Aurora_Original_Avatar_027';
  const makeMat = (hex, roughness=.78, opacity=1) => new T.MeshStandardMaterial({
    color:hex, roughness, transparent:opacity<1, opacity
  });
  const bodyMat = makeMat(0xcbbab0,.9);
  const faceMat = makeMat(0xe7b7a0,.79);
  const handMat = faceMat;
  const shadowMat=makeMat(0x9e756b,.95);
  const brown=makeMat(0x573727,.58);
  const brownDark=makeMat(0x24191d,.53);
  const white=makeMat(0xfffaf0,.35);
  const lips=makeMat(0xad615e,.68);
  const mouthInner=makeMat(0x75474a,.91);
  const blushMat=makeMat(0xcd847e,.95,.38);
  const starMat=makeMat(0xd5aa6d,.4);
  const shoeMat=makeMat(0xe7e1d8,.82);

  const sphereGeometry = new T.SphereGeometry(1,24,18);
  function ellipsoid(parent,mat,x,y,z,a,b,c) {
    const mesh=new T.Mesh(sphereGeometry,mat);
    mesh.position.set(x,y,z);
    mesh.scale.set(a,b,c);
    mesh.castShadow=true;
    mesh.receiveShadow=true;
    parent.add(mesh);
    return mesh;
  }
  function linkGroup(parent,x,y,z,name) {
    const g=new T.Group();g.name=name;g.position.set(x,y,z);parent.add(g);return g;
  }
  function jointLine(parent,points,radius,material) {
    const curve=new T.CatmullRomCurve3(points.map(p=>new T.Vector3(...p)));
    const mesh=new T.Mesh(new T.TubeGeometry(curve,16,radius,5,false),material);
    mesh.castShadow=true;parent.add(mesh);return mesh;
  }

  // Continuous neutral mannequin silhouette: no breasts, nipples, genitalia,
  // anatomical detail, underwear texture, or skin detail on torso/pelvis.
  const pelvis=ellipsoid(root,bodyMat,0,.82,0,.185,.125,.119);
  const lowerTorso=ellipsoid(root,bodyMat,0,.99,0,.188,.22,.12);
  const upperTorso=ellipsoid(root,bodyMat,0,1.19,0,.229,.223,.132);
  ellipsoid(root,faceMat,0,1.405,0,.076,.12,.074);

  // Legs: independent hip, knee and ankle groups, not baked animations.
  const hips={},knees={},ankles={},garmentMeshes=[],pantMeshes=[];
  const clothingMat=makeMat(0x35435a,.95);
  const pantsMat=makeMat(0x50535b,.97);
  const clothBody=ellipsoid(root,clothingMat,0,1.19,0,.241,.235,.147);
  const clothWaist=ellipsoid(root,clothingMat,0,.99,0,.195,.216,.131);
  const clothHem=ellipsoid(root,clothingMat,0,.88,0,.197,.045,.139);
  const emblem=ellipsoid(root,starMat,.105,1.27,-.139,.019,.019,.006);
  garmentMeshes.push(clothBody,clothWaist,clothHem,emblem);

  for(const side of ['left','right']){
    const sign=side==='left'?-1:1;
    const hip=linkGroup(root,sign*.114,.78,0,side+'_hip');
    hips[side]=hip;
    ellipsoid(hip,bodyMat,0,-.195,0,.088,.215,.085);
    const knee=linkGroup(hip,0,-.390,0,side+'_knee');
    knees[side]=knee;
    ellipsoid(knee,bodyMat,0,0,0,.071,.069,.072);
    ellipsoid(knee,bodyMat,0,-.174,0,.074,.199,.079);
    const ankle=linkGroup(knee,0,-.340,0,side+'_ankle');
    ankles[side]=ankle;
    ellipsoid(ankle,bodyMat,0,0,0,.060,.057,.062);
    ellipsoid(ankle,bodyMat,0,-.025,-.064,.097,.065,.155);
    const pantUpper=ellipsoid(hip,pantsMat,0,-.195,0,.097,.215,.096);
    const pantLower=ellipsoid(knee,pantsMat,0,-.170,0,.087,.189,.088);
    const shoe=ellipsoid(ankle,shoeMat,0,-.032,-.071,.104,.071,.161);
    garmentMeshes.push(pantUpper,pantLower,shoe);pantMeshes.push(pantUpper,pantLower);
  }

  // Independently articulated shoulders, elbows, wrists and hands.
  const shoulders={},elbows={},wrists={},fingers={left:{},right:{}};
  const sleeveMeshes=[];
  const fingerNames=['thumb','index','middle','ring','pinky'];
  const lengths={
    thumb:[.032,.027,.022],
    index:[.036,.030,.021],
    middle:[.041,.034,.024],
    ring:[.038,.030,.022],
    pinky:[.029,.025,.019]
  };
  for(const side of ['left','right']){
    const sign=side==='left'?-1:1;
    const shoulder=linkGroup(root,sign*.236,1.330,0,side+'_shoulder');
    shoulders[side]=shoulder;
    ellipsoid(shoulder,bodyMat,0,-.154,0,.083,.184,.077);
    const sleeveUp=ellipsoid(shoulder,clothingMat,0,-.150,0,.091,.181,.083);
    const elbow=linkGroup(shoulder,0,-.315,0,side+'_elbow');
    elbows[side]=elbow;
    ellipsoid(elbow,bodyMat,0,0,0,.065,.061,.062);
    ellipsoid(elbow,bodyMat,0,-.123,0,.064,.157,.067);
    const sleeveLow=ellipsoid(elbow,clothingMat,0,-.116,0,.071,.151,.075);
    sleeveMeshes.push(sleeveUp,sleeveLow);
    const wrist=linkGroup(elbow,0,-.250,0,side+'_wrist');
    wrists[side]=wrist;
    ellipsoid(wrist,handMat,0,-.045,0,.073,.084,.033);
    ellipsoid(wrist,handMat,0,-.102,0,.068,.042,.031);

    for(const finger of fingerNames){
      const thumb=finger==='thumb';
      const index=fingerNames.indexOf(finger);
      const x=thumb?sign*.078:(index-2.5)*.027;
      const base=linkGroup(wrist,x,thumb?-.068:-.116,0,side+'_'+finger+'_knuckle');
      if(thumb){base.rotation.z=-sign*.67;}
      const fingerJoints=[base];
      const sizes=lengths[finger];
      for(let i=0;i<3;i++){
        const len=sizes[i];
        ellipsoid(fingerJoints[i],handMat,0,-len/2,0,
          thumb?.0125:(.0105-i*.0014),len*.57,thumb?.0125:(.0105-i*.0014));
        if(i<2){
          const j=linkGroup(fingerJoints[i],0,-len,0,side+'_'+finger+'_joint_'+(i+2));
          ellipsoid(j,handMat,0,0,0,.009,.009,.009);
          fingerJoints.push(j);
        }
      }
      fingers[side][finger]={base,fingerJoints,value:0,thumb};
    }
  }
  garmentMeshes.push(...sleeveMeshes);

  // Adult-proportioned recognizable face, separate from clothing and hairstyle.
  const head=linkGroup(root,0,1.455,-.005,'neck_head');
  const skull=ellipsoid(head,faceMat,0,.092,-.007,.132,.172,.130);
  const ears=[];
  for(const sign of [-1,1]){
    ears.push(ellipsoid(head,faceMat,sign*.125,.058,.005,.022,.037,.023));
  }
  const chin=ellipsoid(head,faceMat,0,-.034,-.040,.084,.050,.080);
  const nose=ellipsoid(head,faceMat,0,.070,-.129,.022,.044,.031);
  const cheeks=[];
  for(const sign of [-1,1]){
    const c=ellipsoid(head,blushMat,sign*.071,.020,-.117,.038,.025,.009);
    cheeks.push(c);
  }
  const eyeballs=[],eyelidsTop=[],eyelidsBottom=[],brows=[],corners=[],irises=[];
  for(const sign of [-1,1]){
    const eyeG=linkGroup(head,sign*.055,.115,-.115,sign<0?'left_eye':'right_eye');
    eyeballs.push(eyeG);
    ellipsoid(eyeG,white,0,0,-.014,.038,.026,.016);
    const iris=ellipsoid(eyeG,brown,0,0,-.029,.017,.017,.009);
    ellipsoid(iris,brownDark,0,0,-.55,.49,.49,.65);
    ellipsoid(eyeG,white,-.008,.008,-.041,.005,.005,.003);
    irises.push(iris);
    const top=ellipsoid(head,faceMat,sign*.055,.141,-.137,.041,.010,.016);
    eyelidsTop.push(top);
    const bot=ellipsoid(head,faceMat,sign*.055,.089,-.139,.040,.007,.013);
    eyelidsBottom.push(bot);
    const brow=ellipsoid(head,brownDark,sign*.055,.179,-.119,.044,.008,.011);
    brows.push(brow);
    corners.push(ellipsoid(head,lips,sign*.048,-.015,-.120,.012,.006,.008));
    // Small freckles stay part of identity, independent of cosmetics.
    for(let j=0;j<6;j++){
      const ox=sign*(.065+(j%3)*.014);
      const oy=.036+(Math.floor(j/3)*.014);
      ellipsoid(head,shadowMat,ox,oy,-.126+(j%3)*.007,
        .0027,.0020,.0017);
    }
  }
  const mouthGap=ellipsoid(head,mouthInner,0,-.017,-.128,.036,.003,.007);
  const upperLip=ellipsoid(head,lips,0,-.007,-.138,.035,.005,.007);
  const lowerLip=ellipsoid(head,lips,0,-.028,-.135,.033,.006,.007);

  // Hairstyles are separate removable groups. The base mesh has no hair.
  const hairRoot=linkGroup(head,0,0,0,'changeable_hair');
  const hairstyles=[];
  function newHairStyle(){const g=linkGroup(hairRoot,0,0,0,'hair_variant_'+hairstyles.length);hairstyles.push(g);return g;}
  // Original reference style: voluminous dark-brown messy bun with tendrils.
  {
    const h=newHairStyle();
    ellipsoid(h,brownDark,0,.203,.024,.145,.096,.128);
    ellipsoid(h,brown,0,.280,.040,.106,.084,.094);
    for(let i=0;i<7;i++){
      const a=i*Math.PI*2/7;
      ellipsoid(h,brown,Math.cos(a)*.068,.276+Math.sin(a)*.025,.046+Math.sin(a)*.052,
        .035,.060,.039);
    }
    for(const sign of [-1,1]){
      jointLine(h,[
        [sign*.129,.218,-.004],[sign*.146,.149,-.062],
        [sign*.139,.045,-.080],[sign*.150,-.038,-.044]
      ],.012,brown);
      jointLine(h,[
        [sign*.089,.252,-.117],[sign*.098,.206,-.125],
        [sign*.124,.144,-.104]
      ],.009,brownDark);
    }
  }
  // Loose waves.
  {
    const h=newHairStyle();
    ellipsoid(h,brownDark,0,.202,.020,.146,.103,.132);
    for(const sign of [-1,1]){
      for(let j=0;j<3;j++){
        const x=sign*(.106+j*.018);
        jointLine(h,[
          [x,.208,-.026],[x+sign*.025,.100,-.02],
          [x-sign*.009,-.045,-.015],[x+sign*.017,-.153,.006]
        ],.022-j*.003,brown);
      }
    }
  }
  // Short waves.
  {
    const h=newHairStyle();
    ellipsoid(h,brownDark,0,.196,.020,.147,.102,.137);
    for(const sign of [-1,1])for(let j=0;j<2;j++){
      jointLine(h,[
        [sign*.12,.186,-.03],[sign*.143,.080,-.04],
        [sign*.13,-.006,-.022]
      ],.018,brown);
    }
  }

  // Core identity never changes when switching wardrobe or hair style.
  const outfits=[
    {name:'navy sweater',top:0x22314a,pants:0x4a4a4f},
    {name:'forest-green sweater',top:0x55715d,pants:0x55585c},
    {name:'burgundy sweater',top:0x81495a,pants:0x474c56},
    {name:'cream cardigan',top:0xd5c4a4,pants:0x535e5d}
  ];
  let outfitIndex=0,hairIndex=0,clothed=true;
  let sweaterTexture=null, trouserTexture=null;
  function setFabricTextures(knit,cloth) {
    sweaterTexture=knit;trouserTexture=cloth;
    for(const mesh of [clothBody,clothHem,...sleeveMeshes]){
      mesh.material.map=knit;mesh.material.needsUpdate=true;
    }
    for(const mesh of pantMeshes){
      mesh.material.map=cloth;mesh.material.needsUpdate=true;
    }
  }
  const styleState=()=>({
    physical_identity:'adult neutral featureless base mesh; brown eyes and freckles',
    outfit:clothed?outfits[outfitIndex].name:'neutral base mannequin',
    hair:['messy bun','loose waves','short waves'][hairIndex],
    clothing_separate:true,hair_separate:true
  });
  function applyClothes(){
    for(const m of garmentMeshes)m.visible=clothed && m!==clothWaist;
  }
  function changeOutfit(){
    outfitIndex=(outfitIndex+1)%outfits.length;clothed=true;
    const outfit=outfits[outfitIndex];
    const top=makeMat(outfit.top,.93),pant=makeMat(outfit.pants,.96);
    if(sweaterTexture){top.map=sweaterTexture;top.needsUpdate=true;}
    if(trouserTexture){pant.map=trouserTexture;pant.needsUpdate=true;}
    for(const m of [clothBody,clothWaist,clothHem,...sleeveMeshes])m.material=top;
    for(const m of garmentMeshes){
      if(m===emblem||m===clothBody||m===clothWaist||m===clothHem||sleeveMeshes.includes(m))continue;
      if(m.material===shoeMat||m.userData?.keepMaterial)continue;
      m.material=pant;
    }
    applyClothes();
    return styleState();
  }
  function toggleClothing(){
    clothed=!clothed;applyClothes();return styleState();
  }
  function changeHair(){
    hairIndex=(hairIndex+1)%hairstyles.length;
    hairstyles.forEach((h,i)=>h.visible=i===hairIndex);
    return styleState();
  }
  hairstyles.forEach((h,i)=>h.visible=i===hairIndex);

  function setFingerCurl(side,finger,value){
    if(!fingers[side]||!fingers[side][finger])return false;
    const f=fingers[side][finger],v=Math.max(0,Math.min(1,Number(value)||0));
    f.value=v;
    f.fingerJoints.forEach((joint,i)=>{
      joint.rotation.x=v*([.84,1.12,.85][i]);
    });
    return true;
  }
  function setAllFingers(side,value){
    for(const f of fingerNames)setFingerCurl(side,f,value);
  }
  function getFingerCurl(side,finger){return fingers[side]?.[finger]?.value??0;}

  const face={blink:0,smile:.22,jaw:0,brow:0,gazeX:0,gazeY:0,cheek:.1,pucker:0,squint:0};
  const desired={...face};
  let blinkTimer=0,elapsed=0,talking=false,waving=false,expression='neutral';
  const expressions={
    neutral:{smile:.22,jaw:0,brow:0,cheek:.08,pucker:0,squint:0},
    smile:{smile:1,jaw:.04,brow:.15,cheek:.9,pucker:0,squint:.26},
    surprised:{smile:0,jaw:.76,brow:.94,cheek:0,pucker:.10,squint:0},
    thoughtful:{smile:.1,jaw:0,brow:.30,cheek:.10,pucker:.20,squint:.11}
  };
  function setExpression(name){
    if(!expressions[name])return false;
    expression=name;Object.assign(desired,expressions[name]);return true;
  }
  function facialControl(pose){
    for(const key of Object.keys(desired)){
      if(Object.hasOwn(pose,key)&&Number.isFinite(Number(pose[key]))){
        desired[key]=Math.max(key.startsWith('gaze')?-1:0,
            Math.min(1,Number(pose[key])));
      }
    }
  }
  function blink(){blinkTimer=.26;}
  function speakTest(){talking=!talking;return talking;}
  function toggleWave(){waving=!waving;return waving;}
  function setHeadPose(yaw=0,pitch=0,roll=0){
    head.rotation.set(Math.max(-.45,Math.min(.45,pitch)),
      Math.max(-.65,Math.min(.65,yaw)),
      Math.max(-.35,Math.min(.35,roll)));
  }
  function setWalkCycle(phase,active){
    for(const side of ['left','right']){
      const sign=side==='left'?1:-1;
      hips[side].rotation.x=active?sign*Math.sin(phase)*.25:hips[side].rotation.x*.83;
      knees[side].rotation.x=active?Math.max(0,sign*Math.sin(phase+.48))*.22:knees[side].rotation.x*.82;
      if(!waving||side!=='right'){
        shoulders[side].rotation.x=active?-sign*Math.sin(phase)*.20:shoulders[side].rotation.x*.86;
      }
    }
  }
  function tick(dt,now){
    elapsed+=Math.min(dt,.08);
    const alpha=Math.min(1,dt*10);
    const blinkValue=blinkTimer>0?Math.sin((.26-blinkTimer)/.26*Math.PI):0;
    blinkTimer=Math.max(0,blinkTimer-dt);
    const wanted={...desired};
    wanted.blink=Math.max(wanted.blink,blinkValue);
    if(talking)wanted.jaw=.13+.39*Math.abs(Math.sin(elapsed*9.4));
    for(const key of Object.keys(face))face[key]+=(wanted[key]-face[key])*alpha;
    eyeballs.forEach((eye,i)=>{
      const iris=irises[i];
      iris.position.x=face.gazeX*.010;
      iris.position.y=face.gazeY*.008;
      eyelidsTop[i].position.y=.140-(face.blink*.044+face.squint*.013);
      eyelidsBottom[i].position.y=.089+(face.blink*.014+face.squint*.008);
      brows[i].position.y=.179+face.brow*.020+face.smile*.004;
      brows[i].rotation.z=(i===0?-1:1)*(face.brow*.17-face.smile*.07);
      cheeks[i].position.y=.020+face.cheek*.007;
      cheeks[i].scale.x=.038*(1+face.cheek*.16);
      corners[i].position.y=-.015+face.smile*.021-face.jaw*.012;
      corners[i].position.x=(i===0?-1:1)*(.047+face.smile*.007);
    });
    chin.position.y=-.034-face.jaw*.020;
    mouthGap.scale.set(.036*(1-face.pucker*.40+face.smile*.08),
        .003+face.jaw*.019,.007);
    lowerLip.position.y=-.028-face.jaw*.030;
    upperLip.position.y=-.007+face.smile*.006;
    if(waving){
      shoulders.right.rotation.z=1.35;
      elbows.right.rotation.z=-.20;
      wrists.right.rotation.z=Math.sin(elapsed*8)*.37;
    }else{
      shoulders.right.rotation.z*=.88;
      elbows.right.rotation.z*=.88;
      wrists.right.rotation.z*=.82;
    }
  }
  return {
    root,head,hips,knees,ankles,shoulders,elbows,wrists,fingers,
    visualParts:{bodyMat,faceMat,shadowMat,blushMat,lips,skull,chin,nose,cheeks,
      eyeballs,eyelidsTop,eyelidsBottom,brows,corners,irises,mouthGap,upperLip,lowerLip,
      hairstyles,hairRoot,clothBody,clothWaist,clothHem,emblem,
      garmentMeshes,pantMeshes,sleeveMeshes,setFabricTextures},
    setExpression,facialControl,blink,speakTest,toggleWave,
    setHeadPose,setFingerCurl,setAllFingers,getFingerCurl,
    setWalkCycle,tick,changeHair,changeOutfit,toggleClothing,styleState,
    metrics:{
      approx_height_metres:1.70,
      individually_articulated_fingers:10,
      finger_joints_per_digit:3,
      poseable_finger_joints:30,
      skeletal_controllers:['hips','knees','ankles','shoulders','elbows','wrists','neck','head'],
      facial_channels:Object.keys(face),
      basis:'procedural-3d-rig-v027',
      limits:'articulated geometry with facial controls, not production skinning or neural self-awareness'
    }
  };
}
