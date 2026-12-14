/* Aurora 028: live Three.js rendering upgrades, not concept images.
 * All textures and geometry are generated in the browser and attached to the
 * original THREE.Scene / original Aurora rig. No new agent, no database edits.
 * Deterministic per build; graphics quality remains bounded by mobile GPUs.
 */
export function createFidelityMaterials(T){
  function seeded(seed){return()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296;};}
  const rng=seeded(280027);
  function canvasTexture(size,draw,repeat=[1,1]){
    const can=document.createElement('canvas');can.width=can.height=size;
    const ctx=can.getContext('2d',{alpha:false});draw(ctx,size,rng);
    const tex=new T.CanvasTexture(can);
    tex.wrapS=tex.wrapT=T.RepeatWrapping;
    tex.repeat.set(...repeat);tex.colorSpace=T.SRGBColorSpace;
    tex.anisotropy=4;return tex;
  }
  const wallMap=canvasTexture(256,(g,n,r)=>{
    g.fillStyle='#f3e7d7';g.fillRect(0,0,n,n);
    for(let k=0;k<7500;k++){
      let v=Math.floor(205+r()*35);
      g.fillStyle='rgba('+v+','+v+','+v+','+(.015+r()*.035)+')';
      g.fillRect(r()*n,r()*n,.7+r(),.7+r());
    }
  },[3,2]);
  const woodMap=canvasTexture(512,(g,n,r)=>{
    g.fillStyle='#d8b88e';g.fillRect(0,0,n,n);
    for(let i=0;i<38;i++){
      let y=i*n/38,offset=Math.round(r()*30);
      g.fillStyle=i%4===0?'#bb9069':'#d7b58d';
      g.globalAlpha=.2+r()*.22;
      g.fillRect(0,y,n,1+r()*2);
    }
    g.globalAlpha=1;
    for(let j=0;j<520;j++){
      let y=r()*n;g.strokeStyle='rgba(102,66,36,'+(.025+r()*.08)+')';
      g.lineWidth=.3+r()*.7;g.beginPath();
      g.moveTo(0,y);g.bezierCurveTo(130,y+r()*7-3,360,y+r()*7-3,n,y+r()*9-4);g.stroke();
    }
  },[2,3]);
  const floorMap=canvasTexture(512,(g,n,r)=>{
    g.fillStyle='#c49f7e';g.fillRect(0,0,n,n);
    for(let p=0;p<8;p++){
      const y=p*n/8;
      g.fillStyle=p%2?'#cbaa87':'#bd9776';g.fillRect(0,y,n,n/8);
      g.fillStyle='rgba(62,42,34,.33)';g.fillRect(0,y,n,1.2);
      g.fillStyle='rgba(255,235,198,.23)';g.fillRect(0,y+2,n,1);
    }
    for(let j=0;j<950;j++){
      const y=r()*n;
      g.strokeStyle='rgba(85,54,38,'+(.025+r()*.1)+')';
      g.lineWidth=.3+r()*.8;g.beginPath();
      g.moveTo(0,y);
      g.bezierCurveTo(n*.3,y+r()*11-5,n*.7,y+r()*11-5,n,y+r()*5-2);
      g.stroke();
    }
  },[2,3]);
  const knitMap=canvasTexture(256,(g,n,r)=>{
    g.fillStyle='#d8d7d4';g.fillRect(0,0,n,n);
    for(let y=0;y<n;y+=7){
      for(let x=0;x<n;x+=7){
        g.strokeStyle='#b8b9b6';g.lineWidth=1;
        g.beginPath();g.moveTo(x-1,y);
        g.quadraticCurveTo(x+4,y+3,x+2,y+7);g.stroke();
        g.strokeStyle='#f3f3ef';g.beginPath();g.moveTo(x+3,y);
        g.quadraticCurveTo(x,y+3,x+5,y+7);g.stroke();
      }
    }
  },[3,4]);
  const fabricMap=canvasTexture(256,(g,n,r)=>{
    g.fillStyle='#d0d0cb';g.fillRect(0,0,n,n);
    for(let x=0;x<n;x+=2){g.fillStyle='rgba(75,78,80,.095)';g.fillRect(x,0,.6,n);}
    for(let y=0;y<n;y+=2){g.fillStyle='rgba(255,255,255,.12)';g.fillRect(0,y,n,.6);}
  },[5,6]);
  const softRugMap=canvasTexture(256,(g,n,r)=>{
    g.fillStyle='#dfdfd9';g.fillRect(0,0,n,n);
    for(let k=0;k<22000;k++){
      const v=170+Math.floor(r()*65);
      g.fillStyle='rgba('+v+','+v+','+v+','+(r()*.2+.06)+')';
      g.fillRect(r()*n,r()*n,.8,1+r());
    }
  },[3,3]);
  const skinMap=canvasTexture(256,(g,n,r)=>{
    g.fillStyle='#fff1df';g.fillRect(0,0,n,n);
    for(let i=0;i<13000;i++){
      const x=r()*n,y=r()*n;
      g.fillStyle=(i%3?'rgba(169,110,94,.023)':'rgba(255,255,255,.038)');
      g.fillRect(x,y,.7+r(),.7+r());
    }
  });
  const paintedMap=canvasTexture(256,(g,n,r)=>{
    g.fillStyle='#f2f0e7';g.fillRect(0,0,n,n);
    for(let i=0;i<10000;i++){
      const v=200+Math.floor(r()*50);
      g.fillStyle='rgba('+v+','+v+','+v+','+(.015+r()*.045)+')';
      g.fillRect(r()*n,r()*n,1,1);
    }
  },[2,2]);
  const wall=new T.MeshStandardMaterial({color:0xffffff,map:wallMap,roughness:.95});
  const timber=new T.MeshStandardMaterial({color:0xe9d2b4,map:woodMap,roughness:.71});
  const lightTimber=new T.MeshStandardMaterial({color:0xffe5bf,map:woodMap,roughness:.63});
  const floor=new T.MeshStandardMaterial({color:0xffe5c8,map:floorMap,roughness:.7});
  function carpet(color){return new T.MeshStandardMaterial({color,map:softRugMap,roughness:1});}
  function paintedBlock(color){
    return new T.MeshStandardMaterial({color,map:paintedMap,roughness:.68,metalness:0});
  }
  function fabric(color,knit=true){
    const material=new T.MeshStandardMaterial({color,map:knit?knitMap:fabricMap,roughness:.96});
    return material;
  }
  const garden=canvasTexture(512,(g,n,r)=>{
    const sky=g.createLinearGradient(0,0,0,n);sky.addColorStop(0,'#b9c7bb');
    sky.addColorStop(.46,'#c3c5a3');sky.addColorStop(1,'#72865f');
    g.fillStyle=sky;g.fillRect(0,0,n,n);
    g.filter='blur(9px)';
    for(let k=0;k<190;k++){
      const x=r()*n,y=n*.36+r()*n*.64,rad=6+r()*29;
      g.fillStyle=['#7b946b','#899a63','#b2a86e','#6b795e','#a9ae7d'][k%5];
      g.beginPath();g.arc(x,y,rad,0,Math.PI*2);g.fill();
    }
    g.filter='none';
  });
  return {wall,timber,lightTimber,floor,carpet,paintedBlock,fabric,
    skinMap,knitMap,fabricMap,garden};
}

export function enhanceAuroraAppearance(T,rig,fx){
  const p=rig.visualParts;
  if(!p)throw new Error('Aurora 027 rig did not expose its original visual mesh references');
  const make=(color,rough=.65)=>new T.MeshStandardMaterial({color,roughness:rough});
  const skin=p.faceMat;
  skin.color.set(0xf1c7a8);skin.map=fx.skinMap;skin.roughness=.71;skin.needsUpdate=true;
  p.bodyMat.color.set(0xc5b2a8);
  p.blushMat.color.set(0xe39a7a);
  p.blushMat.opacity=.11;p.blushMat.depthWrite=false;
  p.shadowMat.color.set(0xa77363);p.shadowMat.transparent=true;
  p.shadowMat.opacity=.36;p.shadowMat.needsUpdate=true;
  p.lips.color.set(0xb66b68);p.lips.roughness=.61;

  // Soften the previous exaggerated cartoon eyes and polygonal face.
  p.skull.geometry=new T.SphereGeometry(1,56,36);
  p.skull.scale.set(.130,.172,.119);
  p.skull.position.set(0,.090,-.006);
  p.chin.scale.set(.083,.048,.077);
  p.chin.position.set(0,-.038,-.038);
  p.nose.scale.set(.015,.025,.023);
  p.nose.position.set(0,.069,-.128);
  for(let i=0;i<2;i++){
    const eye=p.eyeballs[i];
    const white=eye.children[0];
    white.scale.set(.029,.019,.014);
    const iris=p.irises[i];
    iris.scale.set(.0135,.014,.007);
    iris.position.z=-.025;
    const highlight=eye.children[2];
    if(highlight)highlight.scale.set(.0032,.0032,.0021);
    p.eyelidsTop[i].scale.set(.032,.007,.012);
    p.eyelidsBottom[i].scale.set(.031,.004,.010);
    p.brows[i].scale.set(.040,.005,.007);
    p.brows[i].material.color.set(0x593427);
    p.cheeks[i].scale.set(.031,.020,.006);
  }
  p.mouthGap.scale.set(.033,.002,.004);
  p.upperLip.scale.set(.032,.004,.005);
  p.lowerLip.scale.set(.031,.005,.005);
  p.upperLip.position.z=-.128;p.lowerLip.position.z=-.128;
  // Reset exaggerated old lip corners and create true visible lip curves.
  for(let i=0;i<2;i++){
    p.corners[i].scale.set(.006,.003,.004);p.corners[i].material=p.lips;
  }
  const browColor=make(0x58382b,.84);
  const lashColor=make(0x433027,.72);
  function tube(parent,points,radius,material,segments=18){
    const curve=new T.CatmullRomCurve3(points.map(x=>new T.Vector3(...x)));
    const mesh=new T.Mesh(new T.TubeGeometry(curve,segments,radius,5,false),material);
    parent.add(mesh);mesh.castShadow=true;return mesh;
  }
  // Eyelash and brow strands physically placed in 3D; no fixed expression image.
  for(const sign of [-1,1]){
    const bx=sign*.055;
    const sx=sign;
    for(let j=0;j<6;j++){
      const off=(j-2.5)*.010;
      tube(rig.head,[
        [bx+off,.182+Math.sin(j*.55)*.003,-.129],
        [bx+off+sx*.001,.181+Math.sin(j*.6)*.003,-.136]
      ],.0012,browColor,4);
    }
    for(let k=0;k<5;k++){
      const dx=(k-2)*.011;
      tube(rig.head,[
        [bx+dx,.134,-.149],
        [bx+dx+sx*.004,.140+(k%2)*.004,-.155]
      ],.0012,lashColor,5);
    }
    const freckles=make(0x9e6551,.97);
    for(let j=0;j<12;j++){
      const x=sx*(.064+(j%4)*.013);
      const y=.025+Math.floor(j/4)*.013+(j%2)*.003;
      const z=-.124+(j%4)*.003;
      const dot=new T.Mesh(new T.SphereGeometry(.0013+(j%3)*.0003,6,4),freckles);
      dot.position.set(x,y,z);rig.head.add(dot);
    }
  }

  // Hair is real 3D geometry with individually curved locks, NOT a printed
  // reference image or a face-billboard. Hairstyles remain replaceable.
  const h0=p.hairstyles[0];
  const colors=[0x4b2b1d,0x583420,0x70422a,0x432719,0x855332];
  const hairMat=colors.map(c=>new T.MeshStandardMaterial({
    color:c,metalness:.035,roughness:.53
  }));
  // Replace the old large helmet/bun ellipsoids.
  for(const child of [...h0.children])h0.remove(child);
  const scalp=new T.Mesh(new T.SphereGeometry(1,32,24),hairMat[0]);
  scalp.position.set(0,.199,.023);scalp.scale.set(.135,.103,.122);
  scalp.castShadow=true;h0.add(scalp);
  let seed=284811;
  const rng=()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296);
  // Rooted hair flows over the scalp, with rich highlights.
  for(let i=0;i<70;i++){
    const a=(i/70)*Math.PI*2;
    const r=.06+rng()*.07;
    const xi=Math.cos(a)*r,zi=Math.sin(a)*r;
    const col=hairMat[i%hairMat.length];
    tube(h0,[
      [Math.cos(a)*.028,.267,Math.sin(a)*.027],
      [xi*.55,.287+(rng()-.5)*.021,zi*.48],
      [xi,.235+(rng()-.5)*.04,zi]
    ],.0022+rng()*.0031,col,14);
  }
  // Bun is layered curled strands rather than a rigid sphere.
  const bun=new T.Group();bun.position.set(.014,.285,.050);h0.add(bun);
  const core=new T.Mesh(new T.SphereGeometry(1,24,16),hairMat[0]);
  core.scale.set(.089,.071,.082);bun.add(core);
  for(let i=0;i<78;i++){
    const a=rng()*Math.PI*2,ang=rng()*Math.PI*2,r=.037+rng()*.050;
    const cx=Math.cos(a)*r,cy=Math.sin(a)*r*.76,cz=Math.sin(ang)*.040;
    const len=.04+rng()*.04;
    tube(bun,[
      [cx-len*.5,cy,cz],
      [cx,cy+len*.36,cz-.016],
      [cx+len*.4,cy+len*.23,cz+.021],
      [cx+len*.6,cy-len*.18,cz+.029]
    ],.0024+rng()*.004,hairMat[i%hairMat.length],14);
  }
  // Loose spiralling curls around the face and down toward the sweater.
  for(const sign of [-1,1]){
    for(let k=0;k<5;k++){
      const x0=sign*(.097+k*.011),z0=-.064+(k%2)*.018;
      const len=.24+(k%3)*.055,pts=[];
      for(let j=0;j<23;j++){
        const t=j/22;
        const amp=.010+.005*Math.sin(t*Math.PI);
        pts.push([
          x0+amp*Math.sin(t*6.5*Math.PI+k),
          .236-len*t,
          z0+amp*Math.cos(t*6.5*Math.PI+k)
        ]);
      }
      tube(h0,pts,.0032+k*.00035,hairMat[(k+1)%hairMat.length],38);
    }
  }
  // Add volume and strand detail to the other changeable hairstyles.
  for(let v=1;v<3;v++){
    const group=p.hairstyles[v];
    for(let j=0;j<36;j++){
      const angle=(j/36)*Math.PI*2;
      const length=v===1?.24:.13;
      tube(group,[
        [Math.cos(angle)*.075,.245,Math.sin(angle)*.07],
        [Math.cos(angle)*.124,.190,Math.sin(angle)*.105],
        [Math.cos(angle)*.145,.110-length*.18,Math.sin(angle)*.115],
        [Math.cos(angle)*.128,.110-length,Math.sin(angle)*.103]
      ],.0029,hairMat[j%hairMat.length],15);
    }
  }

  // Separate garments. Replace inflated sphere-clothing silhouettes with
  // tailored procedural fabric shapes and fine knit/charcoal texture.
  function garmentLathe(points,zScale=1){
    const geometry=new T.LatheGeometry(points.map(([r,y])=>new T.Vector2(r,y)),28);
    geometry.computeVertexNormals();
    return {geometry,zScale};
  }
  const torso=garmentLathe([
    [.182,-.305],[.205,-.280],[.211,-.255],[.212,-.180],
    [.228,-.105],[.234,-.016],[.225,.09],[.211,.190],[.13,.240]
  ],.68);
  p.clothBody.geometry=torso.geometry;
  p.clothBody.position.set(0,1.17,0);
  p.clothBody.scale.set(1,1,torso.zScale);
  p.clothWaist.visible=false;
  p.clothHem.scale.set(.205,.017,.140);
  p.clothHem.position.y=.870;
  const sweaterTexture=fx.knitMap,pantsTexture=fx.fabricMap;
  p.setFabricTextures(sweaterTexture,pantsTexture);
  for(const sleeve of p.sleeveMeshes){
    const g=garmentLathe([
      [.062,-.180],[.071,-.166],[.083,-.120],[.091,-.060],
      [.098,.01],[.093,.07],[.084,.160],[.068,.182]
    ],.94);
    sleeve.geometry=g.geometry;
    sleeve.scale.set(1,1,g.zScale);
  }
  for(const leg of p.pantMeshes){
    const g=garmentLathe([
      [.103,-.205],[.120,-.189],[.126,-.150],[.118,-.080],
      [.114,.005],[.120,.092],[.116,.165],[.096,.203]
    ],.90);
    leg.geometry=g.geometry;leg.scale.set(1,1,g.zScale);
  }
  // Knit cuffs, folds and lower hems are attached to original articulated
  // arm and leg groups, so they move along with the rig.
  const cuff=make(0x2b3448,.93);
  for(const side of ['left','right']){
    const sleeve=p.sleeveMeshes[side==='left'?1:3];
    if(sleeve){
      const cuffObj=new T.Mesh(new T.TorusGeometry(.063,.011,8,32),cuff);
      cuffObj.rotation.x=Math.PI/2;cuffObj.position.y=-.161;
      sleeve.add(cuffObj);
    }
    const leg=p.pantMeshes[side==='left'?1:3];
    if(leg){
      for(let j=0;j<3;j++){
        const ring=new T.Mesh(new T.TorusGeometry(.112+(j%2)*.004,.0027,5,28),leg.material);
        ring.rotation.x=Math.PI/2;ring.position.y=-.176+j*.013;
        leg.add(ring);
      }
    }
    const ankle=rig.ankles[side];
    if(ankle){
      const sole=make(0xe8ddd0,.85),soleEdge=make(0xb48f80,.86);
      const base=new T.Mesh(new T.SphereGeometry(1,24,12),sole);
      base.scale.set(.112,.021,.163);
      base.position.set(0,-.081,-.071);ankle.add(base);base.userData.keepMaterial=true;
      p.garmentMeshes.push(base);
      for(let j=0;j<5;j++){
        const lace=new T.Mesh(new T.CylinderGeometry(.0024,.0024,.11,5),soleEdge);
        lace.rotation.z=Math.PI/2;
        lace.position.set(0,-.001-j*.004,-.102-j*.018);ankle.add(lace);lace.userData.keepMaterial=true;
        p.garmentMeshes.push(lace);
      }
    }
  }
  // Sun symbol as real 3D enamel/ribbed fabric detail; separate garment mesh.
  const gold=make(0xf5b532,.55);
  p.emblem.material=gold;p.emblem.position.set(.115,1.275,-.144);
  for(let j=0;j<8;j++){
    const a=j*Math.PI/4;
    const ray=new T.Mesh(new T.CylinderGeometry(.0018,.0018,.015,6),gold);
    ray.rotation.z=a+Math.PI/2;
    ray.position.set(.115+Math.cos(a)*.034,1.275+Math.sin(a)*.034,-.155);
    rig.root.add(ray);ray.userData.keepMaterial=true;p.garmentMeshes.push(ray);
  }
  return {materials:'procedural physically based textures',
    face:'smaller eyes, soft skin, freckle geometry, lashes and lip contours',
    hair:'150+ curved 3D strands and separate changeable styles',
    garment:'separate textured knit, trouser drape, laces and shoes',
    originalAvatarPreserved:true};
}
