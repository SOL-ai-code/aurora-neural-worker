"""Aurora 029 – standalone GLB character asset, built entirely from 3D geometry.
The same original Aurora is preserved: this module only creates a skinned,
editable visual representation. The base body has no intimate anatomy.
No external image generation, remote models, database writes, or new agent.
"""
from __future__ import annotations

import io
import json
import math
import struct
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw

def unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / max(1e-8, np.linalg.norm(v))

class Model:
    def __init__(self):
        self.blob = bytearray()
        self.gl = dict(asset={"version": "2.0", "generator": "Aurora-029 GLB Character Builder"},
            scene=0, scenes=[{"nodes": []}], nodes=[], meshes=[], skins=[],
            accessors=[], bufferViews=[], buffers=[], materials=[], textures=[],
            images=[], samplers=[{"magFilter":9729,"minFilter":9987,"wrapS":10497,"wrapT":10497}])
        self.joint_ids = {}
        self.bind = {}
        self.bone_index = {}
        self.nodes = self.gl["nodes"]
        self.morphs = ["smile", "jawOpen", "blinkLeft", "blinkRight", "browUp"]

    def chunk(self, data, target=None):
        while len(self.blob) % 4:
            self.blob.append(0)
        off = len(self.blob)
        self.blob.extend(data)
        v = {"buffer":0,"byteOffset":off,"byteLength":len(data)}
        if target: v["target"] = target
        self.gl["bufferViews"].append(v)
        return len(self.gl["bufferViews"])-1

    def accessor(self, arr, typ, target=None, bounds=False):
        arr = np.ascontiguousarray(arr)
        code = {np.dtype("float32"):5126,np.dtype("uint16"):5123,
                np.dtype("uint32"):5125,np.dtype("uint8"):5121}[arr.dtype]
        bv = self.chunk(arr.tobytes(),target)
        a = {"bufferView":bv, "componentType":code, "count":len(arr), "type":typ}
        if bounds:
            a["min"]=arr.min(axis=0).astype(float).tolist()
            a["max"]=arr.max(axis=0).astype(float).tolist()
        self.gl["accessors"].append(a)
        return len(self.gl["accessors"])-1

    def material(self,name,hexcolor,rough=.82, texture=None):
        v = tuple(int(hexcolor[j:j+2],16)/255 for j in (0,2,4))
        pbr={"baseColorFactor":[*v,1.],"metallicFactor":0.,"roughnessFactor":rough}
        if texture is not None: pbr["baseColorTexture"]={"index":texture}
        self.gl["materials"].append({"name":name,"pbrMetallicRoughness":pbr,
             "doubleSided": True})
        return len(self.gl["materials"])-1

    def knit_texture(self):
        im=Image.new("RGB",(256,256),(225,224,219))
        dr=ImageDraw.Draw(im)
        for y in range(0,256,8):
            for x in range(0,256,8):
                dr.arc((x,y,x+7,y+8), 22,160,fill=(161,162,165),width=1)
                dr.arc((x,y,x+7,y+8), 208,335,fill=(253,251,242),width=1)
        out=io.BytesIO();im.save(out,format="PNG",optimize=True)
        bv=self.chunk(out.getvalue())
        self.gl["images"].append({"bufferView":bv,"mimeType":"image/png"})
        self.gl["textures"].append({"source":0,"sampler":0})
        return 0

    def skeleton(self):
        # World-space joint bind origins, with conventional humanoid names.
        bones=[
          ("Hips",None,(0,.84,0)), ("Spine","Hips",(0,1.05,0)),
          ("Chest","Spine",(0,1.25,0)),("Neck","Chest",(0,1.405,0)),
          ("Head","Neck",(0,1.53,0)),
        ]
        for side,sign in (("Left",-1),("Right",1)):
            bones.extend([
              (side+"UpperArm","Chest",(sign*.238,1.318,0)),
              (side+"LowerArm",side+"UpperArm",(sign*.333,1.052,0)),
              (side+"Hand",side+"LowerArm",(sign*.360,.817,0)),
              (side+"UpperLeg","Hips",(sign*.117,.769,0)),
              (side+"LowerLeg",side+"UpperLeg",(sign*.125,.426,0)),
              (side+"Foot",side+"LowerLeg",(sign*.124,.095,-.012)),
            ])
            for fi,fname in enumerate(("Thumb","Index","Middle","Ring","Pinky")):
                ix=fi-2
                x=sign*(.361+ix*.018)
                y=.732 if fname!="Thumb" else .778
                for k in range(3):
                    px=x+sign*(k*.004 if fname=="Thumb" else 0)
                    bones.append((side+fname+str(k+1),
                      side+"Hand" if k==0 else side+fname+str(k),
                      (px,y-k*.025, -.008-k*.006 if fname=="Thumb" else 0)))
        for name,parent,pos in bones:
            i=len(self.nodes)
            p=self.bind.get(parent,(0,0,0))
            self.nodes.append({"name":name,
                "translation":[pos[j]-p[j] for j in range(3)],
                "children":[]})
            self.joint_ids[name]=i
            self.bone_index[name]=len(self.bone_index)
            self.bind[name]=pos
        for name,parent,_ in bones:
            if parent is not None:self.nodes[self.joint_ids[parent]]["children"].append(self.joint_ids[name])
        self.gl["scenes"][0]["nodes"].append(self.joint_ids["Hips"])
        ib=[]
        for name,_,_ in bones:
            x,y,z=self.bind[name]
            m=np.eye(4,dtype=np.float32)
            m[0,3]=-x;m[1,3]=-y;m[2,3]=-z
            ib.append(m.flatten(order="F"))
        acc=self.accessor(np.asarray(ib,dtype=np.float32),"MAT4")
        self.gl["skins"].append({"name":"AuroraHumanoidSkin",
             "inverseBindMatrices":acc,"joints":[self.joint_ids[b[0]] for b in bones],
             "skeleton":self.joint_ids["Hips"]})

    def mesh(self,name,v,faces,*args,mat=None,one_bone=None,weights=None,uv=None,morph=None):
        # Allows both (v,faces,uv,mat=...) and (v,faces,mat,uv=...).
        if args:
            if len(args)!=1: raise ValueError("Unexpected mesh arguments")
            if mat is None: mat=args[0]
            elif uv is None: uv=args[0]
        if mat is None: raise ValueError("Missing material")
        v=np.asarray(v,dtype=np.float32)
        faces=np.asarray(faces,dtype=np.uint32).reshape((-1,3))
        n=np.zeros_like(v)
        tri=v[faces]
        fn=np.cross(tri[:,1,:]-tri[:,0,:],tri[:,2,:]-tri[:,0,:])
        for j in range(3):np.add.at(n,faces[:,j],fn)
        nlen=np.linalg.norm(n,axis=1,keepdims=True)
        n=n/np.maximum(nlen,1e-8)
        if uv is None:uv=np.zeros((len(v),2),dtype=np.float32)
        else:uv=np.asarray(uv,dtype=np.float32)
        if weights:
            jj,ww=weights
        elif one_bone:
            jj=np.zeros((len(v),4),dtype=np.uint16)
            ww=np.zeros((len(v),4),dtype=np.float32)
            jj[:,0]=self.bone_index[one_bone];ww[:,0]=1
        else:
            jj=np.zeros((len(v),4),dtype=np.uint16)
            ww=np.zeros((len(v),4),dtype=np.float32)
            jj[:,0]=0;ww[:,0]=1
        attrs={"POSITION":self.accessor(v,"VEC3",34962,True),
          "NORMAL":self.accessor(n,"VEC3",34962),
          "TEXCOORD_0":self.accessor(uv,"VEC2",34962),
          "JOINTS_0":self.accessor(jj,"VEC4",34962),
          "WEIGHTS_0":self.accessor(ww,"VEC4",34962)}
        primitive={"attributes":attrs,"indices":self.accessor(faces.reshape(-1),"SCALAR",34963),
                   "material":mat,"mode":4}
        glmesh={"name":name,"primitives":[primitive]}
        if morph:
            targets=[]
            for key in self.morphs:
                delta=np.asarray(morph.get(key,np.zeros_like(v)),dtype=np.float32)
                targets.append({"POSITION":self.accessor(delta,"VEC3",34962)})
            primitive["targets"]=targets
            glmesh["weights"]=[0.]*len(self.morphs)
            glmesh["extras"]={"targetNames":self.morphs}
        i=len(self.gl["meshes"]);self.gl["meshes"].append(glmesh)
        node={"name":name,"mesh":i,"skin":0}
        ni=len(self.nodes);self.nodes.append(node)
        self.gl["scenes"][0]["nodes"].append(ni)
        return ni

    def limb_weights(self, vertices, names, mids):
        """Blend between adjacent joints through the physical elbow/knee/wrist.
        Produces smooth deformation instead of rotating a rigid arm/leg shell.
        mids: [elbow_y, wrist_y] or [knee_y, ankle_y].
        """
        jj=np.zeros((len(vertices),4),np.uint16)
        ww=np.zeros((len(vertices),4),np.float32)
        id0,id1,id2=(self.bone_index[n] for n in names)
        upper,lower=mids
        for i,v in enumerate(vertices):
            y=float(v[1])
            # 14cm transition at elbow/knee, 10cm at wrist/ankle.
            w1=max(0.,min(1.,(upper+.07-y)/.14))
            w2=max(0.,min(1.,(lower+.05-y)/.10))
            a=1-w1
            b=w1*(1-w2)
            c=w1*w2
            jj[i,:3]=[id0,id1,id2]
            ww[i,:3]=[a,b,c]
            tot=float(sum(ww[i,:]))
            if tot>1e-7:ww[i,:]/=tot
            else:ww[i,0]=1.
        return jj,ww

    def finish(self):
        self.gl["buffers"]=[{"byteLength":len(self.blob)}]
        raw=json.dumps(self.gl,separators=(",",":")).encode("utf8")
        raw+=b" " * ((-len(raw))%4)
        while len(self.blob)%4:self.blob.append(0)
        payload=bytes(self.blob)
        length=12+8+len(raw)+8+len(payload)
        return b"glTF"+struct.pack("<II",2,length)+struct.pack("<I4s",len(raw),b"JSON")+raw+struct.pack("<I4s",len(payload),b"BIN\x00")+payload

def rings(points,n=28,wobble=0.):
    """Smooth closed, approximately elliptical Y-axis loft."""
    v=[];uv=[];f=[]
    for j,p in enumerate(points):
        x,y,z,rx,rz=p
        for i in range(n):
            a=2*math.pi*i/n
            fold=1+wobble*math.sin(7*a+j*1.4)
            v.append((x+rx*math.cos(a)*fold,y,z+rz*math.sin(a)*fold))
            uv.append((i/(n-1),j/max(1,len(points)-1)))
    for j in range(len(points)-1):
        for i in range(n):
            a=j*n+i;b=j*n+(i+1)%n
            c=(j+1)*n+i;d=(j+1)*n+(i+1)%n
            f += [(a,c,b),(b,c,d)]
    return np.asarray(v,np.float32),np.asarray(f,np.uint32),np.asarray(uv,np.float32)

def ball(center,scale,lat=12,lon=20):
    v=[];f=[];uv=[]
    for j in range(lat+1):
        t=math.pi*j/lat
        for i in range(lon):
            a=2*math.pi*i/lon
            v.append([center[0]+scale[0]*math.sin(t)*math.cos(a),
                      center[1]+scale[1]*math.cos(t),
                      center[2]+scale[2]*math.sin(t)*math.sin(a)])
            uv.append([i/lon,j/lat])
    for j in range(lat):
        for i in range(lon):
            a=j*lon+i;b=j*lon+(i+1)%lon;c=(j+1)*lon+i;d=(j+1)*lon+(i+1)%lon
            f.extend([(a,b,c),(b,d,c)])
    return v,f,uv

def combine(parts):
    v=[];f=[];uv=[]
    for ps,pf,pu in parts:
        start=len(v);v.extend(ps);uv.extend(pu)
        f.extend([[start+a,start+b,start+c] for a,b,c in pf])
    return np.asarray(v,np.float32),np.asarray(f,np.uint32),np.asarray(uv,np.float32)

def path_tube(points,r=.006,faces=5):
    pts=np.asarray(points,dtype=np.float32)
    v=[];uv=[];ind=[]
    for j,p in enumerate(pts):
        tangent=unit(pts[min(j+1,len(pts)-1)]-pts[max(0,j-1)])
        across=np.cross(tangent,np.array([0,0,1],np.float32))
        if np.linalg.norm(across)<.08:across=np.cross(tangent,[0,1,0])
        across=unit(across);up=unit(np.cross(tangent,across))
        for k in range(faces):
            a=k*math.pi*2/faces
            v.append(p+r*(math.cos(a)*across+math.sin(a)*up))
            uv.append((k/faces,j/max(1,len(pts)-1)))
    for j in range(len(pts)-1):
        for k in range(faces):
            a=j*faces+k;b=j*faces+(k+1)%faces
            c=(j+1)*faces+k;d=(j+1)*faces+(k+1)%faces
            ind.extend(((a,c,b),(b,c,d)))
    return v,ind,uv

def make_avatar_glb():
    m=Model()
    m.skeleton()
    tex=m.knit_texture()
    mats={
      "skin":m.material("Warm skin • core", "F1C7A8",.76),
      "skinneutral":m.material("Anatomically neutral body", "C9B9B0",.9),
      "hair":m.material("Dark chestnut wavy hair","4B2B1D",.53),
      "hairhilite":m.material("Warm curly highlights","744329",.49),
      "eye":m.material("Brown iris","6B3E2E",.32),
      "black":m.material("Pupil and lashes","21181B",.37),
      "white":m.material("Eye whites","FEF9EF",.27),
      "lips":m.material("Natural rosy lips","B67170",.77),
      "freckles":m.material("Warm freckles","A86B58",1.),
      "navy":m.material("Interchangeable navy knit sweater","22314A",.95,tex),
      "charcoal":m.material("Interchangeable charcoal relaxed trousers","4A4A4F",.97),
      "sole":m.material("Cream sneakers","F4EFE6",.8),
      "lace":m.material("Canvas laces","E7DBC5",.9),
      "gold":m.material("Sun emblem","F5B532",.72),
    }
    def put(name,geom,material,bone):
        m.mesh(name,*geom,mat=material,one_bone=bone)
    # Base mesh is anatomically neutral; every garment has its own separate mesh.
    torso=[
      (0,.79,.0,.17,.12),(0,.86,.0,.19,.13),
      (0,.98,.0,.175,.122),(0,1.10,0,.185,.13),
      (0,1.23,0,.218,.144),(0,1.34,0,.175,.117),
      (0,1.365,0,.071,.075)
    ]
    m.mesh("Aurora_Base_Torso",*rings(torso),mat=mats["skinneutral"],one_bone="Chest")
    put("Aurora_Neck",ball((0,1.395,0),(.073,.083,.073)),mats["skin"],"Neck")
    # Legs are multiple continuous, smoothly tapered shape components, under clothes.
    for side,sgn in (("Left",-1),("Right",1)):
        x=sgn*.122
        leg=[(x,.03,0,.064,.075),(x,.15,.012,.073,.076),
             (x,.31,.015,.084,.077),(x,.45,0,.077,.09),
             (x,.60,0,.090,.10),(x,.78,0,.10,.103)]
        leg_geom=rings(leg)
        m.mesh(side+"_Base_Leg",*leg_geom,mat=mats["skinneutral"],
               weights=m.limb_weights(leg_geom[0],
                 [side+"UpperLeg",side+"LowerLeg",side+"Foot"],[.426,.095]))
        arm=[(sgn*.364,.78,0,.052,.060),(sgn*.35,.92,0,.066,.065),
             (sgn*.326,1.075,0,.073,.074),
             (sgn*.27,1.21,0,.087,.082),(sgn*.22,1.33,0,.087,.08)]
        arm_geom=rings(arm)
        m.mesh(side+"_Base_Arm",*arm_geom,mat=mats["skin"],
               weights=m.limb_weights(arm_geom[0],
                 [side+"UpperArm",side+"LowerArm",side+"Hand"],[1.052,.817]))
        put(side+"_HandPalm",ball((sgn*.367,.760,-.004),(.067,.075,.028)),
            mats["skin"],side+"Hand")
        for k,finger in enumerate(("Thumb","Index","Middle","Ring","Pinky")):
            x2=sgn*(.365+(k-2)*.017)
            for section in range(3):
                y0=.730-section*.025
                aa=(x2+sgn*section*.004 if finger=="Thumb" else x2)
                path=[(aa,y0-j*.008,-.003-j*.002) for j in range(4)]
                put(side+finger+"_Digit"+str(section+1),
                    path_tube(path,.0092-section*.0012,8),
                    mats["skin"],side+finger+str(section+1))
        # Separate baggy charcoal pants – usable as independent outfit objects.
        trouser=[
          (x,.05,.014,.096,.099),(x,.10,.010,.123,.116),
          (x,.18,0,.119,.109),(x,.30,0,.107,.102),
          (x,.43,0,.112,.110),(x,.57,0,.119,.117),
          (x,.74,0,.131,.129),(x,.85,0,.12,.10)
        ]
        pant_geom=rings(trouser,32,.015)
        m.mesh(side+"_Pants_Charcoal",*pant_geom,
               mat=mats["charcoal"],weights=m.limb_weights(pant_geom[0],
               [side+"UpperLeg",side+"LowerLeg",side+"Foot"],[.426,.095]))
        m.mesh(side+"_Sneaker",*ball((x,.07,-.094),(.112,.067,.167)),
               mat=mats["sole"],one_bone=side+"Foot")
        for j in range(5):
            path=[(x-.036,.123-j*.009,-.105-j*.015),
                  (x+.036,.123-j*.009,-.105-j*.015)]
            m.mesh(side+"_ShoeLace"+str(j),*path_tube(path,.0017),
                   mat=mats["lace"],one_bone=side+"Foot")
        # Sweater sleeve separate skinned object.
        sleeve=[
          (sgn*.36,.79,0,.083,.081),(sgn*.35,.85,0,.08,.080),
          (sgn*.345,.90,0,.090,.088),(sgn*.33,1.02,0,.099,.102),
          (sgn*.30,1.14,0,.109,.109),(sgn*.255,1.29,0,.111,.110),
          (sgn*.22,1.34,0,.091,.097)
        ]
        sleeve_geom=rings(sleeve,32,.02)
        m.mesh(side+"_SweaterSleeve_Navy",*sleeve_geom,
            mat=mats["navy"],weights=m.limb_weights(sleeve_geom[0],
            [side+"UpperArm",side+"LowerArm",side+"Hand"],[1.052,.817]))
    # Oversized navy torso knit with hem and collar, separate material.
    sweater=[
       (0,.850,0,.225,.160),(0,.865,0,.244,.16),
       (0,.875,0,.256,.176),(0,.930,0,.254,.176),
       (0,1.030,0,.257,.185),(0,1.12,0,.270,.185),
       (0,1.225,0,.272,.186),(0,1.315,0,.255,.169),
       (0,1.35,0,.15,.13),(0,1.36,0,.090,.09)
    ]
    m.mesh("Sweater_Navy_Changeable",*rings(sweater,42,.01),
       mat=mats["navy"],one_bone="Chest")
    put("Sweater_RibbedHem",rings([(0,.843,0,.237,.164),(0,.871,0,.239,.165)]),
       mats["navy"],"Hips")
    # A small raised sun, genuinely geometric, rather than a flat icon.
    bx,by,bz=.108,1.264,-.18
    put("Golden_Sun_Center",ball((bx,by,bz),(.020,.02,.003),8,12),mats["gold"],"Chest")
    for i in range(8):
        a=i*math.pi/4
        p=[(bx+math.cos(a)*.030,by+math.sin(a)*.030,bz-.003),
           (bx+math.cos(a)*.046,by+math.sin(a)*.046,bz-.003)]
        put("SunRay"+str(i),path_tube(p,.0028),mats["gold"],"Chest")

    # Head surface is a sculpted mesh, not a spherical marker.
    verts=[];faces=[];uv=[];lat=44;lon=64
    for j in range(lat+1):
        t=math.pi*j/lat
        y0=1.515+.151*math.cos(t)
        narrow=.82+.18*min(1,max(0,(y0-1.38)/.13))
        for i in range(lon):
            a=i*2*math.pi/lon
            sn=math.sin(t)
            x=.128*narrow*sn*math.sin(a)
            z=-.117*sn*math.cos(a)
            # Soft cheeks with a gently projected chin / bridge.
            front=max(0,math.cos(a))**11
            cheek=math.exp(-((abs(x)-.075)/.036)**2-((y0-1.463)/.042)**2)
            z-=.004*cheek
            nose=math.exp(-((x)/.019)**2-((y0-1.493)/.026)**2)
            z-=.022*nose*front
            if y0<1.405:
                z+=.008*(1-(y0-1.35)/.055)
            verts.append((x,y0,z))
            uv.append((i/(lon-1),j/lat))
    for j in range(lat):
        for i in range(lon):
            a=j*lon+i;b=j*lon+(i+1)%lon;c=(j+1)*lon+i;d=(j+1)*lon+(i+1)%lon
            faces.extend(((a,b,c),(b,d,c)))
    verts=np.asarray(verts,np.float32)
    smile=np.zeros_like(verts);jaw=np.zeros_like(verts)
    brow=np.zeros_like(verts)
    for i,(x,y,z) in enumerate(verts):
        front=max(0,min(1,(-z-.07)/.05))
        cheek=math.exp(-((abs(x)-.082)/.041)**2-((y-1.465)/.047)**2)
        smile[i,1]=.010*cheek*front
        jaw[i,1]=-.025*front*max(0,min(1,(1.43-y)/.09))
        brow[i,1]=.007*front*math.exp(-((y-1.562)/.025)**2)
    m.mesh("Aurora_Face_Skinned",verts,faces,mats["skin"],one_bone="Head",
       uv=uv,morph={"smile":smile,"jawOpen":jaw,"browUp":brow})

    # Eyes, separate cornea and irises, size appropriate to reference.
    for side,sgn in (("Left",-1),("Right",1)):
        x=sgn*.052
        put(side+"_EyeWhite",ball((x,1.536,-.117),(.028,.020,.015),12,20),
            mats["white"],"Head")
        put(side+"_Iris_Brown",ball((x,1.536,-.130),(.014,.015,.005),14,18),
            mats["eye"],"Head")
        put(side+"_Pupil",ball((x,1.536,-.135),(.006,.008,.003),10,16),
            mats["black"],"Head")
        put(side+"_EyeCatchlight",ball((x-.005,1.542,-.137),(.0035,.0035,.002),8,10),
            mats["white"],"Head")
        # Morph-target lids: actual mesh morph, works with Face controls.
        lidv,lidf,liduv=rings([
           (x,1.555,-.128,.031,.009),(x,1.551,-.130,.030,.010)
        ],22)
        target=np.zeros_like(lidv)
        target[:,1]=-.031
        key="blinkLeft" if side=="Left" else "blinkRight"
        m.mesh(side+"_EyelidMorph",lidv,lidf,mats["skin"],one_bone="Head",
               uv=liduv,morph={key:target})
        browgeom=path_tube([(x-.036,1.574,-.121),(x-.014,1.581,-.128),
                             (x+.015,1.580,-.129),(x+.036,1.571,-.116)],.0033,8)
        m.mesh(side+"_Eyebrow",*browgeom,mat=mats["hair"],one_bone="Head",
               morph={"browUp":np.tile(np.array([0,.013,0],np.float32),
                   (len(browgeom[0]),1))})
        for j in range(6):
            ex=x+(j-2.5)*.009
            put(side+"_Lash"+str(j),
                path_tube([(ex,1.553,-.134),(ex+(sgn*.003),1.560,-.139)],.0017),
                mats["black"],"Head")
        # Geometric freckles don't disappear when expression changes.
        for j in range(17):
            xx=sgn*(.051+(j%5)*.010)
            yy=1.465+(j//5)*.011+(.003 if j%2 else 0)
            zz=-.109+(.005*(j%5))
            put(side+"_Freckle"+str(j),ball((xx,yy,zz),(.0015,.0013,.0008),5,8),
                mats["freckles"],"Head")
    # Lipped, curved mouth with smile and talking morphs.
    for lip,y in (("Upper",1.416),("Lower",1.401)):
        p=[]
        for i in range(18):
            u=(i/17)*2-1
            p.append((u*.034,y+.006*u*u,-.124-(.001 if lip=="Upper" else 0)))
        geom=path_tube(p,.0037,8)
        vv=np.asarray(geom[0],np.float32)
        sm=np.zeros_like(vv);ja=np.zeros_like(vv)
        sm[:,1]=.011*np.abs(vv[:,0])/.035
        if lip=="Lower":ja[:,1]=-.025
        m.mesh("Aurora_"+lip+"LipMorph",vv,geom[1],mats["lips"],one_bone="Head",
             uv=geom[2],morph={"smile":sm,"jawOpen":ja})
    # Hair scalp and messily piled bun: substantive 3D curves, not a helmet.
    scalp=ball((0,1.628,.014),(.13,.086,.121),18,32)
    put("HairBase_Replaceable",scalp,mats["hair"],"Head")
    bun=ball((.014,1.708,.046),(.089,.083,.083),14,24)
    put("MessyBun_Changeable",bun,mats["hair"],"Head")
    hair_a=[];hair_b=[]
    for j in range(180):
        a=(j*2.3999632)%(2*math.pi)
        u=((j*73)%167)/167
        ra=.032+u*.066
        path=[]
        for k in range(8):
            t=k/7
            x=.014+math.cos(a)*ra*math.sin(t*1.4)
            y=1.704+(u-.5)*.12+.052*math.sin(t*2.7+a)
            z=.048+math.sin(a)*ra*math.sin(t*1.5)
            path.append((x,y,z))
        (hair_a if j%4 else hair_b).append(path_tube(path,.0026+(j%3)*.0009,5))
    for side,sgn in (("Left",-1),("Right",1)):
        for j in range(12):
            path=[]
            for k in range(36):
                t=k/35
                radius=.010+(j%4)*.0018
                x=sgn*(.119+radius*math.sin(t*5.4*math.pi+j))
                y=1.666-t*(.22+(j%5)*.022)
                z=-.054+radius*math.cos(t*5.4*math.pi+j)
                path.append((x,y,z))
            (hair_a if j%3 else hair_b).append(path_tube(path,.0028,6))
    # Wavy roots across scalp, with highlights.
    for j in range(90):
        a=j*math.pi*2/90
        path=[]
        for k in range(8):
            t=k/7
            path.append((math.cos(a)*(.037+.080*t),
                         1.676-.065*t+.008*math.sin(j*.7+t*7),
                         math.sin(a)*(.025+.083*t)))
        (hair_a if j%5 else hair_b).append(path_tube(path,.0024,5))
    for nm,items,ma in (("HairCurlyLocks",hair_a,mats["hair"]),
                         ("HairHighlights",hair_b,mats["hairhilite"])):
        m.mesh(nm,*combine(items),mat=ma,one_bone="Head")
    return m.finish()

@lru_cache(maxsize=1)
def get_aurora_glb():
    return make_avatar_glb()
