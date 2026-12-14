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

    def hair_fiber_texture(self):
        """Subtle strand variation for real PBR hair, not a flat helmet."""
        size=256
        im=Image.new("RGB",(size,size),(222,217,209))
        dr=ImageDraw.Draw(im)
        for k in range(310):
            x=(k*59)%size
            offset=(k*17)%15
            pts=[]
            for j in range(17):
                y=j*16
                pts.append((x+2.1*math.sin(y*.026+offset),y))
            shade=195+(k*11)%59
            dr.line(pts,fill=(shade,min(255,shade+3),min(255,shade+2)),
                    width=1 if k%4 else 2)
        out=io.BytesIO();im.save(out,format="PNG",optimize=True)
        bv=self.chunk(out.getvalue())
        self.gl["images"].append({"bufferView":bv,"mimeType":"image/png"})
        idx=len(self.gl["textures"])
        self.gl["textures"].append({"source":len(self.gl["images"])-1,"sampler":0})
        return idx

    def blush_texture(self):
        # Soft transparent skin flush. Unlike solid cheek spheres, this
        # gradient merges naturally with the face in side and 3/4 views.
        size=128
        im=Image.new("RGBA",(size,size))
        pix=im.load()
        for j in range(size):
            for i in range(size):
                r=((i-size/2)/(size*.46))**2+((j-size/2)/(size*.46))**2
                alpha=int(max(0.,.22*math.exp(-3*r)*max(0.,1-r)**.35)*255)
                pix[i,j]=(241,143,125,alpha)
        out=io.BytesIO();im.save(out,format="PNG",optimize=True)
        view=self.chunk(out.getvalue())
        self.gl["images"].append({"bufferView":view,"mimeType":"image/png"})
        texture=len(self.gl["textures"])
        self.gl["textures"].append({"source":len(self.gl["images"])-1,"sampler":0})
        return texture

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

    def mesh(self,name,v,faces,*args,mat=None,one_bone=None,weights=None,uv=None,morph=None,colors=None):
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
        if colors is not None:
            color_values=np.asarray(colors,dtype=np.float32)
            assert color_values.shape==(len(v),4)
            attrs["COLOR_0"]=self.accessor(color_values,"VEC4",34962)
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

def rings(points,n=28,wobble=0.,smooth=4):
    """Smooth loft profiles, correcting the previous stacked polygon silhouette."""
    pts=np.asarray(points,dtype=np.float32)
    sampled=[]
    for seg in range(len(pts)-1):
        p0=pts[max(0,seg-1)];p1=pts[seg]
        p2=pts[seg+1];p3=pts[min(len(pts)-1,seg+2)]
        for it in range(smooth):
            t=it/smooth
            p=.5*((2*p1)+(-p0+p2)*t+(2*p0-5*p1+4*p2-p3)*t*t+
                  (-p0+3*p1-3*p2+p3)*t*t*t)
            p[3:]=np.maximum(p[3:],.002)
            sampled.append(p)
    sampled.append(pts[-1])
    v=[];uv=[];f=[]
    for j,p in enumerate(sampled):
        x,y,z,rx,rz=p
        for i in range(n):
            a=2*math.pi*i/n
            fold=1+wobble*math.sin(7*a+j*.12)
            v.append((x+rx*math.cos(a)*fold,y,z+rz*math.sin(a)*fold))
            uv.append((i/(n-1),j/max(1,len(sampled)-1)))
    for j in range(len(sampled)-1):
        for i in range(n):
            a=j*n+i;b=j*n+(i+1)%n
            c=(j+1)*n+i;d=(j+1)*n+(i+1)%n
            f.extend(((a,c,b),(b,c,d)))
    return np.asarray(v,np.float32),np.asarray(f,np.uint32),np.asarray(uv,np.float32)

def strand_spline(controls,radius=.0035,segments=9,sides=7):
    """Tapered smooth cubic hair bundle. No upright spikes or blocky tubes."""
    ctl=np.asarray(controls,dtype=np.float32)
    sampled=[]
    for seg in range(len(ctl)-1):
        a=ctl[max(0,seg-1)];b=ctl[seg];c=ctl[seg+1];d=ctl[min(len(ctl)-1,seg+2)]
        for k in range(segments):
            t=k/segments
            sampled.append(.5*(2*b+(-a+c)*t+(2*a-5*b+4*c-d)*t*t+
                (-a+3*b-3*c+d)*t*t*t))
    sampled.append(ctl[-1])
    vertices=[];faces=[];uv=[]
    for j,p in enumerate(sampled):
        v=sampled[min(j+1,len(sampled)-1)]-sampled[max(0,j-1)]
        tang=unit(v)
        cross=np.cross(tang,[0,0,1])
        if np.linalg.norm(cross)<.05:cross=np.cross(tang,[0,1,0])
        cross=unit(cross);other=unit(np.cross(tang,cross))
        t=j/max(1,len(sampled)-1)
        rr=radius*(.14+.86*max(0,1-((t-.42)/.67)**2))
        for k in range(sides):
            a=2*math.pi*k/sides
            vertices.append(p+rr*(math.cos(a)*cross+math.sin(a)*other))
            uv.append((k/sides,t))
    for j in range(len(sampled)-1):
        for k in range(sides):
            a=j*sides+k;b=j*sides+(k+1)%sides
            c=(j+1)*sides+k;d=(j+1)*sides+(k+1)%sides
            faces.extend(((a,c,b),(b,c,d)))
    return np.asarray(vertices,np.float32),np.asarray(faces,np.uint32),np.asarray(uv,np.float32)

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
    hair_tex=m.hair_fiber_texture()
    mats={
      "skin":m.material("Warm skin • core", "F7CBB5",.79),
      "skinneutral":m.material("Anatomically neutral body", "C9B9B0",.9),
      "hair":m.material("Dark chestnut wavy hair","462A20",.65,hair_tex),
      "hairhilite":m.material("Warm curly highlights","704831",.59,hair_tex),
      "haircap":m.material("Soft feathered chestnut hairline","462A20",.65,hair_tex),
      "eye":m.material("Deep brown iris","593321",.26),
      "black":m.material("Pupil and lashes","21181B",.37),
      "white":m.material("Eye whites","FEF9EF",.27),
      "lips":m.material("Natural rosy lips","B67170",.77),
      "freckles":m.material("Warm freckles","A86B58",1.),
      "navy":m.material("Interchangeable navy knit sweater","30344D",.92,tex),
      "charcoal":m.material("Interchangeable charcoal relaxed trousers","57545C",.93),
      "sole":m.material("Canvas sneakers","F1E8DE",.82),
      "lace":m.material("Cotton sneaker laces","F5EFE5",.88),
      "gold":m.material("Sun emblem","F5B532",.72),
    }
    # Keep the face warmly lit in the bedroom, including the shadow side.
    m.gl["materials"][mats["skin"]]["emissiveFactor"]=[.049,.021,.011]
    m.gl["materials"][mats["haircap"]]["alphaMode"]="BLEND"
    skin_blush_id=m.blush_texture()
    mats["blush"]=m.material("Soft transparent cheek blush","FFFFFF",.98,skin_blush_id)
    m.gl["materials"][mats["blush"]]["alphaMode"]="BLEND"
    m.gl["materials"][mats["blush"]]["doubleSided"]=True
    def put(name,geom,material,bone):
        m.mesh(name,*geom,mat=material,one_bone=bone)
    # Smooth, anatomically neutral adult base body: separate from all clothing.
    torso=[
      (0,.79,0,.158,.110),(0,.86,0,.166,.115),
      (0,.98,0,.155,.109),(0,1.10,0,.168,.116),
      (0,1.22,0,.194,.128),(0,1.32,0,.165,.106),
      (0,1.355,0,.064,.064)
    ]
    m.mesh("Aurora_Base_Torso",*rings(torso,40),mat=mats["skinneutral"],one_bone="Chest")
    put("Aurora_Neck",ball((0,1.393,0),(.069,.080,.071),16,28),
        mats["skin"],"Neck")
    for side,sgn in (("Left",-1),("Right",1)):
        x=sgn*.121
        leg=[(x,.034,0,.061,.070),(x,.15,.007,.069,.074),
             (x,.31,.011,.078,.075),(x,.45,0,.074,.083),
             (x,.60,0,.084,.089),(x,.78,0,.093,.096)]
        lg=rings(leg,32)
        m.mesh(side+"_Base_Leg",*lg,mat=mats["skinneutral"],
               weights=m.limb_weights(lg[0],
                 [side+"UpperLeg",side+"LowerLeg",side+"Foot"],[.426,.095]))
        arm=[(sgn*.358,.78,0,.043,.05),(sgn*.350,.92,0,.051,.055),
             (sgn*.325,1.075,0,.060,.062),
             (sgn*.268,1.21,0,.072,.073),(sgn*.22,1.328,0,.076,.073)]
        ag=rings(arm,32)
        m.mesh(side+"_Base_Arm",*ag,mat=mats["skin"],
               weights=m.limb_weights(ag[0],
                 [side+"UpperArm",side+"LowerArm",side+"Hand"],[1.052,.817]))
        # Full-sized palms, joined into rounded finger roots, never needle hands.
        put(side+"_HandPalm",
            ball((sgn*.362,.765,-.002),(.060,.076,.029),16,24),
            mats["skin"],side+"Hand")
        for k,finger in enumerate(("Thumb","Index","Middle","Ring","Pinky")):
            x2=sgn*(.362+(k-2)*.018)
            lens=(.050,.066,.074,.069,.055)
            for section in range(3):
                y0=.725-(lens[k]/3)*section
                aa=(x2+sgn*section*.007 if finger=="Thumb" else x2)
                length=lens[k]/3
                path=[(aa,y0-j*length/3,-.007-j*.003) for j in range(4)]
                put(side+finger+"_Digit"+str(section+1),
                    path_tube(path,.0088-section*.0009,10),
                    mats["skin"],side+finger+str(section+1))
        # Separate relaxed pants: narrower thighs, better drape at cuffs.
        trouser=[
          (x,.031,.009,.094,.096),(x,.060,.009,.104,.106),
          (x,.113,.006,.109,.109),(x,.17,0,.109,.103),
          (x,.31,0,.101,.097),(x,.43,0,.100,.097),
          (x,.57,0,.107,.110),(x,.72,0,.114,.116),
          (x,.86,0,.108,.099)]
        pg=rings(trouser,40,.01)
        m.mesh(side+"_Pants_Charcoal",*pg,
               mat=mats["charcoal"],weights=m.limb_weights(pg[0],
                 [side+"UpperLeg",side+"LowerLeg",side+"Foot"],[.426,.095]))
        # Flat-soled footwear with smaller toe and canvas upper.
        m.mesh(side+"_Sneaker",*ball((x,.074,-.080),(.094,.052,.134),18,32),
               mat=mats["sole"],one_bone=side+"Foot")
        m.mesh(side+"_SoleTrim",*rings([
            (x,.021,-.079,.088,.120),(x,.030,-.079,.096,.128),
            (x,.041,-.079,.096,.129)],32),
            mat=mats["lace"],one_bone=side+"Foot")
        m.mesh(side+"_ToeCap",*ball((x,.070,-.175),(.077,.034,.043),12,26),
               mat=mats["lace"],one_bone=side+"Foot")
        for j in range(5):
            path=[(x-.029,.105-j*.006,-.080-j*.014),
                  (x+.029,.105-j*.006,-.080-j*.014)]
            m.mesh(side+"_ShoeLace"+str(j),*path_tube(path,.0014,6),
                   mat=mats["lace"],one_bone=side+"Foot")
        # Oversized but soft dropped-shoulder sweater, not rigid armor.
        sleeve=[
          (sgn*.359,.80,0,.062,.068),(sgn*.354,.837,0,.064,.069),
          (sgn*.344,.90,0,.070,.074),(sgn*.329,1.018,0,.078,.081),
          (sgn*.301,1.140,0,.084,.087),
          (sgn*.261,1.260,0,.086,.090),(sgn*.223,1.353,0,.078,.081)]
        sg=rings(sleeve,40,.008)
        m.mesh(side+"_SweaterSleeve_Navy",*sg,
            mat=mats["navy"],weights=m.limb_weights(sg[0],
            [side+"UpperArm",side+"LowerArm",side+"Hand"],[1.052,.817]))
        # Rounded cloth shoulder blends into sweater body. Two-bone weights
        # soften the hard detached cylinder seam shown in the mobile capture.
        shoulder_v,shoulder_f,shoulder_uv=ball(
           (sgn*.220,1.296,0),(.083,.080,.097),18,32)
        n=len(shoulder_v)
        shoulder_ids=np.zeros((n,4),np.uint16)
        shoulder_weights=np.zeros((n,4),np.float32)
        shoulder_ids[:,0]=m.bone_index["Chest"]
        shoulder_ids[:,1]=m.bone_index[side+"UpperArm"]
        shoulder_weights[:,0]=.68
        shoulder_weights[:,1]=.32
        m.mesh(side+"_SweaterShoulder",shoulder_v,shoulder_f,
            mat=mats["navy"],uv=shoulder_uv,
            weights=(shoulder_ids,shoulder_weights))

    # Body of the knitted sweater: gently tapered lower hem, round neckline.
    sweater=[
       (0,.806,0,.190,.139),(0,.823,0,.202,.143),
       (0,.852,0,.211,.147),(0,.905,0,.218,.150),
       (0,.972,0,.222,.153),(0,1.058,0,.229,.158),
       (0,1.158,0,.236,.159),(0,1.239,0,.239,.162),
       (0,1.286,0,.226,.145),(0,1.325,0,.172,.113),
       (0,1.354,0,.088,.074)]
    m.mesh("Sweater_Navy_Changeable",*rings(sweater,48,.004),
       mat=mats["navy"],one_bone="Chest")
    put("Sweater_RibbedHem",
        rings([(0,.805,0,.202,.145),(0,.834,0,.205,.145)],36),
        mats["navy"],"Hips")
    # Real fabric pocket on the navy sweater rather than a painted decal:
    # a curved patch follows the front surface and uses the same clothing skin.
    pv=[];pf=[];pu=[]
    for jj in range(12):
        v=jj/11
        yy=.920+v*.140
        for ii in range(22):
            u=-1+2*ii/21
            xx=u*.137
            rz=.156
            front=-rz*math.sqrt(max(0,1-(xx/.230)**2))
            zz=front-.0028-(.0015 if v>.76 else 0)
            pv.append((xx,yy,zz))
            pu.append((ii/21,jj/11))
    for jj in range(11):
        for ii in range(21):
            a=jj*22+ii;b=a+1;c=a+22;d=c+1
            pf.extend(((a,c,b),(b,c,d)))
    m.mesh("Sweater_KangarooPocket",
      pv,pf,mat=mats["navy"],one_bone="Chest",uv=pu)
    pocket_seam=strand_spline([
      (-.137,1.057,-.128),(-.090,1.061,-.143),
      (0,1.059,-.161),(.090,1.061,-.143),(.137,1.057,-.128)
    ],.0015,segments=5,sides=6)
    put("Sweater_PocketOpening",pocket_seam,mats["navy"],"Chest")
    put("Sweater_RibbedCollar",
       rings([(0,1.339,0,.091,.083),(0,1.353,0,.095,.084)],30),
       mats["navy"],"Chest")
    # Subtle embroidery: golden sun on front-left chest, sewn into the knit.

    bx,by,bz=.086,1.259,-.160
    put("Golden_Sun_Center",ball((bx,by,bz),(.015,.015,.002),12,18),mats["gold"],"Chest")
    for i in range(8):
        a=i*math.pi/4
        p=[(bx+math.cos(a)*.021,by+math.sin(a)*.021,bz-.003),
           (bx+math.cos(a)*.032,by+math.sin(a)*.032,bz-.003)]
        put("SunRay"+str(i),path_tube(p,.002,6),mats["gold"],"Chest")

    # Soft oval face, integrated nose and cheeks, instead of detached cartoon
    # eyes, puckered red lines, and the stiff square mask visible in v029.
    def face_surface(x,y):
        v=max(-1,min(1,(y-1.513)/.155))
        sy=math.sqrt(max(0,1-v*v))
        jaw=.70+.30*max(0.,min(1.,(y-1.367)/.15))
        xx=max(-.99,min(.99,x/max(.001,.129*jaw*sy)))
        z=-.112*sy*math.sqrt(max(0,1-xx*xx))
        cheek=math.exp(-((abs(x)-.072)/.043)**2-((y-1.472)/.048)**2)
        nose=math.exp(-(x/.019)**2-((y-1.504)/.034)**2)
        eye_socket=math.exp(-((abs(x)-.050)/.031)**2-((y-1.537)/.020)**2)
        chin=math.exp(-(x/.039)**2-((y-1.396)/.017)**2)
        z-=.008*cheek+.016*nose+.006*chin
        z+=.005*eye_socket
        return z

    verts=[];faces=[];uv=[];lat=54;lon=80
    for j in range(lat+1):
        t=math.pi*j/lat
        y0=1.513+.155*math.cos(t)
        jaw=.70+.30*max(0.,min(1.,(y0-1.367)/.15))
        for i in range(lon):
            a=i*2*math.pi/lon
            sn=math.sin(t)
            x=.129*jaw*sn*math.sin(a)
            z=-.112*sn*math.cos(a)
            front=max(0,math.cos(a))
            if front>0:
                cheek=math.exp(-((abs(x)-.072)/.043)**2-((y0-1.472)/.048)**2)
                nose=math.exp(-(x/.019)**2-((y0-1.504)/.034)**2)
                eye_socket=math.exp(-((abs(x)-.050)/.031)**2-((y0-1.537)/.020)**2)
                chin=math.exp(-(x/.039)**2-((y0-1.396)/.017)**2)
                z+=front*(.005*eye_socket-.008*cheek-.016*nose-.006*chin)
            verts.append((x,y0,z))
            uv.append((i/(lon-1),j/lat))
    for j in range(lat):
        for i in range(lon):
            a=j*lon+i;b=j*lon+(i+1)%lon;c=(j+1)*lon+i;d=(j+1)*lon+(i+1)%lon
            faces.extend(((a,b,c),(b,d,c)))
    verts=np.asarray(verts,np.float32)
    smile=np.zeros_like(verts);jaw=np.zeros_like(verts);brow=np.zeros_like(verts)
    for i,(x,y,z) in enumerate(verts):
        front=max(0,min(1,(-z-.057)/.06))
        cheek=math.exp(-((abs(x)-.076)/.047)**2-((y-1.470)/.047)**2)
        smile[i,1]=.008*cheek*front
        jaw[i,1]=-.018*front*max(0,min(1,(1.45-y)/.105))
        brow[i,1]=.007*front*math.exp(-((y-1.574)/.035)**2)
    m.mesh("Aurora_Face_Skinned",verts,faces,mats["skin"],one_bone="Head",
       uv=uv,morph={"smile":smile,"jawOpen":jaw,"browUp":brow})

    # Delicate ears, no protruding cylinders.
    for side,sgn in (("Left",-1),("Right",1)):
        put(side+"_Ear",ball((sgn*.121,1.485,.005),(.015,.032,.021),18,24),
            mats["skin"],"Head")

    # Almond eye surfaces sit against the face, unlike the old protruding
    # googly-eye spheres. Irises and pupils remain separate gaze-controlled
    # meshes and eyelid geometry still responds to blink morph targets.
    for side,sgn in (("Left",-1),("Right",1)):
        x=sgn*.052
        eye_v=[];eye_f=[];eye_uv=[]
        N=30;M=12
        for j in range(M+1):
            v=-1+2*j/M
            for k in range(N):
                u=-1+2*k/(N-1)
                h=.016*math.sqrt(max(0,1-u*u))
                xx=x+.030*u
                yy=1.537+h*v
                zz=face_surface(xx,yy)-.0041-.0013*(1-u*u)*(1-v*v)
                eye_v.append((xx,yy,zz))
                eye_uv.append((k/(N-1),j/M))
        for j in range(M):
            for k in range(N-1):
                a=j*N+k;b=a+1;c=a+N;d=c+1
                eye_f.extend(((a,c,b),(b,c,d)))
        m.mesh(side+"_EyeWhite",eye_v,eye_f,mats["white"],
               one_bone="Head",uv=eye_uv)
        iz=face_surface(x,1.538)
        put(side+"_Iris_Brown",
            ball((x,1.538,iz-.0067),(.0134,.0140,.0033),18,28),
            mats["eye"],"Head")
        put(side+"_Pupil",
            ball((x,1.538,iz-.0106),(.0063,.0076,.002),14,24),
            mats["black"],"Head")
        put(side+"_EyeCatchlight",
            ball((x-.006,1.544,iz-.0135),(.0027,.0032,.0013),10,14),
            mats["white"],"Head")

        lid_v=[];lid_f=[];lid_uv=[];lid_t=[]
        C=30
        for row in range(2):
            for k in range(C):
                u=-1+2*k/(C-1)
                arch=.0035*(1-u*u)
                xx=x+.031*u
                yy=1.553+arch if row==0 else 1.551+arch
                zz=face_surface(xx,yy)-.0105
                lid_v.append((xx,yy,zz));lid_uv.append((k/(C-1),float(row)))
                lid_t.append((0.,(-.031*math.sqrt(max(0,1-u*u))
                                   if row==1 else 0.),0.))
        for k in range(C-1):
            a=k;b=k+1;c=C+k;d=c+1
            lid_f.extend(((a,c,b),(b,c,d)))
        key="blinkLeft" if side=="Left" else "blinkRight"
        m.mesh(side+"_EyelidMorph",lid_v,lid_f,mats["skin"],
            one_bone="Head",uv=lid_uv,morph={key:np.asarray(lid_t,np.float32)})
        # Thin upper/lower eyelid contours give the eye its almond outline.
        upper=[];lower=[]
        for k in range(13):
            u=-1+2*k/12
            xx=x+.031*u
            upper.append((xx,1.553+.0035*(1-u*u),
                          face_surface(xx,1.553)-.011))
            lower.append((xx,1.531-.009*(1-u*u),
                          face_surface(xx,1.531)-.008))
        put(side+"_UpperLidLine",strand_spline(upper,.0016,segments=2,sides=6),
            mats["hair"],"Head")
        put(side+"_LowerEyelid",strand_spline(lower,.0014,segments=2,sides=6),
            mats["skin"],"Head")
        for k in range(10):
            u=-.92+k*1.84/9
            xx=x+.031*u
            yy=1.553+.0035*(1-u*u)
            zz=face_surface(xx,yy)-.012
            put(side+"_Lash"+str(k),path_tube([
              (xx,yy,zz),(xx+sgn*.002,yy+.004+(k%3)*.0005,zz-.003)
            ],.00070,5),mats["black"],"Head")

        browpts=[]
        for k in range(12):
            u=-1+2*k/11
            xx=x+.039*u; yy=1.580+.004*(1-u*u)
            zz=face_surface(xx,yy)-.004
            browpts.append((xx,yy,zz))
        browgeom=strand_spline(browpts,.0029,segments=3,sides=7)
        m.mesh(side+"_Eyebrow",*browgeom,mat=mats["hair"],one_bone="Head",
            morph={"browUp":np.tile(np.array([0,.011,0],np.float32),
                  (len(browgeom[0]),1))})

        # Soft feathered peach color rather than solid circular blush.
        bv=[];bf=[];bu=[];A=26;B=10
        for row in range(B+1):
            v=-1+2*row/B
            for col in range(A):
                u=-1+2*col/(A-1)
                xx=sgn*.074+u*.039
                yy=1.463+v*.027
                bv.append((xx,yy,face_surface(xx,yy)-.0022))
                bu.append((col/(A-1),row/B))
        for row in range(B):
            for col in range(A-1):
                i=row*A+col
                bf.extend(((i,i+A,i+1),(i+1,i+A,i+A+1)))
        m.mesh("Blush_"+side,bv,bf,mats["blush"],one_bone="Head",uv=bu)

        # Organic scattered freckles; previous 4x4 dot grid looked artificial.
        for k in range(24):
            u=((k*47+11)%97)/97
            v=((k*29+31)%89)/89
            xx=sgn*(.038+u*.072)
            yy=1.454+v*.056
            size=.00048+(k%5)*.00014
            zz=face_surface(xx,yy)-.0008
            put(side+"_Freckle"+str(k),
                ball((xx,yy,zz),(size,size*.83,.00032),6,8),
                mats["freckles"],"Head")

    # Human smile around natural resting mouth, morphing during speech.
    for lip,y in (("Upper",1.431),("Lower",1.423)):
        pts=[]
        for i in range(24):
            u=(i/23)*2-1
            x=u*.034
            base_z=face_surface(x,y)
            pts.append((x,y+.0045*u*u,base_z-.0037))
        geom=strand_spline(pts,.0024,segments=2,sides=8)
        vv=np.asarray(geom[0],np.float32)
        sm=np.zeros_like(vv);ja=np.zeros_like(vv)
        sm[:,1]=.010*np.abs(vv[:,0])/.035
        if lip=="Lower":ja[:,1]=-.022
        m.mesh("Aurora_"+lip+"LipMorph",vv,geom[1],mats["lips"],one_bone="Head",
             uv=geom[2],morph={"smile":sm,"jawOpen":ja})

    # Sculpted chestnut hair. The old GLB had a bald sphere with upright
    # spikes. Every strand below follows a curved surface with tapered ends:
    # a soft messy bun + actual wavy tendrils framing her cheeks.
    # Sculpt only an upper scalp surface; a whole brown sphere previously
    # covered her forehead and created the unnaturally straight helmet line.
    capv=[];capf=[];capuv=[];capcolors=[]
    C=64;R=20
    for j in range(R+1):
        t=(j/R)*(math.pi*.52)
        for i in range(C):
            a=i*2*math.pi/C
            x=.131*math.sin(t)*math.sin(a)
            z=.020+.120*math.sin(t)*math.cos(a)
            fringe=.016*max(0,-math.cos(a))*(1-.22*math.sin(3*a)**2)
            y=1.636+.085*math.cos(t)+fringe*math.sin(t)
            capv.append((x,y,z))
            capuv.append((i/(C-1),j/R))
            blend=min(1,max(0,(1-j/R)/.22))
            capcolors.append((1.,1.,1.,blend*blend*(3-2*blend)))
    for j in range(R):
        for i in range(C):
            a=j*C+i;b=j*C+(i+1)%C;c=(j+1)*C+i;d=(j+1)*C+(i+1)%C
            capf.extend(((a,c,b),(b,c,d)))
    m.mesh("HairBase_Replaceable",capv,capf,mats["haircap"],one_bone="Head",uv=capuv,colors=capcolors)
    put("MessyBun_Changeable",
        ball((.014,1.717,.072),(.067,.056,.065),20,32),
        mats["hair"],"Head")
    for k in range(11):
        a=k*2*math.pi/11
        x=.014+.046*math.cos(a)
        y=1.717+.022*math.sin(2*a)
        z=.072+.039*math.sin(a)
        put("MessyBun_Clump"+str(k),
            ball((x,y,z),(.027,.029,.026),12,20),
            mats["hairhilite" if k%4==0 else "hair"],"Head")
    hair_main=[];hair_highlight=[]

    # Chestnut swept fringe follows the scalp; there are no linear upright
    # rods, because every control point stays near the curved head surface.
    for side,sgn in (("Left",-1),("Right",1)):
        for k in range(24):
            u=(k+.5)/24
            start=sgn*(.008+.043*u)
            end=sgn*(.084+.047*u)
            ctrl=[
              (start,1.699-.014*u,-.049-.016*u),
              (sgn*(.044+.024*u),1.690-.021*u,-.092),
              (sgn*(.087+.021*u),1.659-.022*u,-.105),
              (end,1.616-.018*u,-.073+.013*u),
            ]
            part=strand_spline(ctrl,.0031+(k%4)*.00035,segments=8,sides=6)
            (hair_highlight if k%5==0 else hair_main).append(part)

    # Bun coils lie around the bun shape rather than pointing up from it.
    cx,cy,cz=.014,1.715,.072
    for k in range(112):
        a=k*2*math.pi/112
        off=((k*17)%23)/23
        r=.052+.010*off
        yband=(off-.5)*.077
        ctrl=[
          (cx+.032*math.cos(a-.6),cy-.045,cz+.031*math.sin(a-.6)),
          (cx+r*math.cos(a),cy+yband*.55,cz+r*math.sin(a)),
          (cx+(.070-.007*off)*math.cos(a+.45),
           cy+.032+yband*.45,cz+(.066-.006*off)*math.sin(a+.45)),
          (cx+.040*math.cos(a+.95),cy+.045+yband*.2,
           cz+.039*math.sin(a+.95)),
        ]
        part=strand_spline(ctrl,.0025+.0005*(k%4),segments=6,sides=6)
        (hair_highlight if k%6==0 else hair_main).append(part)

    # Loose, natural corkscrew curls. Large wavy arcs, no tight plastic ropes.
    for side,sgn in (("Left",-1),("Right",1)):
        for k in range(10):
            u=k/9
            length=.245+.027*(k%4)
            ytop=1.627+.015*u
            x0=sgn*(.105+.035*u)
            z0=-.067+.027*u
            path=[]
            for tstep in range(17):
                t=tstep/16
                curl=(.007+.002*k/10)*math.sin(3.5*math.pi*t+u*2.1)
                x=x0+sgn*(.009*t+curl)
                y=ytop-length*t
                z=z0+.010*math.sin(3.5*math.pi*t+u*2.1)
                path.append((x,y,z))
            part=strand_spline(path,.0030+.00045*(k%4),segments=2,sides=7)
            (hair_highlight if k%4==0 else hair_main).append(part)

    # A few softer back-of-neck wisps make the rear and 3/4 view recognizable.
    for side,sgn in (("Left",-1),("Right",1)):
        for k in range(9):
            u=k/8
            ctrl=[
              (sgn*(.090+.02*u),1.618,.109),
              (sgn*(.115+.018*u),1.532,.103),
              (sgn*(.127+.015*u),1.439,.102+.012*math.sin(k)),
              (sgn*(.114+.018*u),1.355+.02*u,.096),
            ]
            part=strand_spline(ctrl,.0027+.00035*(k%3),segments=9,sides=6)
            (hair_highlight if k%5==0 else hair_main).append(part)

    m.mesh("HairCurlyLocks",*combine(hair_main),mat=mats["hair"],one_bone="Head")
    m.mesh("HairHighlights",*combine(hair_highlight),
           mat=mats["hairhilite"],one_bone="Head")
    return m.finish()

@lru_cache(maxsize=1)
def get_aurora_glb():
    return make_avatar_glb()
