"""Structural validation for generated, real 3D Aurora asset."""
import json
import struct
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from worker.aurora_glb_029 import get_aurora_glb

data=get_aurora_glb()
magic,version,length=struct.unpack_from("<4sII",data)
assert magic==b"glTF" and version==2 and length==len(data),(magic,version,length,len(data))
jlen,jtype=struct.unpack_from("<I4s",data,12)
assert jtype==b"JSON"
g=json.loads(data[20:20+jlen])
bi=20+jlen
blen,btype=struct.unpack_from("<I4s",data,bi)
assert btype==b"BIN\x00"
assert len(data)-bi-8==blen
assert g["buffers"][0]["byteLength"]<=blen

assert len(g["skins"])==1
sk=g["skins"][0]
assert len(sk["joints"])>=45
assert len(g["meshes"])>=50
assert len(g["materials"])>=10
scene_nodes=g["scenes"][0]["nodes"]
assert scene_nodes
assert all(i<len(g["nodes"]) for i in scene_nodes)
jointnames={g["nodes"][i]["name"] for i in sk["joints"]}
for n in ["Head","LeftHand","RightHand","LeftIndex1","RightPinky3"]:
    assert n in jointnames,n
names={m["name"] for m in g["meshes"]}
for n in ["Aurora_Face_Skinned","Sweater_Navy_Changeable",
          "MessyBun_Changeable","MessyBun_Clump0",
          "HairBase_Replaceable","Blush_Left","Blush_Right",
          "Sweater_KangarooPocket","Left_SoleTrim","Right_ToeCap"]:
    assert n in names,n
assert any(m.get("alphaMode")=="BLEND" for m in g["materials"]), "Missing soft cheek material"
count_morph=0
for mesh in g["meshes"]:
    for p in mesh["primitives"]:
        pos=g["accessors"][p["attributes"]["POSITION"]]
        weights=g["accessors"][p["attributes"]["WEIGHTS_0"]]
        assert pos["count"]==weights["count"]
        for acidx in p["attributes"].values():
            acc=g["accessors"][acidx]
            assert acc["bufferView"]<len(g["bufferViews"])
        if p.get("targets"):
            count_morph+=1
            assert len(p["targets"])==5
assert count_morph>=4
print(json.dumps({"valid":True,"bytes":len(data),"bones":len(sk["joints"]),
 "meshes":len(g["meshes"]),"morphMeshes":count_morph,"materials":len(g["materials"])}))
