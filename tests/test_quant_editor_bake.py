import json,struct
import torch
from Krea_2_SVDQuant_PLUS_ComfyUI.quant_editor_bake import streaming_bake,_read_header

def test_streaming_replacement(tmp_path):
 header={"x":{"dtype":"U8","shape":[3],"data_offsets":[0,3]},"y":{"dtype":"U8","shape":[2],"data_offsets":[3,5]},"__metadata__":{"old":"yes"}}
 raw=json.dumps(header,separators=(",",":")).encode(); raw+=b" "*((-len(raw))%8); base=tmp_path/"base.safetensors"
 base.write_bytes(struct.pack("<Q",len(raw))+raw+b"abcde")
 out=tmp_path/"out.safetensors"; streaming_bake(base,out,{"x":torch.tensor([9,8,7],dtype=torch.uint8)},{"new":"yes"})
 _,h,offset=_read_header(out); assert h["__metadata__"]=={"old":"yes","new":"yes"}
 assert out.read_bytes()[offset:]==bytes([9,8,7])+b"de"
