"""Bounded-memory safetensors checkpoint rewriting for accepted states."""
from __future__ import annotations
import json, os, struct
from pathlib import Path
import torch

_DTYPE={torch.float64:"F64",torch.float32:"F32",torch.float16:"F16",torch.bfloat16:"BF16",torch.int64:"I64",torch.int32:"I32",torch.int16:"I16",torch.int8:"I8",torch.uint8:"U8",torch.bool:"BOOL"}

def _read_header(path):
    with open(path,"rb") as f:
        n=struct.unpack("<Q",f.read(8))[0]; return n,json.loads(f.read(n)),8+n
def _bytes(t):
    t=t.detach().cpu().contiguous(); return t.view(torch.uint8).numpy().tobytes()

def streaming_bake(base_path, output_path, replacements, metadata, overwrite=False, chunk_size=32*1024**2):
    """Rewrite a safetensors file; replacements is ``{checkpoint_key: Tensor}``."""
    base_path,output_path=Path(base_path),Path(output_path)
    if output_path.exists() and not overwrite: raise FileExistsError(str(output_path))
    old_n,old,old_data=_read_header(base_path); old_meta=old.pop("__metadata__",{})
    unknown=set(replacements)-set(old)
    if unknown: raise KeyError("replacement keys absent from base: {}".format(sorted(unknown)))
    entries={}; payloads={}; offset=0
    for key,info in old.items():
        if key in replacements:
            tensor=replacements[key]; data=_bytes(tensor); dtype=_DTYPE.get(tensor.dtype)
            if dtype is None: raise TypeError("unsupported dtype {}".format(tensor.dtype))
            payloads[key]=data; shape=list(tensor.shape)
        else:
            start,end=info["data_offsets"]; data=None; dtype=info["dtype"]; shape=info["shape"]; end=start+(end-start)
        size=len(data) if data is not None else info["data_offsets"][1]-info["data_offsets"][0]
        entries[key]={"dtype":dtype,"shape":shape,"data_offsets":[offset,offset+size]}; offset+=size
    entries["__metadata__"]={**old_meta,**{str(k):str(v) for k,v in metadata.items()}}
    header=json.dumps(entries,separators=(",",":"),ensure_ascii=False).encode(); header+=b" "*((-len(header))%8)
    tmp=output_path.with_suffix(output_path.suffix+".tmp"); output_path.parent.mkdir(parents=True,exist_ok=True)
    try:
        with open(base_path,"rb") as src,open(tmp,"wb") as dst:
            dst.write(struct.pack("<Q",len(header))); dst.write(header)
            for key,info in old.items():
                if key in payloads: dst.write(payloads[key]); continue
                start,end=info["data_offsets"]; src.seek(old_data+start); left=end-start
                while left:
                    block=src.read(min(left,chunk_size));
                    if not block: raise EOFError("truncated base checkpoint")
                    dst.write(block); left-=len(block)
            dst.flush(); os.fsync(dst.fileno())
        _read_header(tmp); os.replace(tmp,output_path)
    finally:
        if tmp.exists(): tmp.unlink()
    return str(output_path)

def editor_metadata(session):
    m=session.manifest
    return {"krea2_quant_editor_version":"1","krea2_quant_editor_reference":m["reference"]["file"],
            "krea2_quant_editor_base":m["base_quant"]["file"],"krea2_quant_editor_session":m["session"],
            "krea2_quant_editor_revision":m["revision"],"krea2_quant_editor_edited_layers":len(m["accepted_layers"])}
