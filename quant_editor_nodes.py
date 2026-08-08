"""ComfyUI node surface for the Krea2 Quant Editor."""
from __future__ import annotations
import json, os
import folder_paths
from safetensors import safe_open
from safetensors.torch import save_file
from .quant_editor_rules import parse_rules,resolve_rules,compile_edit_plan,serialize_resolved_rules,preview_plan
from .quant_editor_session import QuantEditorSession,Candidate,candidate_id
from .quant_editor_bake import streaming_bake,editor_metadata
from .quantize_krea2 import detect_prefix

class Krea2QuantEditorSessionNode:
 @classmethod
 def INPUT_TYPES(cls): return {"required":{"model":("MODEL",),"reference_model":(folder_paths.get_filename_list("diffusion_models"),),"session_name":("STRING",{"default":"krea2_editor"}),"reset_session":("BOOLEAN",{"default":False})}}
 RETURN_TYPES=("MODEL","KREA2_QUANT_SESSION","STRING"); RETURN_NAMES=("accepted_model","session","status"); FUNCTION="open"; CATEGORY="Krea2/SVDQuant"
 def open(self,model,reference_model,session_name,reset_session=False):
  reference=folder_paths.get_full_path_or_raise("diffusion_models",reference_model); base=getattr(model,"krea2_quant_checkpoint",None)
  if not base: raise RuntimeError("model does not expose its native INT8 checkpoint path")
  root=os.path.join(folder_paths.get_output_directory(),"krea2_quant_editor"); s=QuantEditorSession(root,session_name,reference,base,reset_session)
  return model,s,"Session {} at revision {}".format(session_name,s.revision)

class Krea2QuantEditor:
 @classmethod
 def INPUT_TYPES(cls): return {"required":{"model":("MODEL",),"session":("KREA2_QUANT_SESSION",),"rules":("STRING",{"multiline":True,"default":"*:0.0"}),"seed":("INT",{"default":0,"min":0,"max":0xffffffffffffffff}),"default_min":("FLOAT",{"default":0.2}),"default_max":("FLOAT",{"default":0.8}),"default_method":(["native","feedback","svd_feedback"],),"default_rank":("INT",{"default":32,"min":1}),"default_groupsize":([32,64,128,256,512,1024],),"default_iterations":("INT",{"default":2,"min":1}),"strict_rules":("BOOLEAN",{"default":True}),"cache_candidates":("BOOLEAN",{"default":True})}}
 RETURN_TYPES=("MODEL","KREA2_QUANT_CANDIDATE","STRING","STRING","STRING"); RETURN_NAMES=("candidate_model","candidate","resolved_rules","metrics","status"); FUNCTION="build"; CATEGORY="Krea2/SVDQuant"
 def build(self,model,session,rules,seed,default_min,default_max,default_method,default_rank,default_groupsize,default_iterations,strict_rules=True,cache_candidates=True):
  with safe_open(session.manifest["reference"]["file"],framework="pt",device="cpu") as h:
   keys=list(h.keys()); targets=[k[:-7] for k in keys if k.endswith(".weight")]; shapes={k[:-7]:tuple(h.get_slice(k).get_shape()) for k in keys if k.endswith(".weight")}
  spec={"targets":targets,"shapes":shapes,"prefix":detect_prefix(keys)}
  defaults=locals()|{"model_spec":spec}; resolved=resolve_rules(parse_rules(rules),seed,defaults); plan=compile_edit_plan(resolved); exact=serialize_resolved_rules(plan,seed,session.revision)
  cid=candidate_id(session.manifest["reference"],session.manifest["base_quant"],session.revision,exact); path=session.path/"candidates"/(cid+".safetensors")
  # Candidate tensor construction is intentionally refused unless the native integration
  # provides its streamed builder; never silently audition a BF16 fallback.
  builder=getattr(model,"krea2_quant_editor_build",None)
  if builder is None: raise RuntimeError("native INT8 candidate builder unavailable on this ComfyUI model")
  patched, tensors, metrics=builder(plan,session)
  if not path.exists() or not cache_candidates: save_file(tensors,str(path),metadata={"candidate_id":cid,"parent_revision":str(session.revision)})
  candidate=Candidate(cid,session.revision,str(path),list(plan),exact,seed,metrics)
  return patched,candidate,exact,json.dumps(metrics,indent=2,sort_keys=True),preview_plan(plan)

class Krea2QuantDecision:
 @classmethod
 def INPUT_TYPES(cls): return {"required":{"session":("KREA2_QUANT_SESSION",),"candidate":("KREA2_QUANT_CANDIDATE",),"action":(["no_change","accept","reject"],)}}
 RETURN_TYPES=("KREA2_QUANT_SESSION","STRING"); FUNCTION="decide"; CATEGORY="Krea2/SVDQuant"
 def decide(self,session,candidate,action): revision=session.decide(candidate,action); return session,"{}; revision {}".format(action,revision)

class Krea2QuantEditorBake:
 @classmethod
 def INPUT_TYPES(cls): return {"required":{"session":("KREA2_QUANT_SESSION",),"base_quant_checkpoint":(folder_paths.get_filename_list("diffusion_models"),),"output_name":("STRING",{"default":"krea2-editor-int8.safetensors"}),"overwrite":("BOOLEAN",{"default":False})}}
 RETURN_TYPES=("STRING",); FUNCTION="bake"; CATEGORY="Krea2/SVDQuant"
 def bake(self,session,base_quant_checkpoint,output_name,overwrite=False):
  base=folder_paths.get_full_path_or_raise("diffusion_models",base_quant_checkpoint); replacements={}
  for layer,entry in session.manifest["accepted_layers"].items():
   with safe_open(entry["sidecar"],framework="pt",device="cpu") as h:
    for suffix in (".weight",".weight_scale",".comfy_quant"):
     key=layer+suffix
     if key in h.keys(): replacements[key]=h.get_tensor(key)
  out=os.path.join(folder_paths.get_folder_paths("diffusion_models")[0],output_name); streaming_bake(base,out,replacements,editor_metadata(session),overwrite)
  return ("Baked {} replacement tensors to {}".format(len(replacements),out),)

NODE_CLASS_MAPPINGS={"Krea2QuantEditorSession":Krea2QuantEditorSessionNode,"Krea2QuantEditor":Krea2QuantEditor,"Krea2QuantDecision":Krea2QuantDecision,"Krea2QuantEditorBake":Krea2QuantEditorBake}
NODE_DISPLAY_NAME_MAPPINGS={"Krea2QuantEditorSession":"Krea2 Quant Editor Session","Krea2QuantEditor":"Krea2 Quant Editor","Krea2QuantDecision":"Krea2 Quant Decision","Krea2QuantEditorBake":"Krea2 Quant Editor Bake"}
