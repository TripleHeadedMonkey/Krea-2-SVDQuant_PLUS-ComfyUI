from Krea_2_SVDQuant_PLUS_ComfyUI.quant_editor_patch import apply_quant_state_patches

def test_patcher_is_cloned():
 class P:
  def clone(self): q=P(); q.model=self.model; q.patches=[]; return q
  def add_object_patch(self,k,v): self.patches.append((k,v))
 class D:
  def get_submodule(self,n): return type("M",(),{"weight":0,"forward":lambda self: self.weight})()
 base=P(); base.model=type("Root",(),{"diffusion_model":D()})(); base.patches=[]
 candidate=apply_quant_state_patches(base,{"blocks.0.attn.wv":1})
 assert not base.patches and len(candidate.patches)==1
