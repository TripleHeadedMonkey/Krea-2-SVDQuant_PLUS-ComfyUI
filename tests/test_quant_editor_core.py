import torch
from types import SimpleNamespace
from Krea_2_SVDQuant_PLUS_ComfyUI.quant_editor_core import build_candidate_source
from Krea_2_SVDQuant_PLUS_ComfyUI.quant_editor_rules import Region

def test_feedback_region_preserves_outside():
 ref=torch.ones(4,4); current=torch.zeros(4,4)
 edit=SimpleNamespace(strength=.5,method="feedback",region=Region((1,2),(2,3)),rank=1,target="x")
 working,_=build_candidate_source(ref,current,[edit]); expected=ref.clone(); expected[1,2]=1.5
 assert torch.equal(working,expected)
