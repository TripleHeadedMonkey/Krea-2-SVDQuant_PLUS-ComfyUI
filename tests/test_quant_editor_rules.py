import pytest
from Krea_2_SVDQuant_PLUS_ComfyUI.quant_editor_rules import *

TARGETS=["blocks.{}.{}".format(b,s) for b in range(28) for s in
         ("attn.wq","attn.wk","attn.wv","attn.gate","attn.wo","mlp.gate","mlp.up","mlp.down")]
SPEC={"targets":TARGETS,"prefix":"","shapes":{x:(512,2048) for x in TARGETS}}
DEFAULTS={"model_spec":SPEC,"default_min":.2,"default_max":.8,"default_method":"feedback",
          "default_rank":32,"default_groupsize":256,"default_iterations":2}

@pytest.mark.parametrize("selector,count",[("*",224),("12",8),("4-8",40),("*.attn",140),
 ("*.mlp",84),("12.attn",5),("4-8.attn",25),("*.attn.wv",28),("4-8.mlp.down",5),("17.attn.wv",1)])
def test_selector_hierarchy(selector,count):
 assert len(expand_selector(parse_rules(selector+":0.5")[0].selector,SPEC))==count

@pytest.mark.parametrize("region",["o=0:512","i=100:200","o=0:512,i=100:200","o=5","i=25","o=5,i=25"])
def test_regions(region):
 assert resolve_rules(parse_rules("17.attn.wv[{}]:0.7".format(region)),1,DEFAULTS)

def test_stable_per_target_and_roundtrip():
 a=compile_edit_plan(resolve_rules(parse_rules("12.attn.wv"),123,DEFAULTS))
 b=compile_edit_plan(resolve_rules(parse_rules("2.attn.wq\n12.attn.wv"),123,DEFAULTS))
 assert a["blocks.12.attn.wv"][0].strength==b["blocks.12.attn.wv"][0].strength
 exact=serialize_resolved_rules(a,123)
 replay=compile_edit_plan(resolve_rules(parse_rules(exact),999,DEFAULTS))
 assert a["blocks.12.attn.wv"][0].strength==replay["blocks.12.attn.wv"][0].strength

@pytest.mark.parametrize("rule",["99:1","1.attn.nope:1","1.attn.wv[o=-1]:1","1.attn.wv[o=5:5]:1",
 "1.attn.wv[o=900]:1","1.attn.wv:NaN","1.attn.wv:Infinity","1.attn.wv:1..0",
 "1.attn.wv:1;method=wrong","1.attn.wv:1;group=7"])
def test_errors(rule):
 with pytest.raises((RuleError,ValueError)): resolve_rules(parse_rules(rule),1,DEFAULTS)
