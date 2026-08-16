import pytest
from Krea_2_SVDQuant_PLUS_ComfyUI.quant_editor_session import QuantEditorSession,Candidate

def test_revision_and_stale(tmp_path):
 ref=tmp_path/"r"; base=tmp_path/"b"; ref.write_bytes(b"r"); base.write_bytes(b"b")
 s=QuantEditorSession(tmp_path/"out","x",ref,base); side=tmp_path/"candidate"; side.write_bytes(b"x")
 c=Candidate("a",0,str(side),["blocks.1.attn.wv"]); assert s.decide(c,"reject")==0
 assert s.decide(c,"accept")==1
 with pytest.raises(RuntimeError): s.decide(c,"accept")
 assert QuantEditorSession(tmp_path/"out","x",ref,base).revision==1
