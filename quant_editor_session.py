"""Durable, revisioned Quant Editor sessions."""
from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib, json, os, shutil
from pathlib import Path

VERSION = 1
def fingerprint(path):
    p=Path(path).resolve(); s=p.stat(); return {"file":str(p),"size":s.st_size,"mtime_ns":s.st_mtime_ns}
def candidate_id(reference, base, parent_revision, resolved_rules):
    value=json.dumps([reference,base,parent_revision,resolved_rules,VERSION],sort_keys=True).encode(); return hashlib.sha256(value).hexdigest()
@dataclass
class Candidate:
    candidate_id:str; parent_revision:int; path:str; affected_layers:list[str]; resolved_rules:str=""; seed:int=0; metrics:dict|None=None
class QuantEditorSession:
    def __init__(self, root, name, reference_path, base_path, reset=False):
        if not name or any(x in name for x in ("/","\\","..")): raise ValueError("session_name must be a simple name")
        self.path=Path(root)/name; self.manifest_path=self.path/"manifest.json"
        if reset and self.path.exists(): shutil.rmtree(self.path)
        for d in ("candidates","accepted","cache/svd","cache/resolved"): (self.path/d).mkdir(parents=True,exist_ok=True)
        refs=(fingerprint(reference_path),fingerprint(base_path))
        if self.manifest_path.exists():
            self.manifest=json.loads(self.manifest_path.read_text())
            if self.manifest["reference"] != refs[0] or self.manifest["base_quant"] != refs[1]: raise RuntimeError("session checkpoint fingerprint changed")
        else:
            self.manifest={"version":VERSION,"session":name,"reference":refs[0],"base_quant":refs[1],"revision":0,"accepted_layers":{}}
            self._save()
    @property
    def revision(self): return self.manifest["revision"]
    def _save(self):
        tmp=self.manifest_path.with_suffix(".json.tmp"); tmp.write_text(json.dumps(self.manifest,indent=2,sort_keys=True)); os.replace(tmp,self.manifest_path)
    def decide(self,candidate,action):
        if action not in ("no_change","accept","reject"): raise ValueError("unknown decision")
        if action=="accept":
            if candidate.parent_revision != self.revision: raise RuntimeError("stale candidate: rebuild against current revision")
            revision=self.revision+1; dest=self.path/"accepted"/("{}-{}.safetensors".format(revision,candidate.candidate_id))
            shutil.copyfile(candidate.path,dest)
            for layer in candidate.affected_layers: self.manifest["accepted_layers"][layer]={"revision":revision,"candidate_id":candidate.candidate_id,"sidecar":str(dest)}
            self.manifest["revision"]=revision; self._save()
        self._history(candidate,action); return self.revision
    def _history(self,c,a):
        row={"timestamp":datetime.now(timezone.utc).isoformat(),"candidate_id":c.candidate_id,"parent_revision":c.parent_revision,"decision":a,"seed":c.seed,"resolved_rules":c.resolved_rules,"metrics":c.metrics or {}}
        with open(self.path/"history.jsonl","a",encoding="utf-8") as f: f.write(json.dumps(row,sort_keys=True)+"\n")
