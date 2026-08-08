"""Import the hyphenated custom-node directory as a test-only Python package."""
import importlib.util, pathlib, sys, types

ROOT=pathlib.Path(__file__).parents[1]
package=types.ModuleType("Krea_2_SVDQuant_PLUS_ComfyUI"); package.__path__=[str(ROOT)]
sys.modules.setdefault(package.__name__,package)

# Unit tests do not need safetensors I/O, and the lightweight CI image may omit it.
if importlib.util.find_spec("safetensors") is None:
 safe=types.ModuleType("safetensors"); safe.safe_open=lambda *a,**k: None
 torchmod=types.ModuleType("safetensors.torch"); torchmod.save_file=lambda *a,**k: None
 safe.torch=torchmod; sys.modules["safetensors"]=safe; sys.modules["safetensors.torch"]=torchmod
