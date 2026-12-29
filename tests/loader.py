import importlib.machinery
import importlib.util
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]

def load_runner():
    path = ROOT / "gpu_runner" / "gpu_runner.py"
    spec = importlib.util.spec_from_file_location("gpu_runner", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod

def load_gpuctl():
    path = ROOT / "gpuctl" / "gpuctl"
    loader = importlib.machinery.SourceFileLoader("gpuctl", str(path))
    spec = importlib.util.spec_from_loader("gpuctl", loader)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    loader.exec_module(mod)
    return mod
