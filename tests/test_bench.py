"""benchmarks/bench.py names the GPU path in its header, so that a results file says whether the fused Triton kernel or the torch path was timed."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load():
    spec = importlib.util.spec_from_file_location("bench", ROOT / "benchmarks" / "bench.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_gpu_path_is_the_fused_kernel_with_the_triton_version_when_triton_is_installed(monkeypatch):
    import sys
    import types

    module = load()
    monkeypatch.setattr(module, "_triton_available", lambda: True)
    monkeypatch.setitem(sys.modules, "triton", types.SimpleNamespace(__version__="9.9.9"))
    assert module.gpu_path("cuda") == "fused (triton 9.9.9)"


def test_the_gpu_path_is_the_torch_path_without_triton_and_there_is_none_without_a_gpu(monkeypatch):
    module = load()
    monkeypatch.setattr(module, "_triton_available", lambda: False)
    assert module.gpu_path("cuda") == "torch path"
    monkeypatch.setattr(module, "_triton_available", lambda: True)
    assert module.gpu_path(None) == "torch path"


def test_every_results_file_with_a_gpu_line_names_its_path_in_the_header():
    for path in sorted((ROOT / "benchmarks" / "results").glob("*.txt")):
        lines = path.read_text().splitlines()
        if any(line.startswith("planetes, cuda") for line in lines):
            assert "GPU path: " in lines[0], path.name
