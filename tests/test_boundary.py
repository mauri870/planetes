"""What the package may import, and what no tracked text file may say: the package stands alone, so its source imports only the standard library, numpy, scipy, torch and the optional packages named below, and no file of the repository holds an absolute path of someone's machine, a private address, or the name of the project, the experiments, the queue items or the people that it was written beside."""
import ast
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "planetes"
ALLOWED = {"numpy", "scipy", "torch"}
OPTIONAL = {"_fused.py": {"triton"}, "search.py": {"triton"}}  # search.py probes for it
TEXT_SUFFIXES = {".py", ".md", ".toml", ".yml", ".yaml", ".txt", ".json", ".cff", ".cfg", ".sh", ".csv", ".ini"}
HOST = "star" + "lord"  # the name of the project the package was written beside, spelled in two parts so that this file does not hold it
USER = "mauri" + "870"  # the account name, allowed only inside a URL of the package's repository
INTERNAL = re.compile(
    rf"(?<![\w.])/(?:home|Users|tmp|var/folders)/"  # an absolute path of a machine
    rf"|\b(?:192\.168|10\.\d{{1,3}}|172\.(?:1[6-9]|2\d|3[01]))\.\d{{1,3}}\.\d{{1,3}}\b"  # a private address
    rf"|{HOST}|experiment[\s_-]*\d|\bW\d{{3,4}}\b|PITCH|queue item|\bthe (?:owner|manager)\b|\bTIC[\s_-]?\d+|\bworker\b|\bsession\b"
    rf"|(?<!github\.com/){USER}",
    re.IGNORECASE,
)


def imported(path):
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            yield ("." * node.level) + (node.module or "")


def outside_the_allowed(path):
    names = {name for name in imported(path) if not name.startswith(".")}
    allowed = ALLOWED | OPTIONAL.get(path.name, set())
    return sorted({name.split(".")[0] for name in names} - allowed - set(sys.stdlib_module_names) - {"planetes"})


def tracked_text_files():
    """The files git tracks, or every file under the root when git is not there (an unpacked source distribution), without uv.lock and without binaries."""
    try:
        listing = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout.decode().split("\0")
        paths = [ROOT / name for name in listing if name]
    except (OSError, subprocess.CalledProcessError):
        paths = [p for p in ROOT.rglob("*") if p.is_file() and not {".git", ".venv", "__pycache__"} & set(p.parts)]
    return [p for p in paths if p.is_file() and p.suffix in TEXT_SUFFIXES and p.name != "uv.lock"]


def test_no_module_imports_anything_but_its_dependencies():
    files = sorted(SOURCE.rglob("*.py"))
    assert files, "the scan found no module of the package"
    found = {str(path.relative_to(SOURCE)): outside_the_allowed(path) for path in files}
    assert not any(found.values()), f"imports outside the standard library, numpy, scipy and torch: {found}"


def test_no_tracked_text_file_holds_a_path_an_address_or_a_project_name():
    files = tracked_text_files()
    assert len(files) > 20, f"the scan found only {len(files)} files"
    hits = {}
    for path in files:
        if path.name == "test_boundary.py":
            continue
        found = [m.group(0) for m in INTERNAL.finditer(path.read_text(errors="replace"))]
        if found:
            hits[str(path.relative_to(ROOT))] = found[:3]
    assert not hits, f"internal wording or a machine path: {hits}"


def test_the_scan_sees_each_kind_of_leak_and_lets_the_repository_url_through(tmp_path):
    """The edge case that would hide a failure: a pattern that matches nothing."""
    for bad in ("/home/someone/project/file.py", "/Users/someone/x", "/tmp/work/out", f"see {HOST} for it", "as measured in experiment 1208", "as measured in Experiment-2109", "queue item W1136", "the owner asked", "the manager asked", "a star, TIC 123456789, is", "on 192.168.0.102", "on 10.0.0.5", "a worker session", f"git@github.com:{USER}/x", f"user {USER} here"):
        assert INTERNAL.search(bad), bad
    for good in (f"https://github.com/{USER}/planetes", "a path like src/planetes/search.py", "the host 8.8.8.8", "an experiment with 24 frames", "session"[:0] + "the frames of a series"):
        assert not INTERNAL.search(good), good
    (tmp_path / "bad.py").write_text("import os\nimport pandas\n\ndef f():\n    from astropy import units\n    import numpy\n")
    assert outside_the_allowed(tmp_path / "bad.py") == ["astropy", "pandas"]
    (tmp_path / "_fused.py").write_text("import triton\nimport torch\nimport matplotlib\n")
    assert outside_the_allowed(tmp_path / "_fused.py") == ["matplotlib"], "triton is allowed in _fused.py only"
