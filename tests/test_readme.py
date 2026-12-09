"""The code of the README and the synthetic examples run, and the README names only functions the package has."""
import contextlib
import io
import re
import runpy
from pathlib import Path

import planetes

ROOT = Path(__file__).resolve().parents[1]


def test_the_python_block_of_the_readme_runs_and_prints_two_sources():
    text = (ROOT / "README.md").read_text()
    code = re.search(r"```python\n(.*?)```", text, re.S).group(1)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(code, "README.md", "exec"), {})
    assert len(out.getvalue().strip().splitlines()) == 2


def test_the_synthetic_example_runs():
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        runpy.run_path(str(ROOT / "examples" / "two_movers.py"), run_name="__main__")
    assert out.getvalue().count("z ") == 2


def test_every_function_the_readme_puts_in_bold_exists_in_the_package():
    names = re.findall(r"\*\*`([A-Za-z_]+)`\*\*", (ROOT / "README.md").read_text())
    assert names and all(hasattr(planetes, name) for name in names), names
