"""What the README and the tour show must be what the code prints today."""

import json
import re
import runpy
from pathlib import Path

import pytest

from contraction_orbits.mondeq import CHECKPOINT, TEST_IMAGES

ROOT = Path(__file__).resolve().parent.parent
HAS_DATA = all((ROOT / "data" / file.name).is_file() for file in (CHECKPOINT, TEST_IMAGES))
needs_data = pytest.mark.skipif(not HAS_DATA, reason="run examples/mondeq_window.py first")


def readme_blocks(language):
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    return re.findall(rf"^```{language}\n(.*?)^```", text, re.S | re.M)


@pytest.mark.parametrize(
    "position, example",
    [
        (0, "quickstart.py"),
        (1, "threshold_certificate.py"),
        pytest.param(2, "mondeq_window.py", marks=needs_data),
    ],
)
def test_sample_outputs_in_the_readme(position, example, monkeypatch, capsys):
    sample = readme_blocks("text")[position].removeprefix(f"$ python examples/{example}\n")
    path = str(ROOT / "examples" / example)
    monkeypatch.setattr("sys.argv", [path])
    runpy.run_path(path, run_name="__main__")
    shown = re.split(r"^\.\.\.\n", sample, flags=re.M)  # a line "..." stands for a cut
    assert re.fullmatch(".*".join(map(re.escape, shown)), capsys.readouterr().out, re.S)


def test_api_example_in_the_readme():
    (code,) = readme_blocks("python")
    names = {}
    exec(code, names)
    answers = re.findall(r"^(class_is_certified\(.*\))  # (\[.*\])$", code, re.M)
    assert len(answers) == 2
    for call, answer in answers:
        assert str(eval(call, names)) == answer


def test_the_tour_prints_what_it_shows(monkeypatch, capsys):
    monkeypatch.setenv("MPLBACKEND", "agg")
    pyplot = pytest.importorskip("matplotlib.pyplot")
    monkeypatch.setattr(pyplot, "show", lambda: pyplot.close("all"))
    monkeypatch.chdir(ROOT)  # the last cell reads data/

    notebook = json.loads((ROOT / "examples/tour.ipynb").read_text(encoding="utf-8"))
    cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    names = {}
    for cell in cells if HAS_DATA else cells[:-1]:
        exec("".join(cell["source"]), names)
        stored = [text for output in cell["outputs"] for text in output.get("text", [])]
        assert capsys.readouterr().out == "".join(stored)
