"""The README's headline numbers, the figures and the result files must agree (reproduce.py --check)."""
import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def test_discordant_splits_are_unique_for_tfidf_and_rules():
    import reproduce

    # LoRA 105/150 right, TF-IDF 102, rules 80; stored exact McNemar p-values 0.7011 and 0.0031
    assert reproduce.discordant_splits(105, 102, 150, 0.7011) == [(15, 12)]
    assert reproduce.discordant_splits(105, 80, 150, 0.0031) == [(46, 21)]
    assert len(reproduce.discordant_splits(105, 67, 150, 0.0)) > 1  # zero-shot: not derivable


def test_reproduce_check_passes(capsys):
    pytest.importorskip("sklearn")  # the fixture demo runs the TF-IDF baseline
    import reproduce

    assert reproduce.main(["--check"]) == 0, capsys.readouterr().out


# --check must also fail when the README, a figure or a result file disagrees.

@pytest.fixture
def repo_copy(tmp_path, monkeypatch):
    pytest.importorskip("sklearn")
    import reproduce

    for d in ("docs", "tests/fixtures"):
        shutil.copytree(ROOT / d, tmp_path / d)
    shutil.copy(ROOT / "README.md", tmp_path / "README.md")
    monkeypatch.setattr(reproduce, "ROOT", tmp_path)
    return reproduce, tmp_path


def test_check_fails_on_a_changed_readme_number(repo_copy, capsys):
    reproduce, tmp = repo_copy
    readme = tmp / "README.md"
    text = readme.read_text(encoding="utf-8")
    old = "+2.0 points (95% CI -4.8 to +8.8"
    assert old in text
    readme.write_text(text.replace(old, "+3.0 points (95% CI -4.8 to +8.8"), encoding="utf-8")
    assert reproduce.main(["--check"]) == 1
    assert "README.md is missing" in capsys.readouterr().out


def test_check_fails_on_a_changed_other_experiments_number(repo_copy, capsys):
    reproduce, tmp = repo_copy
    readme = tmp / "README.md"
    text = readme.read_text(encoding="utf-8")
    old = "saved only 21% and 35% of input cost"
    assert old in text
    readme.write_text(text.replace(old, "saved only 21% and 36% of input cost"), encoding="utf-8")
    assert reproduce.main(["--check"]) == 1
    assert "README.md is missing: saved only 21% and 35%" in capsys.readouterr().out


def test_check_fails_on_a_changed_figure(repo_copy, capsys):
    reproduce, tmp = repo_copy
    svg = tmp / "docs" / "grader-passes.svg"
    svg.write_bytes(svg.read_bytes() + b"\n")
    assert reproduce.main(["--check"]) == 1
    assert "docs/grader-passes.svg differs" in capsys.readouterr().out


def test_check_fails_on_a_changed_result(repo_copy, tmp_path, monkeypatch, capsys):
    reproduce, _ = repo_copy
    d = json.loads(reproduce.EMAIL.read_text(encoding="utf-8"))
    d["models"]["lora"]["acc"] = 0.71
    bad = tmp_path / "lora-triage.json"
    bad.write_text(json.dumps(d), encoding="utf-8")
    monkeypatch.setattr(reproduce, "EMAIL", bad)
    assert reproduce.main(["--check"]) == 1
    assert "lora: acc recomputed" in capsys.readouterr().out
