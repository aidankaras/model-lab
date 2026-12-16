"""The pages, the figures and the result files must agree (reproduce.py --check)."""
import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def test_discordant_splits_are_unique_for_tfidf_and_rules():
    from email_triage.metrics import discordant_splits

    # LoRA 105/150 right, TF-IDF 102, rules 80; stored exact McNemar p-values 0.7011 and 0.0031
    assert discordant_splits(105, 102, 150, 0.7011) == [(15, 12)]
    assert discordant_splits(105, 80, 150, 0.0031) == [(46, 21)]
    assert len(discordant_splits(105, 67, 150, 0.0)) > 1  # zero-shot: not derivable


def test_lora_minus_derives_or_reads_the_paired_difference():
    from email_triage.metrics import lora_minus

    d = json.loads((ROOT / "results" / "email-triage" / "lora-triage.json").read_text(encoding="utf-8"))
    assert lora_minus(d, "tfidf") == (0.02, (-0.048, 0.088))
    assert lora_minus(d, "zeroshot") is None  # 24 splits fit p = 0.0
    d["acc_diff_vs_lora"] = {"tfidf": {"lora_minus_other": 0.05, "ci95": [0.01, 0.09]}}
    assert lora_minus(d, "tfidf") == (0.05, (0.01, 0.09))  # newer files store it; read, do not derive


def test_email_figure_leaves_out_the_stale_zero_shot_row():
    from email_triage.chart import render

    d = json.loads((ROOT / "results" / "email-triage" / "lora-triage.json").read_text(encoding="utf-8"))
    svg = render(d)
    assert "Not shown: Zero-shot" in svg and ">0.45<" not in svg
    d["models"]["zeroshot"]["scoring"] = "sum log-prob of full label: IMPORTANT minus SKIP"
    assert ">0.45<" in render(d)  # a rerun with the current scoring is drawn again


def test_reproduce_check_passes(capsys):
    pytest.importorskip("sklearn")  # the fixture demo runs the TF-IDF baseline
    import reproduce

    assert reproduce.main(["--check"]) == 0, capsys.readouterr().out


# --check must also fail when a page, a figure or a result file disagrees.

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
    from label_budget import report

    reproduce, tmp = repo_copy
    row = report.section()[2]["README.md"][2]  # the LoRA against TF-IDF row
    readme = tmp / "README.md"
    text = readme.read_text(encoding="utf-8")
    assert row in text
    readme.write_text(text.replace(row, row.replace("(", "(9", 1)), encoding="utf-8")
    assert reproduce.main(["--check"]) == 1
    assert "README.md is missing" in capsys.readouterr().out


def test_check_fails_on_a_changed_number_of_the_private_study(repo_copy, capsys):
    reproduce, tmp = repo_copy
    page = tmp / "docs" / "private-inbox-study.md"
    text = page.read_text(encoding="utf-8")
    old = "+2.0 points (95% CI -4.8 to +8.8"
    assert old in text
    page.write_text(text.replace(old, "+3.0 points (95% CI -4.8 to +8.8"), encoding="utf-8")
    assert reproduce.main(["--check"]) == 1
    assert "private-inbox-study.md is missing" in capsys.readouterr().out


def test_check_fails_on_a_changed_number_of_a_small_trial(repo_copy, capsys):
    reproduce, tmp = repo_copy
    page = tmp / "docs" / "grader-study.md"
    text = page.read_text(encoding="utf-8")
    old = "saved only 21% and 35% of input cost"
    assert old in text
    page.write_text(text.replace(old, "saved only 21% and 36% of input cost"), encoding="utf-8")
    assert reproduce.main(["--check"]) == 1
    assert "aching saved only 21% and 35%" in capsys.readouterr().out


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
