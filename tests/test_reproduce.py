"""The README's headline numbers, the figures and the result files must agree (reproduce.py --check)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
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
