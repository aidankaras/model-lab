"""The label-budget study: split rules, choice rule, statistics and the checks on the committed files. Offline."""
import copy
import json
import random
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from label_budget import data, stats, systems  # noqa: E402
from label_budget.match_enron import build_index, find  # noqa: E402
from label_budget.slices import length_code, mark  # noqa: E402

RES = Path(__file__).parent.parent / "results" / "label-budget"


def test_groups_join_chains_of_links():
    assert data.groups(6, [(0, 1), (1, 4), (3, 5)]) == [0, 0, 2, 3, 0, 3]


def test_assign_keeps_groups_whole_and_covers_every_row():
    g = {i: i // 3 for i in range(60)}
    train, ev = data.assign(g, 30, seed=1)
    assert sorted(train + ev) == list(range(60)) and len(train) == 30
    assert not {g[r] for r in train} & {g[r] for r in ev}
    assert data.assign(g, 30, seed=1) == (train, ev) != data.assign(g, 30, seed=2)


def test_near_links_finds_repeats_but_not_unrelated_sentences():
    pytest.importorskip("sklearn")
    texts = ["Please send me the signed contract by Friday.", "please send me the signed contract by friday",
             "The river rose two feet overnight."]
    pairs, near = data.near_links(texts, ["The river rose two feet overnight"])
    assert pairs == [(0, 1)] and near == {2}


def test_match_ignores_line_wraps_and_skips_short_sentences():
    index, lengths = build_index({"train": ["Could you send the report to Pat today?", "Thanks!"]})
    assert find("Hi,\nCould you send the\n report to Pat today?\nBye", index) == {"train:0"}
    assert find("Could you send the report to Sam today?", index) == set()
    assert lengths["train:1"] == 6


def test_shared_rows_finds_messages_on_both_sides():
    split = {"train": [1, 2], "eval": [3, 4]}
    many = [[f"f{i}", ""] for i in range(11)]
    d = data.shared_rows(split, {"train:1": many, "train:3": [["f5", ""]], "train:4": [["g", ""]], "test:2": many})
    assert (d["not_linked"], d["shared_train"], d["shared_eval"]) == ([1], [1], [3])
    d = data.shared_rows(split, {"train:1": [["a", "lunch"]], "train:2": [["b", "fyi"]], "train:3": [["c", "lunch"]],
                                 "train:4": [["d", "quarterlyreport"]]})
    assert (d["short_subject"], d["short_subject_shared"]) == ([1, 2, 3], [1, 3])


def test_inner_split_is_stratified_and_complete():
    y = [1] * 30 + [0] * 70
    fit, check = systems.inner_split(y, seed=3)
    assert sorted(fit + check) == list(range(100))
    assert len(check) == 20 and sum(y[i] for i in check) == 6


def test_pick_prefers_accuracy_then_loss_then_order():
    t = [{"acc": .7, "loss": .5}, {"acc": .8, "loss": .6}, {"acc": .8, "loss": .4}, {"acc": .8, "loss": .4}]
    assert systems.pick(t) == 2


def test_every_system_tries_six_settings():
    assert {len(set(v)) for v in systems.SETTINGS.values()} == {6}


def test_f1_and_paired_matrix_by_hand():
    gold = np.array([1, 1, 0, 0])
    a, b = np.array([1, 0, 1, 0]), np.array([1, 1, 1, 1])
    assert stats.accuracy(a, gold) == 0.5 and stats.f1(a, gold) == 0.5
    assert stats.paired_matrix([a], [b], gold)[:, 0].tolist() == [0, -1, 0, 1]
    with pytest.raises(ValueError):
        stats.paired_matrix([a], [b[:3]], gold)


def test_bootstrap_covers_about_as_often_as_it_says():
    """Simulated studies with a known gap of 3 points: a 97.5% interval should rarely miss it."""
    rng = np.random.RandomState(5)
    miss = 0
    for k in range(60):
        base = 0.03 + rng.normal(0, 0.02, 10)  # the gap differs from draw to draw
        u = rng.random_sample((400, 10))
        diff = np.where(u < 0.1 + base, 1, np.where(u > 0.9, -1, 0))
        _, lo, hi = stats.two_way_bootstrap(diff, list(range(400)), 0.975, reps=400, seed=k)
        miss += not lo <= 0.03 <= hi
    assert miss <= 6


def test_bootstrap_counts_a_group_once():
    """Copies of one sentence must not make the interval narrower."""
    rng = np.random.RandomState(0)
    diff = rng.randint(-1, 2, (50, 4))
    same = stats.two_way_bootstrap(diff, list(range(50)), 0.95, reps=500)
    copies = stats.two_way_bootstrap(np.repeat(diff, 5, axis=0), [i for i in range(50) for _ in range(5)], 0.95, reps=500)
    assert copies == pytest.approx(same)


def test_power_rises_with_the_gap_and_is_alpha_at_zero():
    assert stats.power(0.0, 0.01, 10, 0.025) == pytest.approx(0.025, abs=0.003)
    assert stats.power(0.02, 0.01, 10, 0.025) < stats.power(0.04, 0.01, 10, 0.025)


def test_slices_codes():
    assert [length_code(" ".join(["w"] * n)) for n in (8, 9, 20, 21)] == [0, 1, 1, 2]
    m = mark(["Can you call?", "It rained."], ["can you call"], "01")
    assert m["question mark"] == "10" and m["request cue"] == "10" and m["found in Enron"] == "01"
    assert m["words seen on the training side"] == "10"


def test_blind_labels_file_matches_its_header():
    d = json.loads((RES / "blind-labels.json").read_text(encoding="utf-8"))
    assert d["n"] == len(d["rows"]) == 100
    assert d["disagree"] == sum(r["reader"] != r["dataset"] for r in d["rows"]) == 17


@pytest.fixture(scope="module")
def committed():
    from label_budget import analyze

    if not (RES / "runs.jsonl").exists():
        pytest.skip("the main run has not been collected yet")
    return analyze, analyze.read()


def test_committed_files_pass_validation(committed):
    analyze, (split, runs, slices) = committed
    assert analyze.validate(split, runs, slices) == []


def test_validation_catches_faults_of_different_kinds(committed):
    analyze, (split, runs, slices) = committed

    def after(change):
        s, r = copy.deepcopy(split), copy.deepcopy(runs)
        change(s, r)
        return " ".join(analyze.validate(s, r, slices))

    assert "both sides" in after(lambda s, r: s["train"].append(s["eval"][0]))
    assert "does not hold every planned run" in after(lambda s, r: r.pop())
    assert "do not cover" in after(lambda s, r: r[0].update(eval=r[0]["eval"][1:]))
    assert "does not follow the rule" in after(lambda s, r: r[0]["tuning"][1].update(acc=2.0))


def test_summary_is_what_the_code_computes(committed):
    analyze, files = committed
    assert (RES / "summary.json").read_text(encoding="utf-8") == analyze.render(analyze.summarize(*files))


def test_one_changed_prediction_changes_the_summary(committed):
    analyze, (split, runs, slices) = committed
    r = copy.deepcopy(runs)
    k = next(i for i, x in enumerate(r) if (x["system"], x["n"]) == ("lora", 256))
    r[k]["eval"] = ("0" if r[k]["eval"][0] == "1" else "1") + r[k]["eval"][1:]
    assert analyze.summarize(split, r, slices) != json.loads((RES / "summary.json").read_text(encoding="utf-8"))


def test_pages_are_rounded_once(committed):
    """18,331 of 24,040 is 76.2521%. Cut to four decimals first (0.7625) it would print as 76.2%."""
    from label_budget import report

    _, (split, runs, _) = committed
    lora = [r["eval"] for r in runs if (r["system"], r["n"]) == ("lora", 256)]
    right = sum(a == b for e in lora for a, b in zip(e, split["eval_labels"]))
    assert (right, len(lora) * len(split["eval_labels"])) == (18331, 24040)
    row = next(x for x in report.section()[2]["README.md"] if x.startswith("| 256 (planned)"))
    assert row.split("|")[-2].strip().startswith("76.3% ")


def test_printed_numbers_come_from_exact_counts(committed):
    """Every accuracy and gap of the levels and sizes tables, recomputed here as a fraction and rounded half up."""
    from fractions import Fraction

    from label_budget import report

    def one_decimal(x: Fraction) -> str:
        n = int(abs(x) * 1000 + Fraction(1, 2))
        return f"{'-' if x < 0 and n else ''}{n // 10}.{n % 10}"

    analyze, (split, runs, slices) = committed
    acc = {}
    for s in ("tfidf", "embed", "lora"):
        for n in (64, 128, 256, 512):
            e = [r["eval"] for r in runs if (r["system"], r["n"]) == (s, n)]
            acc[s, n] = Fraction(sum(a == b for x in e for a, b in zip(x, split["eval_labels"])), sum(map(len, e)))
    s = analyze.summarize(split, runs, slices)
    for line, n in zip(report.levels_table(s)[2:], (64, 128, 256, 512)):
        assert [c.split("%")[0].strip() for c in line.split("|")[3:6]] == [one_decimal(acc[k, n]) for k in report.ORDER]
    for line, n in zip(report.sizes_table(s)[2:], (64, 128, 512)):
        got = [c.split("(")[0].strip().lstrip("+") for c in line.split("|")[2:4]]
        assert got == [one_decimal(acc["lora", n] - acc[o, n]) for o in ("tfidf", "embed")]


def test_verdict_follows_the_plan():
    from label_budget.analyze import verdict

    assert verdict(0.045, 0.08) == "better, by a gap that matters"
    assert verdict(0.01, 0.08) == "better, size open"
    assert verdict(-0.02, 0.03) == "no gain that matters"
    assert verdict(-0.02, 0.05) == "undecided"
    assert verdict(-0.05, -0.01) == "worse"


def test_draws_are_seeded():
    from label_budget.run import draw_rows

    rows = list(range(1000))
    assert draw_rows("main", 64, 0, rows) == draw_rows("main", 64, 0, rows) != draw_rows("main", 64, 1, rows)
    assert len(set(draw_rows("main", 64, 0, random.sample(rows, 1000)))) == 64
