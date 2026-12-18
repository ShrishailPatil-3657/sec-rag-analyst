import json
from pathlib import Path

import pytest

from sec_rag_analyst.split import make_split

DATA = Path("data/financebench/data/financebench_open_source.jsonl")
SPLIT_FILE = Path("data/eval/split.json")
TYPES = ("metrics-generated", "domain-relevant", "novel-generated")


def synthetic(n_per_type: int = 50) -> list[dict]:
    """150 fake questions shaped like FinanceBench (only the two fields make_split reads)."""
    return [
        {"financebench_id": f"financebench_id_{t[:3]}_{i:03d}", "question_type": t}
        for t in TYPES
        for i in range(n_per_type)
    ]


def test_sizes_and_no_overlap():
    s = make_split(synthetic())
    assert len(s["held_out"]) == 50
    assert len(s["dev"]) == 100
    assert not set(s["dev"]) & set(s["held_out"])
    assert len(set(s["dev"]) | set(s["held_out"])) == 150


def test_quick_comes_from_dev():
    s = make_split(synthetic())
    assert len(s["quick"]) == 30
    assert set(s["quick"]) <= set(s["dev"])


def test_balanced_across_question_groups():
    qs = synthetic()
    label = {q["financebench_id"]: q["question_type"] for q in qs}
    counts = {}
    for i in make_split(qs)["held_out"]:
        counts[label[i]] = counts.get(label[i], 0) + 1
    assert all(16 <= n <= 17 for n in counts.values()) and len(counts) == 3


def test_same_seed_same_split_and_different_seed_differs():
    qs = synthetic()
    assert make_split(qs, seed=1) == make_split(qs, seed=1)
    assert make_split(qs, seed=1) != make_split(qs, seed=2)


def test_input_order_does_not_change_the_split():
    qs = synthetic()
    assert make_split(qs) == make_split(list(reversed(qs)))


def test_committed_split_file_is_consistent():
    s = json.loads(SPLIT_FILE.read_text())
    assert (len(s["dev"]), len(s["held_out"]), len(s["quick"])) == (100, 50, 30)
    assert not set(s["dev"]) & set(s["held_out"])
    assert set(s["quick"]) <= set(s["dev"])


@pytest.mark.data
@pytest.mark.skipif(not DATA.exists(), reason="FinanceBench data not present")
def test_committed_split_matches_the_generator_on_the_real_questions():
    questions = [json.loads(line) for line in DATA.read_text().splitlines()]
    assert make_split(questions) == json.loads(SPLIT_FILE.read_text())
