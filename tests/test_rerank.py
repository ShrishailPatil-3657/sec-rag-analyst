import numpy as np

from sec_rag_analyst import rerank as rerank_module
from sec_rag_analyst.rerank import rerank, retrieve_reranked

CHUNKS = [
    {"text": "risk factors"},
    {"text": "capital expenditures were 1,577"},
    {"text": "exhibit list"},
    {"text": "dividends paid"},
]


def fake_scores(pairs):
    """A stand-in for the cross-encoder: a chunk scores 1 if it mentions 'capital', 0.5 if it mentions 'dividends'."""
    return [1.0 if "capital" in text else 0.5 if "dividends" in text else 0.0 for _, text in pairs]


def test_rerank_puts_best_scored_candidate_first():
    assert rerank("capex?", [0, 1, 2, 3], CHUNKS, score_fn=fake_scores, top_k=2) == [1, 3]


def test_rerank_only_returns_candidates_it_was_given():
    # chunk 1 would score best, but it is not a candidate
    result = rerank("capex?", [0, 2, 3], CHUNKS, score_fn=fake_scores, top_k=5)
    assert result[0] == 3
    assert 1 not in result


def test_rerank_scores_all_pairs_in_one_call_with_question_and_text():
    calls = []

    def spy(pairs):
        calls.append(pairs)
        return [0.0] * len(pairs)

    rerank("capex?", [2, 0], CHUNKS, score_fn=spy, top_k=1)
    assert len(calls) == 1
    assert calls[0] == [("capex?", "exhibit list"), ("capex?", "risk factors")]


def test_rerank_respects_top_k():
    assert len(rerank("q", [0, 1, 2, 3], CHUNKS, score_fn=fake_scores, top_k=3)) == 3


def test_merge_gives_the_first_stage_order_a_vote(monkeypatch):
    monkeypatch.setattr(rerank_module, "dense_ranking", lambda question, vectors, n: [0, 2, 1, 3])

    def run(merge):
        hits = retrieve_reranked(
            "dense", "capex?", CHUNKS, np.zeros((4, 1)), None, top_k=4, score_fn=fake_scores, merge=merge
        )
        return [CHUNKS.index({"text": h["text"]}) for h in hits]

    assert run(merge=False) == [1, 3, 0, 2]  # the reranker order alone
    assert run(merge=True) == [0, 1, 2, 3]  # both orders count; ties keep the first-stage order
