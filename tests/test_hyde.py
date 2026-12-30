import urllib.error

import numpy as np
import pytest

from sec_rag_analyst import hyde

TABLE = {"p1": [1.0, 0.0], "p2": [0.0, 1.0], hyde.QUERY_PREFIX + "q": [1.0, 0.0]}


class FakeModel:
    """Embeds by lookup so the averaging can be checked by hand."""

    def encode(self, texts, normalize_embeddings=True):
        if isinstance(texts, str):
            return np.array(TABLE[texts])
        return np.array([TABLE[t] for t in texts])


@pytest.fixture(autouse=True)
def fake_model(monkeypatch):
    monkeypatch.setattr(hyde, "get_model", lambda: FakeModel())


def test_vector_is_the_unit_mean_of_passages_and_question():
    # (p1 + p2 + q) / 3 = (2, 1) / 3 -> unit length (2, 1) / sqrt(5)
    v = hyde.hyde_vector("q", ["p1", "p2"])
    assert np.allclose(v, np.array([2, 1]) / np.sqrt(5))


def test_vector_without_question():
    v = hyde.hyde_vector("q", ["p1", "p2"], include_question=False)
    assert np.allclose(v, np.array([1, 1]) / np.sqrt(2))


def test_question_only_is_plain_dense_search():
    assert np.allclose(hyde.hyde_vector("q", []), [1.0, 0.0])


def test_nothing_to_search_with():
    with pytest.raises(ValueError):
        hyde.hyde_vector("q", [], include_question=False)


def test_ranking_best_first():
    chunk_vectors = np.array([[0.0, 1.0], [1.0, 0.0], [0.7, 0.7]])
    assert hyde.hyde_ranking(np.array([1.0, 0.0]), chunk_vectors) == [1, 2, 0]


def test_passages_use_one_seed_each_and_drop_markdown(monkeypatch):
    calls = []

    def fake_ask(prompt, options):
        calls.append(options)
        return "**Item 7.** Capital expenditures were $1,500 million."

    monkeypatch.setattr(hyde, "ask_ollama", fake_ask)
    passages = hyde.write_passages("q", n=3)
    assert [c["seed"] for c in calls] == [1, 2, 3]
    assert all(c["temperature"] == hyde.TEMPERATURE for c in calls)
    assert all(c["num_predict"] == hyde.MAX_TOKENS for c in calls)
    assert passages[0] == "Item 7. Capital expenditures were $1,500 million."


def test_looping_passage_is_retried_with_a_new_seed(monkeypatch):
    seeds = []

    def fake_ask(prompt, options):
        seeds.append(options["seed"])
        if options["seed"] == 2:  # passage 2 loops on its first seed
            raise urllib.error.HTTPError("url", 500, "token repeat limit reached", {}, None)
        return "text"

    monkeypatch.setattr(hyde, "ask_ollama", fake_ask)
    assert hyde.write_passages("q", n=3) == ["text"] * 3
    assert seeds == [1, 2, 2 + hyde.RETRY_SEED_STEP, 3]


def test_other_errors_are_not_retried(monkeypatch):
    def fake_ask(prompt, options):
        raise urllib.error.HTTPError("url", 404, "model not found", {}, None)

    monkeypatch.setattr(hyde, "ask_ollama", fake_ask)
    with pytest.raises(urllib.error.HTTPError):
        hyde.write_passages("q", n=1)
