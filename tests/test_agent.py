import json
import time

import numpy as np
import pytest
from langchain_core.messages import AIMessage

from sec_rag_analyst import agent as agent_module
from sec_rag_analyst.agent import (
    FilingTools,
    build_agent,
    calculate,
    check_answer,
    checked_answer,
    cited_pages,
    parse_verdict,
)

# ---------- calculate ----------


def test_calculate_arithmetic():
    assert calculate("(1577 - 1373) / 1373 * 100") == str(round((1577 - 1373) / 1373 * 100, 6))
    assert calculate("-(2 ** 3)") == "-8"


def test_calculate_ignores_thousands_commas():
    assert calculate("1,577 + 23") == "1600"


def test_calculate_refuses_code_and_bad_input():
    assert calculate("__import__('os').system('ls')").startswith("error")
    assert calculate("1 / 0").startswith("error")
    assert calculate("2 +").startswith("error")


# ---------- small helpers ----------


def test_cited_pages():
    assert cited_pages("Capex was $1,577 million (page 60).") == {60}
    assert cited_pages("Yes (pages 60 and 62)") == {60, 62}
    assert cited_pages("not found") == set()


def test_parse_verdict():
    assert parse_verdict('{"supported": false, "reason": "wrong year"}') == {"supported": False, "reason": "wrong year"}
    assert parse_verdict('Sure! {"supported": true, "reason": "ok"}')["supported"] is True
    assert parse_verdict("no json here")["supported"] is True  # noise does not count against the answer


# ---------- tools on a tiny fake filing ----------

PAGES = [
    {"doc_name": "T", "page_index": 0, "page_number": 1, "text": "Cover page"},
    {"doc_name": "T", "page_index": 1, "page_number": 2, "text": "Purchases of property, plant and equipment (1,577)"},
]
CHUNKS = [{**p, "chunk_number": 0} for p in PAGES]


@pytest.fixture
def filing(tmp_path, monkeypatch):
    (tmp_path / "T.chunks.json").write_text(json.dumps(CHUNKS))
    (tmp_path / "T.pages.json").write_text(json.dumps(PAGES))
    time.sleep(0.01)  # the saved vectors must be newer than the chunks, or load_index re-embeds
    np.save(tmp_path / "T.embeddings.npy", np.array([[1.0, 0.0], [0.0, 1.0]]))

    class FakeEmbedder:
        def encode(self, text, normalize_embeddings=True):
            return np.array([0.0, 1.0]) if "property" in text else np.array([1.0, 0.0])

    monkeypatch.setattr(agent_module, "get_model", lambda: FakeEmbedder())
    return FilingTools("T", "rewrite", directory=tmp_path)


def test_search_returns_labelled_excerpts_best_first(filing):
    text, evidence = filing.search_filing("property, plant and equipment")
    assert text.startswith("[page 2] Purchases")
    assert [e["page_number"] for e in evidence] == [2, 1]


def test_read_page_and_bad_page(filing):
    text, evidence = filing.read_page(2)
    assert text == "[page 2] Purchases of property, plant and equipment (1,577)"
    assert evidence[0]["page_index"] == 1
    assert filing.read_page(9)[0].startswith("error")


def test_run_handles_unknown_tools_and_bad_arguments(filing):
    assert filing.run("delete_everything", {})[0].startswith("error")
    assert filing.run("read_page", {"page_number": "two"})[0].startswith("error")
    assert filing.run("calculate", {"expression": "2*3"}) == ("6", [])


def test_unknown_search_mode():
    with pytest.raises(ValueError):
        FilingTools("T", "magic")


# ---------- the whole graph with a scripted LLM ----------


class ScriptedChat:
    """Returns prepared replies in order, and remembers what it was sent."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    def invoke(self, messages):
        self.seen.append(messages)
        return self.replies.pop(0)


def call(name, args, id_="1"):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": id_}])


def run(filing, agent_replies, check_replies):
    graph = build_agent(
        "What was capex?", "Test 10-K", filing, ScriptedChat(agent_replies), ScriptedChat(check_replies)
    )
    start = {
        "messages": [],
        "evidence": [],
        "tool_rounds": 0,
        "check_retries": 0,
        "draft_answer": None,
        "final_answer": None,
        "check": None,
    }
    return graph.invoke(start)


def test_search_then_answer_then_check_passes(filing):
    state = run(
        filing,
        [call("search_filing", {"query": "property, plant"}), AIMessage("Capex was $1,577 million (page 2).")],
        [AIMessage('{"supported": true, "reason": "matches page 2"}')],
    )
    assert state["final_answer"] == "Capex was $1,577 million (page 2)."
    assert state["tool_rounds"] == 1
    assert {e["page_number"] for e in state["evidence"]} == {1, 2}


def test_failed_check_sends_the_agent_back_once_then_not_found(filing):
    state = run(
        filing,
        [
            call("search_filing", {"query": "capex"}),
            AIMessage("Capex was $9,999 million (page 2)."),  # draft, fails the check
            AIMessage("Capex was $8,888 million (page 2)."),  # second try, fails again
        ],
        [AIMessage('{"supported": false, "reason": "page 2 says 1,577"}')] * 2,
    )
    assert state["draft_answer"] == "Capex was $9,999 million (page 2)."
    assert state["final_answer"] == "not found"
    assert state["check_retries"] == 1


def test_answer_citing_unseen_page_fails_without_asking_the_checker(filing):
    state = run(filing, [AIMessage("Capex was $1,577 million (page 7)."), AIMessage("not found")], [])
    assert state["check"]["reason"] == "abstained"  # the retry abstained
    assert state["draft_answer"] == "Capex was $1,577 million (page 7)."
    assert state["final_answer"] == "not found"


def test_tool_round_limit_forces_an_answer(filing, monkeypatch):
    monkeypatch.setattr(agent_module, "MAX_TOOL_ROUNDS", 2)
    loops = [call("calculate", {"expression": "1+1"}, id_=str(i)) for i in range(2)]
    plain = ScriptedChat([AIMessage("not found")])
    graph = build_agent("q", "Test 10-K", filing, ScriptedChat(loops), plain)
    state = graph.invoke(
        {
            "messages": [],
            "evidence": [],
            "tool_rounds": 0,
            "check_retries": 0,
            "draft_answer": None,
            "final_answer": None,
            "check": None,
        }
    )
    assert state["tool_rounds"] == 2
    assert state["final_answer"] == "not found"
    assert "used all 2 tool rounds" in plain.seen[0][-1].content


def test_checker_sees_every_excerpt_of_a_cited_page(filing):
    # two excerpts of page 2: the shorter one holds the number (this once caused a correct answer to be rejected)
    filing.chunks = [
        {"page_index": 1, "page_number": 2, "text": "A long excerpt about liquidity without the number."},
        {"page_index": 1, "page_number": 2, "text": "Capex was 1,577."},
    ]
    checker = ScriptedChat([AIMessage('{"supported": true, "reason": "ok"}')])
    replies = [call("search_filing", {"query": "capex"}), AIMessage("Capex was 1,577 (page 2).")]
    start = {"messages": [], "evidence": [], "tool_rounds": 0, "check_retries": 0}
    start |= {"draft_answer": None, "final_answer": None, "check": None}
    build_agent("q", "Test 10-K", filing, ScriptedChat(replies), checker).invoke(start)
    prompt = checker.seen[0][0].content
    assert "long excerpt about liquidity" in prompt
    assert "Capex was 1,577." in prompt


def test_check_answer_shows_only_the_cited_pages():
    chat = ScriptedChat([AIMessage('{"supported": false, "reason": "wrong year"}')])
    evidence = [{"page_number": 60, "text": "Capex 1,577"}, {"page_number": 61, "text": "Unrelated"}]
    verdict = check_answer("What is capex?", "$1,373 million (page 60)", evidence, chat)
    assert verdict == {"supported": False, "reason": "wrong year"}
    prompt = str(chat.seen[0][0].content)
    assert "Capex 1,577" in prompt and "Unrelated" not in prompt


def test_checked_answer_replaces_only_answers_that_fail():
    evidence = [{"page_number": 60, "text": "Capex 1,577"}]
    good = ScriptedChat([AIMessage('{"supported": true, "reason": "ok"}')])
    assert checked_answer("Capex?", "1,577 (page 60)", evidence, good)[0] == "1,577 (page 60)"
    bad = ScriptedChat([AIMessage('{"supported": false, "reason": "wrong"}')])
    answer, check = checked_answer("Capex?", "1,373 (page 60)", evidence, bad)
    assert answer == "not found" and check["reason"] == "wrong"
    silent = ScriptedChat([])  # an abstention is not sent to the checker
    assert checked_answer("Capex?", "not found", evidence, silent)[0] == "not found"
