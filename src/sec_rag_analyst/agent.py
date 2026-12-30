"""A small tool-calling agent for one SEC filing, built by hand with LangGraph.

The graph (a loop with a check at the end):

    START -> agent --(asks for a tool)--> tools --> agent      (repeats, at most MAX_TOOL_ROUNDS times)
               |
               +--(gives an answer)--> self_check --(supported)--> END
                                           |
                                           +--(not supported, one retry left)--> agent  (with the checker's reason)
                                           +--(not supported again)--> END with "not found"

- agent:      the LLM reads the conversation so far and either asks for tools or answers.
- tools:      runs the tools the LLM asked for and adds their results to the conversation.
- self_check: a second LLM call checks that the answer is supported by the pages it cites.

Tools: search_filing(query), read_page(page_number), calculate(expression).
State: the messages so far, every excerpt or page the agent saw (the evidence), and counters.
"""

import ast
import json
import operator
import re
from pathlib import Path
from typing import Annotated, TypedDict

import numpy as np
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph

from sec_rag_analyst.generation import MODEL
from sec_rag_analyst.hyde import hyde_ranking, hyde_vector, write_passages
from sec_rag_analyst.judge import is_not_found
from sec_rag_analyst.retrieval import PROCESSED_DIR, QUERY_PREFIX, get_model, load_index

MAX_TOOL_ROUNDS = 6  # tool rounds before the agent must answer with what it has
MAX_CHECK_RETRIES = 1  # how often a failed self-check sends the agent back to work
NUM_CTX = 16384  # the agent's context window in tokens: room for several searches and a page or two
TOP_K = 5  # excerpts per search
PAGE_CHARS = 6000  # read_page returns at most this many characters
SEARCH_MODES = ("rewrite", "hyde")  # the agent's own query alone, or HyDE (8 passages) on the agent's query

SYSTEM_PROMPT = """You are a financial analyst answering a question about one SEC filing: {filing}.
You can see the filing only through your tools:
- search_filing: search the filing. Write the query in the words the filing itself would use, such as
  line-item names ("purchases of property, plant and equipment", "total current liabilities"). If the
  results do not contain what you need, search again with different words.
- read_page: read a whole page, for example when a table in an excerpt is cut off.
- calculate: do every arithmetic step with this tool. Never calculate in your head.
Amounts are in millions of US dollars unless the text says otherwise. Numbers in brackets, like (1,577), are
negative. In tables, check which column is the year you need.
When you are done, reply with a short answer that ends with the page number(s) you used, like (page 60).
If the filing does not contain what you need, reply exactly: not found."""

CHECK_PROMPT = """You check an analyst's answer against the filing pages it cites.
Question: {question}
Answer: {answer}

Cited pages:
{pages}

Is every fact and number in the answer supported by the cited pages, and is any arithmetic correct?
Reply with JSON only: {{"supported": true or false, "reason": "one short sentence"}}"""


# ---------- tools ----------


def calculate(expression: str) -> str:
    """Evaluate arithmetic safely: numbers, + - * / ** and brackets only (no names, no function calls)."""
    operators = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos,
    }

    def value(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in operators:
            return operators[type(node.op)](value(node.left), value(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in operators:
            return operators[type(node.op)](value(node.operand))
        raise ValueError("only numbers, + - * / ** and brackets are allowed")

    try:
        result = value(ast.parse(expression.replace(",", ""), mode="eval").body)
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError) as error:
        return f"error: {error}"
    return str(round(result, 6))


def squeeze(text: str) -> str:
    """PDF text is full of blank lines and runs of spaces; join it into one line."""
    return " ".join(text.split())


class FilingTools:
    """The three tools, bound to one filing. Every result also records what the agent saw (the evidence)."""

    def __init__(self, doc_name: str, search_mode: str = "rewrite", directory: Path = PROCESSED_DIR):
        if search_mode not in SEARCH_MODES:
            raise ValueError(f"search_mode must be one of {SEARCH_MODES}")
        self.search_mode = search_mode
        self.chunks, self.vectors = load_index(doc_name, directory)
        self.pages = json.loads((directory / f"{doc_name}.pages.json").read_text(encoding="utf-8"))

    def search_filing(self, query: str) -> tuple[str, list[dict]]:
        if self.search_mode == "hyde":
            order = hyde_ranking(hyde_vector(query, write_passages(query)), self.vectors, n=TOP_K)
        else:
            query_vector = get_model().encode(QUERY_PREFIX + query, normalize_embeddings=True)
            order = list(np.argsort(self.vectors @ query_vector)[::-1][:TOP_K])
        hits = [self.chunks[i] for i in order]
        text = "\n\n".join(f"[page {c['page_number']}] {squeeze(c['text'])}" for c in hits)
        return text, [{"page_index": c["page_index"], "page_number": c["page_number"], "text": c["text"]} for c in hits]

    def read_page(self, page_number: int) -> tuple[str, list[dict]]:
        if not 1 <= page_number <= len(self.pages):
            return f"error: the filing has pages 1 to {len(self.pages)}", []
        page = self.pages[page_number - 1]
        text = squeeze(page["text"])[:PAGE_CHARS]
        return f"[page {page_number}] {text}", [
            {"page_index": page["page_index"], "page_number": page_number, "text": text}
        ]

    def run(self, name: str, args: dict) -> tuple[str, list[dict]]:
        """Run one tool call from the LLM. Bad calls return an error message the LLM can read and fix."""
        try:
            if name == "search_filing":
                return self.search_filing(str(args["query"]))
            if name == "read_page":
                return self.read_page(int(args["page_number"]))
            if name == "calculate":
                return calculate(str(args["expression"])), []
        except (KeyError, TypeError, ValueError) as error:
            return f"error: bad arguments for {name}: {error}", []
        return f"error: there is no tool called {name}", []


# What the LLM sees of the tools: name, description and arguments (JSON schema). The descriptions matter: they are
# how the model decides which tool to use.
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "search_filing",
            "description": "Search the filing. Returns the 5 most relevant excerpts, each labelled with its page.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "What to look for, in filing wording."}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_page",
            "description": "Read one whole page of the filing, for example to see a full table.",
            "parameters": {
                "type": "object",
                "properties": {"page_number": {"type": "integer", "description": "The page number, as in [page 60]."}},
                "required": ["page_number"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate an arithmetic expression exactly, e.g. (1577 - 1373) / 1373 * 100.",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string", "description": "Numbers, + - * / ** and brackets."}},
                "required": ["expression"],
            },
        },
    },
]


# ---------- state ----------


class AgentState(TypedDict):
    # Annotated with operator.add: a node returns only its new items, and LangGraph appends them to the list.
    messages: Annotated[list[AnyMessage], operator.add]
    evidence: Annotated[list[dict], operator.add]
    # Plain fields: a node's returned value replaces the old one.
    tool_rounds: int
    check_retries: int
    draft_answer: str | None  # the agent's first answer, before any self-check (for the ablation)
    final_answer: str | None
    check: dict | None


# ---------- graph ----------


def cited_pages(answer: str) -> set[int]:
    """Page numbers cited in an answer: "(page 60)", "(pages 60 and 62)", "pages 60, 61" -> {60, 61, 62}."""
    numbers = set()
    for match in re.finditer(r"pages?\s+([\d,\s and&-]+)", answer, flags=re.IGNORECASE):
        numbers.update(int(n) for n in re.findall(r"\d+", match.group(1)))
    return numbers


def check_answer(question: str, answer: str, evidence: list[dict], chat) -> dict:
    """Ask the LLM whether the cited pages support the answer. Returns {"supported": bool, "reason": str}.

    evidence: every excerpt the answering model saw ({"page_number", "text"}); the checker gets those of cited pages.
    """
    cited = cited_pages(answer)
    seen = {}  # cited page number -> every different text the model saw for it
    for item in evidence:
        texts = seen.setdefault(item["page_number"], []) if item["page_number"] in cited else None
        if texts is not None and squeeze(item["text"]) not in texts:
            texts.append(squeeze(item["text"]))
    if not seen:
        return {"supported": False, "reason": "the answer cites no page that the tools returned"}
    pages = "\n\n".join(f"[page {n}] {' ... '.join(texts)}" for n, texts in sorted(seen.items()))
    reply = chat.invoke([HumanMessage(CHECK_PROMPT.format(question=question, answer=answer, pages=pages))])
    return parse_verdict(str(reply.content))


def checked_answer(question: str, answer: str, evidence: list[dict], chat) -> tuple[str, dict]:
    """The self-check for a pipeline without a loop: (the answer, or "not found" if its check failed; the check)."""
    if is_not_found(answer):  # nothing to check
        return answer, {"supported": True, "reason": "abstained"}
    check = check_answer(question, answer, evidence, chat)
    return (answer if check["supported"] else "not found"), check


def build_agent(question: str, filing: str, tools: FilingTools, chat_with_tools, chat):
    """Build and compile the graph for one question.

    chat_with_tools: the LLM with the tool schemas attached (it may answer or ask for tools).
    chat:            the same LLM without tools (for the forced final answer and for the self-check).
    Both only need an .invoke(messages) method, so tests can pass simple fakes.
    """
    system = SystemMessage(SYSTEM_PROMPT.format(filing=filing))

    def agent(state: AgentState) -> dict:
        if state["tool_rounds"] >= MAX_TOOL_ROUNDS:  # out of tool rounds: answer with what is there
            nudge = HumanMessage(f"You have used all {MAX_TOOL_ROUNDS} tool rounds. Answer now, or reply: not found.")
            return {"messages": [nudge, chat.invoke([system, *state["messages"], nudge])]}
        return {"messages": [chat_with_tools.invoke([system, *state["messages"]])]}

    def run_tools(state: AgentState) -> dict:
        results, evidence = [], []
        for call in state["messages"][-1].tool_calls:
            text, seen = tools.run(call["name"], call["args"])
            results.append(ToolMessage(content=text, tool_call_id=call["id"], name=call["name"]))
            evidence.extend(seen)
        return {"messages": results, "evidence": evidence, "tool_rounds": state["tool_rounds"] + 1}

    def self_check(state: AgentState) -> dict:
        answer = str(state["messages"][-1].content).strip()
        update = {"draft_answer": state["draft_answer"] if state["draft_answer"] is not None else answer}
        if is_not_found(answer):  # nothing to check
            return {**update, "final_answer": "not found", "check": {"supported": True, "reason": "abstained"}}
        verdict = check_answer(question, answer, state["evidence"], chat)
        if verdict["supported"]:
            return {**update, "final_answer": answer, "check": verdict}
        if state["check_retries"] < MAX_CHECK_RETRIES:  # send the agent back with the reason
            feedback = HumanMessage(
                f"A check found a problem with your answer: {verdict['reason']} "
                "Use the tools to fix it, or reply: not found."
            )
            return {**update, "messages": [feedback], "check": verdict, "check_retries": state["check_retries"] + 1}
        return {**update, "final_answer": "not found", "check": verdict}  # failed twice: prefer not found to a guess

    def after_agent(state: AgentState) -> str:
        return "tools" if state["messages"][-1].tool_calls else "self_check"

    def after_check(state: AgentState) -> str:
        return END if state["final_answer"] is not None else "agent"

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent)
    graph.add_node("tools", run_tools)
    graph.add_node("self_check", self_check)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", after_agent, ["tools", "self_check"])
    graph.add_edge("tools", "agent")
    graph.add_conditional_edges("self_check", after_check, ["agent", END])
    return graph.compile()


def parse_verdict(text: str) -> dict:
    """Read the checker's JSON. If it is not valid JSON, count the answer as supported (do not punish noise)."""
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    try:
        data = json.loads(match.group(0)) if match else {}
        return {"supported": bool(data["supported"]), "reason": str(data.get("reason", ""))}
    except json.JSONDecodeError, KeyError, TypeError:
        return {"supported": True, "reason": f"unreadable check reply: {text[:100]}"}


def make_chats(model: str = MODEL):
    """The local model through LangChain: one copy with the tools attached, one without."""
    from langchain_ollama import ChatOllama

    chat = ChatOllama(model=model, temperature=0, reasoning=False, num_ctx=NUM_CTX, num_predict=1024)
    return chat.bind_tools(TOOL_SCHEMAS), chat


def run_agent(question: str, doc_name: str, filing: str, search_mode: str = "rewrite", chats=None) -> dict:
    """Answer one question. Returns the final and draft answers, the evidence, the self-check and a trace."""
    tools = FilingTools(doc_name, search_mode)
    chat_with_tools, chat = chats or make_chats()
    graph = build_agent(question, filing, tools, chat_with_tools, chat)
    start = {
        "messages": [HumanMessage(question)],
        "evidence": [],
        "tool_rounds": 0,
        "check_retries": 0,
        "draft_answer": None,
        "final_answer": None,
        "check": None,
    }
    state = graph.invoke(start, {"recursion_limit": 4 * (MAX_TOOL_ROUNDS + 2)})
    trace = []
    for message in state["messages"]:
        for call in getattr(message, "tool_calls", None) or []:
            trace.append({"tool": call["name"], "args": call["args"]})
    return {
        "answer": state["final_answer"],
        "draft_answer": state["draft_answer"],
        "evidence": state["evidence"],
        "check": state["check"],
        "tool_rounds": state["tool_rounds"],
        "check_retries": state["check_retries"],
        "trace": trace,
    }
