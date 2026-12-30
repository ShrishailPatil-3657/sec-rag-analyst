"""Build the prompt from retrieved chunks and ask a local model (Ollama) to answer."""

import json
import re
import urllib.request

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen3:8b"

RULES = (
    "You are a financial analyst assistant. Answer the question using only the excerpts below, "
    "which come from one SEC filing. Amounts are in millions of US dollars unless the text says otherwise. "
    "Numbers in brackets, like (1,577), are negative. "
    "If the excerpts do not contain the answer, reply exactly: not found. "
    "Keep the answer short and end it with the page number(s) you used, like (page 60)."
)

# Option B: the excerpts may come from several filings, so each one is labelled with its filing.
RULES_LABELLED = RULES.replace(
    "which come from one SEC filing.",
    "which may come from several SEC filings. Each excerpt is labelled with its company, form type and period. "
    "Use the excerpts from the filing the question asks about.",
)

FORM_NAMES = {"10k": "10-K", "10q": "10-Q", "8k": "8-K", "earnings": "earnings release"}


def filing_label(filing: dict) -> str:
    """A short human name for a filing, e.g. "3M 10-K, fiscal 2022" or "Amcor 10-Q, Q2 2023".

    The period comes from the doc_name: "2023Q2" -> "Q2 2023", "dated-2023-08-30" -> "dated 2023-08-30",
    otherwise the year -> "fiscal 2022".
    """
    name = filing["doc_name"]
    form = FORM_NAMES.get(filing["doc_type"].lower(), filing["doc_type"])
    if m := re.search(r"dated-(\d{4}-\d{2}-\d{2})", name):
        period = f"dated {m[1]}"
    elif m := re.search(r"_(\d{4})(Q[1-4])_", name):
        period = f"{m[2]} {m[1]}"
    else:
        period = "fiscal " + re.search(r"_(\d{4})_", name)[1]
    return f"{filing['company']} {form}, {period}"


def build_prompt(question: str, hits: list[dict], labels: dict[str, str] | None = None) -> str:
    """Rules, then each excerpt labelled with its page, then the question.

    labels (option B): {doc_name: filing_label(...)}. When given, each excerpt is labelled with its filing too,
    and the rules say the excerpts may come from several filings. Without labels the prompt is exactly the
    baseline prompt, so earlier runs stay reproducible.
    """
    excerpts = []
    for hit in hits:
        text = " ".join(hit["text"].split())  # the PDF text is full of blank lines; squeeze them
        source = f"{labels[hit['doc_name']]}, page" if labels else "page"
        excerpts.append(f"[{source} {hit['page_number']}]\n{text}")
    rules = RULES_LABELLED if labels else RULES
    return f"{rules}\n\nExcerpts:\n\n" + "\n\n".join(excerpts) + f"\n\nQuestion: {question}"


def ask_ollama(prompt: str, model: str = MODEL, options: dict | None = None) -> str:
    """Send the prompt to the local Ollama server and return the reply text.
    options: Ollama sampling options; the default {"temperature": 0} means same question, same answer."""
    body = json.dumps(
        {
            "model": model,
            "stream": False,
            "think": False,  # skip Qwen3's long reasoning so answers stay short
            "options": options if options is not None else {"temperature": 0},
            "messages": [{"role": "user", "content": prompt}],
        }
    ).encode()
    request = urllib.request.Request(OLLAMA_URL, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.load(response)["message"]["content"].strip()
