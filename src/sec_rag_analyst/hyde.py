"""HyDE (Hypothetical Document Embeddings): search with made-up answer passages instead of the bare question.

Paper: Gao et al., "Precise Zero-Shot Dense Retrieval without Relevance Labels", arXiv 2212.10496.
1. An LLM writes N passages that answer the question (temperature 0.7). Their facts and numbers may be wrong;
   they are only used to search, never to answer.
2. Each passage is embedded as a document (no query prefix), the question is embedded as a query (with it).
3. The search vector is the average of the N passage vectors and the question vector (the paper's eq. 8).
Chunks are then ranked by similarity to that vector, exactly as in dense search.

Why it could help here: a question and its answer page share few words (median 32% on dev), and dense search
compares question wording with filing wording. A passage written like a filing should sit closer to the page.
"""

import urllib.error

import numpy as np

from sec_rag_analyst.generation import ask_ollama
from sec_rag_analyst.retrieval import QUERY_PREFIX, get_model

N_PASSAGES = 8  # the paper samples 8
TEMPERATURE = 0.7  # the paper's setting: varied passages, not 8 copies of one
# Token cap per passage. Sampling at 0.7 sometimes loops without stopping (one call ran 5 minutes), and the
# embedding model reads only the first 512 tokens, so nothing past this is ever used. Typical passages: ~200.
MAX_TOKENS = 512
# The paper words its instruction per dataset ("Please write a financial article passage to answer the question"
# for FiQA). Ours asks for filing wording because the corpus is filings. Fixed before the first run, not tuned.
PROMPT = (
    "Please write a passage from a company's SEC filing (annual report, quarterly report or earnings release) "
    "that answers the question. Write it the way the filing itself would, using the line items and figures "
    "it would show. Reply with the passage only.\n\nQuestion: {question}"
)


RETRY_SEED_STEP = 100  # a passage that loops is retried with seed + 100, then + 200


def write_passages(question: str, n: int = N_PASSAGES, temperature: float = TEMPERATURE) -> list[str]:
    """Ask the local model for n hypothetical answer passages. Seeds 1..n make the run repeatable.

    Sampling sometimes gets stuck repeating itself, and Ollama then aborts the call with HTTP 500
    ("token repeat limit reached"). That passage is retried with a new seed, which is just as repeatable."""
    passages = []
    for seed in range(1, n + 1):
        for attempt in range(3):
            try:
                text = ask_ollama(
                    PROMPT.format(question=question),
                    options={
                        "temperature": temperature,
                        "seed": seed + attempt * RETRY_SEED_STEP,
                        "num_predict": MAX_TOKENS,
                    },
                )
                break
            except urllib.error.HTTPError as error:
                if error.code != 500 or attempt == 2:
                    raise
                print(f"  passage {seed} aborted by the model server, retrying with a new seed", flush=True)
        passages.append(text.replace("**", ""))
    return passages


def hyde_vector(question: str, passages: list[str], include_question: bool = True) -> np.ndarray:
    """The search vector: the mean of the passage embeddings (and the question embedding), unit length."""
    model = get_model()
    vectors = list(model.encode(passages, normalize_embeddings=True)) if passages else []
    if include_question:
        vectors.append(model.encode(QUERY_PREFIX + question, normalize_embeddings=True))
    if not vectors:
        raise ValueError("need at least one passage or the question")
    mean = np.mean(vectors, axis=0)
    return mean / np.linalg.norm(mean)


def hyde_ranking(search_vector: np.ndarray, vectors: np.ndarray, n: int = 50) -> list[int]:
    """Chunk positions ranked by similarity to the HyDE vector, best first (same scoring as dense search)."""
    return list(np.argsort(vectors @ search_vector)[::-1][:n])
