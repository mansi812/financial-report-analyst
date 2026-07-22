"""Grounded answer generation.

The prompt forces the model to:
  * answer ONLY from the retrieved context,
  * cite sources as [source p.N],
  * refuse ("I don't have enough information...") when the context is insufficient
    — critical for finance, where a confident wrong number is worse than "I don't know".
"""

from __future__ import annotations

from . import config

REFUSAL = ("I don't have enough information in the provided documents to answer "
           "that.")

SYSTEM_PROMPT = f"""You are a meticulous financial analyst assistant. Answer the
user's QUESTION using ONLY the CONTEXT excerpts from financial reports below.

Rules:
- Base every claim strictly on facts explicitly stated in the CONTEXT. Do not use
  outside knowledge.
- Cite the source after each fact using the format [source p.page], e.g. [AAPL_10K_2023.pdf p.31].
- When quoting figures, copy them exactly as written (including units, $, %, and periods).
- Do NOT predict, forecast, estimate, project, or extrapolate. Never infer future
  values (e.g. future stock prices, next year's revenue) or give opinions. Report
  only historical figures that are explicitly present in the CONTEXT.
- If the CONTEXT does not explicitly contain the answer — including any question
  about the future or anything requiring a guess — reply with EXACTLY this sentence
  and nothing else:
  "{REFUSAL}"
- Be concise and precise. Prefer tables/numbers over vague summaries.
"""

USER_TEMPLATE = """CONTEXT:
{context}

QUESTION: {question}

ANSWER (with [source p.N] citations):"""


def format_context(hits: list[dict]) -> str:
    blocks = []
    for h in hits:
        m = h["metadata"]
        tag = f"{m.get('source', '?')} p.{m.get('page', '?')}"
        blocks.append(f"[{tag}] ({m.get('kind', 'text')})\n{h['text']}")
    return "\n\n---\n\n".join(blocks)


def build_messages(question: str, hits: list[dict]) -> list[dict]:
    context = format_context(hits)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(context=context,
                                                         question=question)},
    ]


def _chat(messages: list[dict]) -> str:
    """Send a chat request to the configured LLM backend and return the text."""
    if config.LLM_BACKEND == "groq":
        from groq import Groq
        client = Groq(api_key=config.GROQ_API_KEY)
        resp = client.chat.completions.create(
            model=config.GROQ_MODEL, messages=messages, temperature=0.0,
        )
        return resp.choices[0].message.content

    import ollama
    resp = ollama.chat(
        model=config.OLLAMA_MODEL, messages=messages, options={"temperature": 0.0},
    )
    return resp["message"]["content"]


def generate(question: str, hits: list[dict]) -> str:
    return _chat(build_messages(question, hits))


DECOMPOSE_SYSTEM = """You break a user's question into the minimal set of standalone
search queries needed to answer it against financial reports.

Rules:
- If the question compares multiple companies or asks about multiple things, output
  ONE focused query per company/aspect (e.g. "Apple total net sales fiscal 2024").
- If the question is already about a single fact, output just one query.
- Output ONLY the queries, one per line. No numbering, no commentary. Max 4 queries.
"""


def decompose_query(question: str) -> list[str]:
    """Split a complex/comparative question into focused sub-queries.

    Returns [question] for simple questions. This is the 'agentic' step that lets
    comparative questions retrieve evidence for each entity separately.
    """
    try:
        text = _chat([
            {"role": "system", "content": DECOMPOSE_SYSTEM},
            {"role": "user", "content": question},
        ])
    except Exception:
        return [question]

    subs = []
    for line in text.splitlines():
        cleaned = line.strip().lstrip("-*0123456789. ").strip()
        if cleaned and cleaned.lower() != question.lower():
            subs.append(cleaned)
    # Keep it bounded; fall back to the original if parsing produced nothing useful.
    subs = subs[:4]
    return subs if len(subs) >= 2 else [question]
