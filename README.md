# Financial Report Analyst 📊

> A RAG agent that answers questions about financial reports (10-Ks, earnings)
> **grounded in the source documents**, with page-level citations, table-aware
> retrieval, and honest "I don't know" behavior.

**Capability shown:** retrieval + grounding, hybrid search, reranking, evaluation
**Stack:** Python · sentence-transformers · ChromaDB · rank-bm25 · pdfplumber · Ollama · Streamlit

![demo](docs/demo.gif)

<!-- Add links once hosted:  **Live demo:** <url>  ·  **Video walkthrough:** <url> -->

---

## Problem
Analysts and investors spend hours hunting through hundreds of pages of 10-Ks and
earnings reports for specific figures and disclosures. A plain LLM will happily
hallucinate financial numbers — unacceptable here. This agent answers **only** from
the actual filings and **cites the page**, so every claim is verifiable.

## What it does
- Answers natural-language questions over your PDF financial reports.
- Extracts and searches **tables** (where the numbers live), not just prose.
- Cites the **source file and page** for every fact.
- **Compares across documents** (two companies, or two years) via file-name metadata.
- **Refuses** when the answer isn't in the documents, instead of guessing.

## Architecture

```mermaid
flowchart LR
    subgraph Ingest[Ingestion]
      PDF[Financial PDFs] --> PB[pdfplumber:\ntext + tables]
      PB --> CH[Recursive chunking\n+ page/company/year metadata]
      CH --> EMB[Embed - bge-small]
      EMB --> VDB[(Chroma)]
      CH --> BM[(BM25 keyword index)]
    end
    subgraph Query[Query]
      Q[Question] --> H{Hybrid retrieve}
      VDB -.-> H
      BM -.-> H
      H --> RRF[Rank fusion] --> RR[Cross-encoder rerank] --> CTX[Top-k context]
      CTX --> LLM[LLM: grounded answer\n+ citations or refusal]
    end
```

## Why these design choices
| Decision | Reason |
|----------|--------|
| **Table extraction** (pdfplumber) | Financial facts live in tables; naive text extraction mangles them. |
| **Hybrid search** (vector + BM25) | Line-item names & tickers are keyword-heavy; pure vectors miss them. |
| **Cross-encoder reranker** | Boosts precision of the final top-k the LLM sees. |
| **Page-level citations** | Makes every number auditable — essential for finance. |
| **Refusal prompt + eval** | A confident wrong number is worse than "I don't know". |

## Quickstart

```bash
pip install -r requirements.txt
cp .env.example .env            # choose ollama (default) or groq
ollama pull llama3.2:3b         # if using the local backend

# 1. add PDFs to data/ (see data/README.md), then build the index:
python -m src.pipeline --build

# 2. ask a question from the CLI:
python -m src.pipeline "What was total revenue and how did it change YoY?"

# 3. or launch the UI:
streamlit run app.py
```

## Evaluation
A small, free, deterministic eval checks retrieval, grounding, and refusal discipline:

```bash
python -m eval.run_eval
```

It reports **retrieval hit rate**, **grounded+cited rate**, and **correct refusals**
(including out-of-scope questions the agent must decline). Tighten
`eval/eval_set.jsonl` with real figures from your documents for a stronger signal.

Results on the bundled eval set (2 real 10-Ks: Apple FY2025, Microsoft FY2024;
local `llama3` backend):

| Metric | Result |
|--------|--------|
| Retrieval hit rate | 5/5 (100%) |
| Grounded + cited | 5/5 (100%) |
| Correct refusals | 2/2 (100%) |

> Note: refusal on out-of-scope questions (e.g. "what will the stock price be next
> year?") only passed **after** adding explicit anti-forecast guardrails to the
> prompt — a failure caught by this eval and then fixed. Reliability is iterative.

## Project layout
```
01-financial-analyst/
├── app.py               # Streamlit UI
├── requirements.txt
├── .env.example
├── data/                # your financial PDFs
├── src/
│   ├── config.py        # all tunables
│   ├── ingest.py        # pdfplumber text+table extraction, chunking, metadata
│   ├── index.py         # embeddings + persistent Chroma
│   ├── retrieve.py      # hybrid (vector+BM25) fusion + cross-encoder rerank
│   ├── generate.py      # grounded, citation-forcing prompt + LLM call
│   └── pipeline.py      # orchestration + CLI
└── eval/
    ├── eval_set.jsonl   # Q&A + out-of-scope cases
    └── run_eval.py      # retrieval / grounding / refusal metrics
```

## Limitations & next steps
- Table extraction quality depends on PDF structure; scanned/image PDFs need OCR.
- Add an **LLM-as-judge** eval for nuanced faithfulness scoring.
- Add **numeric consistency checks** (e.g. verify quoted figures appear in a table chunk).
- Add tracing (Langfuse) and containerized deployment for the "production" tier.

## What I learned
- **Comparative questions need query decomposition.** A single retrieval couldn't
  serve "compare Apple and Microsoft on revenue" — the two companies competed for
  the same top-k slots. Splitting into per-company sub-queries fixed it.
- **Rerankers can be fooled by lexical near-misses.** "Total *return*" (stock
  performance) kept out-ranking "total *revenue*" until decomposition gave each
  entity its own retrieval budget.
- **Refusal is a prompt-engineering problem, not just a retrieval one.** The model
  happily extrapolated a future stock price from a performance chart until the
  prompt explicitly forbade forecasting. The eval caught it; the guardrail fixed it.
