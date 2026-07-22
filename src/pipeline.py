"""End-to-end RAG pipeline orchestration.

    ingest -> index -> (retrieve -> rerank) -> generate

Use programmatically:

    from src.pipeline import FinancialAnalyst
    fa = FinancialAnalyst()
    fa.build()                      # one-time (or when data changes)
    result = fa.ask("What was total revenue in 2023?")
    print(result["answer"])
"""

from __future__ import annotations

from . import config, generate as gen
from .index import VectorIndex
from .ingest import load_all
from .retrieve import Retriever


class FinancialAnalyst:
    def __init__(self):
        self.vindex = VectorIndex()
        self._retriever: Retriever | None = None

    def build(self, force: bool = False) -> None:
        """Ingest PDFs and build the index. Skips if already built unless force."""
        if not force and not self.vindex.is_empty():
            print("Index already exists (use force=True to rebuild).")
            return
        print("Ingesting PDFs...")
        chunks = load_all()
        print("Building index (first run downloads embedding models)...")
        self.vindex.build(chunks)
        self._retriever = None  # rebuild retriever to pick up new chunks

    @property
    def retriever(self) -> Retriever:
        if self._retriever is None:
            self._retriever = Retriever(self.vindex)
        return self._retriever

    def ask(self, question: str, top_k: int | None = None) -> dict:
        # Agentic step: split comparative/multi-part questions into focused
        # sub-queries so each entity's evidence is retrieved separately.
        subqueries = gen.decompose_query(question)
        if len(subqueries) > 1:
            hits = self.retriever.retrieve_multi(subqueries, top_k=top_k)
        else:
            hits = self.retriever.retrieve(question, top_k=top_k)
        answer = gen.generate(question, hits)
        citations = [
            {
                "source": h["metadata"].get("source"),
                "page": h["metadata"].get("page"),
                "kind": h["metadata"].get("kind"),
                "rerank_score": round(h.get("rerank_score", 0.0), 3),
            }
            for h in hits
        ]
        return {"question": question, "answer": answer,
                "subqueries": subqueries, "citations": citations, "hits": hits}


def _cli() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Financial Report Analyst (RAG)")
    parser.add_argument("--build", action="store_true", help="ingest + index PDFs")
    parser.add_argument("--force", action="store_true", help="rebuild the index")
    parser.add_argument("question", nargs="*", help="a question to ask")
    args = parser.parse_args()

    fa = FinancialAnalyst()
    if args.build or args.force:
        fa.build(force=args.force)

    if args.question:
        q = " ".join(args.question)
        result = fa.ask(q)
        if len(result["subqueries"]) > 1:
            print("\nSUB-QUERIES (decomposed):")
            for sq in result["subqueries"]:
                print(f"  - {sq}")
        print("\nANSWER:\n" + result["answer"])
        print("\nSOURCES:")
        for c in result["citations"]:
            print(f"  - {c['source']} p.{c['page']} ({c['kind']}, "
                  f"rr={c['rerank_score']})")
    elif not (args.build or args.force):
        parser.print_help()


if __name__ == "__main__":
    _cli()
