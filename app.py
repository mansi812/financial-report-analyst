"""Streamlit demo UI for the Financial Report Analyst.

Run:  streamlit run app.py
"""

import streamlit as st

from src.pipeline import FinancialAnalyst

st.set_page_config(page_title="Financial Report Analyst", page_icon="📊",
                   layout="wide")


@st.cache_resource(show_spinner="Loading models & index...")
def get_analyst() -> FinancialAnalyst:
    fa = FinancialAnalyst()
    if fa.vindex.is_empty():
        fa.build()
    return fa


def render_sources(msg: dict) -> None:
    """Render the sub-queries + retrieved chunks for an assistant message."""
    subs = msg.get("subqueries") or []
    if len(subs) > 1:
        st.caption("Decomposed into sub-queries: " + " | ".join(subs))
    hits = msg.get("hits") or []
    if hits:
        with st.expander("Sources & retrieved context"):
            for h in hits:
                m = h["metadata"]
                st.markdown(
                    f"**{m.get('source')}** — page {m.get('page')} "
                    f"*({m.get('kind')}, rerank={h.get('rerank_score', 0):.3f})*"
                )
                st.code(h["text"][:800])


st.title("📊 Financial Report Analyst")
st.caption("Ask questions about your financial reports — answers are grounded in "
           "the source documents with page-level citations.")

with st.sidebar:
    st.header("Index")
    st.write("PDFs are read from the `data/` folder.")
    if st.button("Rebuild index"):
        get_analyst.clear()
        fa = FinancialAnalyst()
        fa.build(force=True)
        st.success("Index rebuilt.")
    top_k = st.slider("Chunks sent to the model (top-k)", 3, 10, 5)
    if st.button("Clear chat"):
        st.session_state.messages = []
    st.markdown("---")
    st.markdown("**Try asking:**")
    st.markdown("- What was total revenue and how did it change YoY?\n"
                "- Compare Apple and Microsoft on total revenue.\n"
                "- What will the stock price be next year?")

analyst = get_analyst()

# Chat history lives in session state so the full thread re-renders cleanly on
# every run (fixes stale content from a previous turn leaking into the next).
if "messages" not in st.session_state:
    st.session_state.messages = []

# 1) Replay the existing conversation.
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_sources(msg)

# 2) Handle a new question.
if question := st.chat_input("Ask about the financial reports..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving and analyzing..."):
            result = analyst.ask(question, top_k=top_k)
        st.markdown(result["answer"])
        assistant_msg = {
            "role": "assistant",
            "content": result["answer"],
            "hits": result["hits"],
            "subqueries": result["subqueries"],
        }
        render_sources(assistant_msg)

    st.session_state.messages.append(assistant_msg)
