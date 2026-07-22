"""Central configuration for the Financial Report Analyst.

All tunables live here so experiments (chunk size, top-k, models) are one edit away.
Environment variables (see .env.example) override the LLM backend at runtime.
"""

import os
from pathlib import Path

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
STORE_DIR = PROJECT_ROOT / ".store"          # persisted index + parsed chunks
CHROMA_DIR = STORE_DIR / "chroma"
CHUNKS_PATH = STORE_DIR / "chunks.json"      # used to rebuild BM25 across runs

# ----------------------------------------------------------------------------
# Models (all free / open source, CPU-friendly)
# ----------------------------------------------------------------------------
EMBED_MODEL = "BAAI/bge-small-en-v1.5"                 # ~130 MB, strong for retrieval
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"  # ~80 MB cross-encoder

# ----------------------------------------------------------------------------
# Chunking (financial docs: keep tables intact, moderate text chunks)
# ----------------------------------------------------------------------------
CHUNK_SIZE = 900          # characters
CHUNK_OVERLAP = 150

# ----------------------------------------------------------------------------
# Retrieval
# ----------------------------------------------------------------------------
CANDIDATES_K = 20         # how many candidates hybrid search pulls before rerank
TOP_K = 5                 # how many chunks the LLM finally sees
RRF_K = 60                # reciprocal-rank-fusion constant for hybrid merge

# ----------------------------------------------------------------------------
# LLM backend (overridable via environment / .env)
# ----------------------------------------------------------------------------
LLM_BACKEND = os.getenv("LLM_BACKEND", "ollama")      # "ollama" | "groq"
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3:latest")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

COLLECTION_NAME = "financial_reports"
