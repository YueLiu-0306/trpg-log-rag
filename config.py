"""Global configuration for TRPG Log RAG."""

import os
from dotenv import load_dotenv

load_dotenv()

# --- Embedding ---
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")
EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE", "cpu")

# --- Chroma ---
CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", "./data/chroma_db")
CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "trpg_logs")

# --- LLM ---
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_API_BASE = os.getenv("LLM_API_BASE", "https://api.deepseek.com/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat")

# --- Data ---
DATA_DIR = os.getenv("DATA_DIR", "./data")

# --- Retrieval defaults ---
DEFAULT_TOP_K = 5
RERANK_TOP_K = 3
