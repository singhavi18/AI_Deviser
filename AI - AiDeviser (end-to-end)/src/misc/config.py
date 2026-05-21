import os
import re
import tiktoken
from dotenv import load_dotenv

load_dotenv()

def build_pg_dsn() -> str:
    dsn = (os.getenv("PG_DSN") or "").strip()
    if dsn:
        return dsn
    host     = (os.getenv("PG_HOST") or "").strip()
    port     = (os.getenv("PG_PORT") or "").strip()
    dbname   = (os.getenv("PG_NAME") or "").strip()
    user     = (os.getenv("PG_USER") or "").strip()
    password = (os.getenv("PG_PASSWORD") or "").strip()
    if not all([host, port, dbname, user, password]):
        raise RuntimeError("Set PG_DSN or PG_HOST/PG_PORT/PG_NAME/PG_USER/PG_PASSWORD in .env")
    return f"host={host} port={port} dbname={dbname} user={user} password={password}"

def _validate_identifier(name: str, env_var: str) -> str:
    raw   = (name or "").strip()
    parts = [p.strip() for p in raw.split(".") if p.strip()]
    if not parts or len(parts) > 2:
        raise RuntimeError(f"{env_var} must be 'table' or 'schema.table'")
    for part in parts:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", part):
            raise RuntimeError(f"Invalid SQL identifier '{part}' in {env_var}")
    return ".".join(f'"{part}"' for part in parts)

PG_DSN            = build_pg_dsn()
OPENAI_API_KEY    = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY not set in .env")

OPENAI_MODEL      = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL   = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
EMBED_DIM         = int(os.getenv("EMBED_DIM", "1536"))
CHROMA_PATH       = os.getenv("CHROMA_PATH", "./chroma_db")
CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "rag_chunks")
RAG_CHUNKS_TABLE  = _validate_identifier(os.getenv("RAG_CHUNKS_TABLE", "public.rag_chunks"),    "RAG_CHUNKS_TABLE")
RAG_DOCS_TABLE    = _validate_identifier(os.getenv("RAG_DOCS_TABLE",   "public.rag_documents"), "RAG_DOCS_TABLE")
API_PORT          = int(os.getenv("API_PORT", "8000"))
STATUS_API_URL    = os.getenv("STATUS_API_URL", "http://10.4.4.42:8030/api/document/status")

VECTOR_CANDIDATE_K   = int(os.getenv("VECTOR_CANDIDATE_K",   "30"))
VECTOR_MIN_SCORE     = float(os.getenv("VECTOR_MIN_SCORE",   "0.02"))
HYBRID_VECTOR_WEIGHT = float(os.getenv("HYBRID_VECTOR_WEIGHT", "0.6"))
HYBRID_FTS_WEIGHT    = float(os.getenv("HYBRID_FTS_WEIGHT",    "0.4"))
RRF_K                = int(os.getenv("RRF_K", "60"))

USE_FAKE_EMBEDDINGS = os.getenv("USE_FAKE_EMBEDDINGS", "0") == "1"
ENC = tiktoken.get_encoding("cl100k_base")

MODEL_PRICING = {
    "gpt-4o-mini": {"input_per_1k": 0.00015, "output_per_1k": 0.00060},
}