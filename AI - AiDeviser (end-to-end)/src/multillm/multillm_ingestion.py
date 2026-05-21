#rag_ingest_chunk.py
import sys
import os
import hashlib
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import uuid
import json
import mimetypes
from typing import List, Optional


import chromadb
from psycopg import connect
from psycopg.rows import dict_row
from dotenv import load_dotenv
from openai import OpenAI
from src.misc.config import (PG_DSN, OPENAI_API_KEY, EMBEDDING_MODEL, EMBED_DIM,
                    CHROMA_PATH, CHROMA_COLLECTION, RAG_DOCS_TABLE, RAG_CHUNKS_TABLE, USE_FAKE_EMBEDDINGS, ENC)

from multillm_agent import run_brd_agent
from src.misc.utils import (sha256_text, safe_title)
from src.misc.vector_store import get_chroma_collection, embed_texts

load_dotenv()

openai_client = OpenAI(api_key=OPENAI_API_KEY) 

import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)

# =============================
# EMBED TEXT BUILDER
# =============================
def build_embed_text(chunk: dict) -> str:
    lines = []

    lines.append("** func name **")
    lines.append(f"- {chunk.get('functionality_name') or ''}")
    lines.append("")

    lines.append("** meta **")

    actors = chunk.get("actors") or []
    if actors:
        lines.append(f"- Actors: {', '.join(actors)}")

    methods = chunk.get("methods_involved") or []
    if methods:
        lines.append(f"- Methods: {', '.join(methods)}")

    rules = chunk.get("business_rules") or []
    if rules:
        lines.append(f"- Business rules: {'; '.join(rules)}")

    deps = chunk.get("dependencies") or []
    if deps:
        lines.append(f"- Dependencies: {', '.join(deps)}")

    edges = chunk.get("edge_cases") or []
    if edges:
        lines.append(f"- Edge cases: {'; '.join(edges)}")

    lines.append("")
    lines.append("** description **")

    text = chunk.get("text_from_doc") or ""
    if text:
        lines.append(f"- text from doc: {text}")
    
    summary = chunk.get("summary") or ""
    if summary:
        lines.append(f"- summary: {summary}")

    description = chunk.get("detailed_description") or ""
    if description:
        lines.append(f"- detailed description: {description}")

    return "\n".join(lines)


def build_summary_embed_text(chunks: list) -> str:
    lines = []
    lines.append("** all available functionalities **")
    lines.append("")
    lines.append("| func_name | meta | desc |")
    lines.append("|-----------|------|------|")

    for c in chunks:
        func = (c.get("functionality_name") or "Unknown").replace("|", "-")

        meta_parts = []

        actors = c.get("actors") or []
        if actors:
            meta_parts.append(f"Actors: {', '.join(actors)}")

        methods = c.get("methods_involved") or []
        if methods:
            meta_parts.append(f"Methods: {', '.join(methods)}")

        rules = c.get("business_rules") or []
        if rules:
            meta_parts.append(f"Business rules: {'; '.join(rules)}")

        deps = c.get("dependencies") or []
        if deps:
            meta_parts.append(f"Dependencies: {', '.join(deps)}")

        edges = c.get("edge_cases") or []
        if edges:
            meta_parts.append(f"Edge cases: {'; '.join(edges)}")

        meta_col = " | ".join(meta_parts).replace("|", "-") if meta_parts else "-"

        details  = c.get("detailed_description") or c.get("summary") or ""
        desc_col = (details[:100] + "...").replace("|", "-") if details else "-"

        lines.append(f"| {func} | {meta_col} | {desc_col} |")

    return "\n".join(lines)

# =============================
# CHROMA METADATA BUILDER
# =============================
def _build_chunk_chroma_metadata(
    document_id: str,
    document_name: str,
    chunk: dict,
) -> dict:
    def to_json(val) -> str:
        if isinstance(val, list):
            return json.dumps(val)
        return json.dumps([])

    return {
        "document_id":          str(document_id),
        "document_name":        str(document_name),
        "functionality_name":   str(chunk.get("functionality_name") or ""),
        "summary":              str(chunk.get("summary") or ""),
        "detailed_description": str(chunk.get("detailed_description") or ""),
        "text_from_doc":        str(chunk.get("text_from_doc") or ""),
        "actors":               to_json(chunk.get("actors")),
        "business_rules":       to_json(chunk.get("business_rules")),
        "dependencies":         to_json(chunk.get("dependencies")),
        "edge_cases":           to_json(chunk.get("edge_cases")),
        "assumptions":          to_json(chunk.get("assumptions")),
        "methods_involved":     to_json(chunk.get("methods_involved")),
    }


# =============================
# DB SETUP
# =============================
def init_tables(cur):
    cur.execute('CREATE EXTENSION IF NOT EXISTS "uuid-ossp";')

    cur.execute(f"""
        CREATE TABLE IF NOT EXISTS {RAG_DOCS_TABLE} (
            document_id   TEXT PRIMARY KEY,
            document_name TEXT,
            mime          TEXT,
            size_bytes    BIGINT,
            sha256        TEXT,
            created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
    """)

    cur.execute(f"""
        CREATE TABLE IF NOT EXISTS {RAG_CHUNKS_TABLE} (
            uuid                 UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
            document_id          TEXT NOT NULL REFERENCES {RAG_DOCS_TABLE}(document_id) ON DELETE CASCADE,
            document_name        TEXT,
            functionality_name   TEXT,
            text_from_doc        TEXT,
            summary              TEXT,
            detailed_description TEXT,
            methods_involved     JSONB,
            actors               JSONB,
            business_rules       JSONB,
            dependencies         JSONB,
            edge_cases           JSONB,
            assumptions          JSONB,
            created_at           TIMESTAMPTZ DEFAULT NOW()
        );
    """)


def insert_document(cur, doc_id, name, path):
    mime, _ = mimetypes.guess_type(path)
    mime = mime or "application/octet-stream"
    size = os.path.getsize(path) if os.path.exists(path) else None
    sha  = None
    try:
        with open(path, "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest()
    except Exception:
        pass

    cur.execute(f"""
        INSERT INTO {RAG_DOCS_TABLE}
        (document_id, document_name, mime, size_bytes, sha256)
        VALUES (%s, %s, %s, %s, %s)
        ON CONFLICT (document_id) DO NOTHING
    """, (doc_id, name, mime, size, sha))


# =============================
# INSERT CHUNKS (Postgres + Chroma)
# =============================
def insert_chunks(cur, document_id: str, document_name: str, chunks: list) -> int:

    if not chunks:
        print("  ⚠️  No chunks to insert.")
        return 0

    embed_inputs = [build_embed_text(c) for c in chunks]
    embeddings   = embed_texts(embed_inputs)

    collection = get_chroma_collection()

    chroma_ids    = []
    chroma_docs   = []
    chroma_embeds = []
    chroma_metas  = []
    inserted      = 0

    for c, emb, embed_text in zip(chunks, embeddings, embed_inputs):
        chunk_id = str(uuid.uuid4())

        cur.execute(f"""
            INSERT INTO {RAG_CHUNKS_TABLE} (
                uuid, document_id, document_name,
                functionality_name, text_from_doc,
                summary, detailed_description,
                methods_involved, actors, business_rules,
                dependencies, edge_cases, assumptions
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s,
                    %s::jsonb, %s::jsonb, %s::jsonb,
                    %s::jsonb, %s::jsonb, %s::jsonb)
        """, (
            chunk_id,
            document_id,
            document_name,
            c.get("functionality_name"),
            c.get("text_from_doc"),
            c.get("summary"),
            c.get("detailed_description"),
            json.dumps(c.get("methods_involved") or []),
            json.dumps(c.get("actors") or []),
            json.dumps(c.get("business_rules") or []),
            json.dumps(c.get("dependencies") or []),
            json.dumps(c.get("edge_cases") or []),
            json.dumps(c.get("assumptions") or []),
        ))

        if cur.rowcount > 0:
            chroma_ids.append(chunk_id)
            chroma_docs.append(embed_text)
            chroma_embeds.append(emb)
            chroma_metas.append(
                _build_chunk_chroma_metadata(document_id, document_name, c,)
            )
            inserted += 1

    if chroma_ids:
        collection.upsert(
            ids=chroma_ids,
            documents=chroma_docs,
            embeddings=chroma_embeds,
            metadatas=chroma_metas,
        )
        print(f"  ✅ Inserted {len(chroma_ids)} chunks into Postgres + Chroma")

    return inserted


# =============================
# INSERT SUMMARY CHUNK
# =============================
def insert_summary_chunk(document_id: str, document_name: str, chunks: list):
    if not chunks:
        return

    summary_text = build_summary_embed_text(chunks)
    summary_id   = f"summary_{document_id}"
    embeddings   = embed_texts([summary_text])

    summary_meta = {
        "document_id":          str(document_id),
        "document_name":        str(document_name),
        "functionality_name":   "__ALL__",
        "summary":              f"All functionalities in {document_name}",
        "detailed_description": f"All functionalities in {document_name}",
    }

    collection = get_chroma_collection()
    collection.upsert(
        ids=[summary_id],
        documents=[summary_text],
        embeddings=embeddings,
        metadatas=[summary_meta],
    )
    print(f"  ✅ Inserted summary chunk ({len(chunks)} functionalities)")


# =============================
# INGEST PIPELINE
# =============================
def ingest(
    file_path: str, 
    external_document_id: Optional[str] = None,
    provider: str = "openai",
    model_name: str = "gpt-4o-mini",
    api_key: str = None
) -> dict:
    doc_name = safe_title(file_path)
    doc_id   = str(external_document_id) if external_document_id not in (None, "") else str(uuid.uuid4())

    print(f"🚀 Running LangGraph BRD Agent on: {doc_name}")
    result = run_brd_agent(file_path, provider=provider, model_name=model_name, api_key=api_key)
    items  = result.get("final_output", [])
    print(f"  📋 Agent returned {len(items)} functionalities")

    chunks = []
    skipped = 0
    for it in items:
        func_name = (it.get("functionality_name") or "").strip()

        if not func_name:
            skipped += 1
            print(f"  ⚠️  Skipping chunk with no functionality_name (index {len(chunks) + skipped})")
            continue

        chunks.append({
            "functionality_name":   func_name,
            "text_from_doc":        it.get("text_from_doc"),
            "summary":              it.get("summary"),
            "detailed_description": it.get("detailed_description"),
            "methods_involved":     it.get("methods_involved") or [],
            "actors":               it.get("actors") or [],
            "business_rules":       it.get("business_rules") or [],
            "dependencies":         it.get("dependencies") or [],
            "edge_cases":           it.get("edge_cases") or [],
            "assumptions":          it.get("assumptions") or [],
        })

    print(f"  📦 Preparing to ingest {len(chunks)} chunks "
          f"({skipped} skipped — no functionality_name)")
    
    with connect(PG_DSN, row_factory=dict_row) as conn:
        with conn.cursor() as cur:
            init_tables(cur)
            insert_document(cur, doc_id, doc_name, file_path)
            count = insert_chunks(cur, doc_id, doc_name, chunks)
            conn.commit()

    insert_summary_chunk(doc_id, doc_name, chunks)

    print(f"\n✅ Ingestion complete: {doc_name} | Chunks inserted: {count} / {len(chunks)}")
    logger.info(f"Agent returned {len(items)} items")

    logger.info(f"Valid chunks: {len(chunks)} | Skipped: {skipped}")

    return {
        "document_id":     doc_id,
        "doc_title":       doc_name,
        "chunk_count":     count,
        "total_chunks":    len(chunks),
        "skipped_chunks":  skipped,
        "functionalities": [c["functionality_name"] for c in chunks],
    }


# =============================
# MAIN
# =============================
if __name__ == "__main__":
    file_path = r"D:\AI - AiDeviser (end-to-end)\RequirementDocs\Health Wellness Guide.pdf"
    result = ingest(file_path)
    print("\n📊 Result:")
    print(f"  document_id:     {result['document_id']}")
    print(f"  doc_title:       {result['doc_title']}")
    print(f"  chunk_count:     {result['chunk_count']}")
    print(f"  total_chunks:    {result['total_chunks']}")
    print(f"  skipped_chunks:  {result['skipped_chunks']}")
    print(f"  functionalities: {result['functionalities']}")