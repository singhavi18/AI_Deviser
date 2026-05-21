from typing import List, Optional
import chromadb

from misc.config import (CHROMA_PATH,CHROMA_COLLECTION,VECTOR_MIN_SCORE,
    VECTOR_CANDIDATE_K,HYBRID_FTS_WEIGHT,HYBRID_VECTOR_WEIGHT, RRF_K)

from misc.utils import (parse_json_field, parse_row_fields)
from misc.db import db_fts_search
from openai import OpenAI
from misc.config import (OPENAI_API_KEY, OPENAI_MODEL, EMBEDDING_MODEL, EMBED_DIM, USE_FAKE_EMBEDDINGS)


openai_client = OpenAI(api_key=OPENAI_API_KEY)

def embed(text: str) -> List[float]:
    resp = openai_client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=text,
        dimensions=EMBED_DIM,
    )
    return resp.data[0].embedding

def embed_texts(texts: List[str]) -> List[List[float]]:
    if USE_FAKE_EMBEDDINGS:
        return [[0.0] * EMBED_DIM for _ in texts]
    if not openai_client:
        raise RuntimeError("OPENAI_API_KEY missing")
    resp = openai_client.embeddings.create(model=EMBEDDING_MODEL, input=texts, dimensions=EMBED_DIM)
    return [r.embedding for r in resp.data]

def get_chroma_collection():
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    return client.get_or_create_collection(
        name=CHROMA_COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )

def chroma_row_to_dict(chunk_id, content, metadata, distance) -> dict:  #VS.PY
    meta = metadata or {}
    return {
        "uuid":                 chunk_id,
        "document_id":          meta.get("document_id", ""),
        "document_name":        meta.get("document_name", ""),
        "functionality_name":   meta.get("functionality_name", ""),
        "text_from_doc":        meta.get("text_from_doc", ""),
        "summary":              meta.get("summary", ""),
        "detailed_description": meta.get("detailed_description", ""),
        "actors":               parse_json_field(meta.get("actors", "[]")),
        "business_rules":       parse_json_field(meta.get("business_rules", "[]")),
        "dependencies":         parse_json_field(meta.get("dependencies", "[]")),
        "edge_cases":           parse_json_field(meta.get("edge_cases", "[]")),
        "assumptions":          parse_json_field(meta.get("assumptions", "[]")),
        "methods_involved":     parse_json_field(meta.get("methods_involved", "[]")),
        "content_hash":         meta.get("content_hash", ""),
        "vector_score":         round(max(0.0, 1.0 - float(distance or 0.0)), 4),
        "fts_score":            0.0,
        "hybrid_score":         0.0,
    }

def chroma_list_all_functionalities(document_id: Optional[str] = None) -> List[str]: #done
    """
    Returns ALL distinct functionality names from Chroma for a document.
    Two-pass: tries summary chunk first, then falls back to scanning all metadata.
    """
    collection = get_chroma_collection()
    functionalities = set()
 
    try:
        where = {"functionality_name": "__ALL__"}
        if document_id:
            where = {"$and": [
                {"functionality_name": "__ALL__"},
                {"document_id": str(document_id)},
            ]}
        results = collection.get(where=where, include=["documents"])
        for doc in (results.get("documents") or []):
            for line in (doc or "").splitlines():
                line = line.strip()
                if not line.startswith("|") or "func_name" in line or "---" in line:
                    continue
                parts = [p.strip() for p in line.split("|") if p.strip()]
                if parts:
                    functionalities.add(parts[0])
    except Exception as e:
        print(f"[WARN] Summary chunk query failed: {e}")
 
    if not functionalities:
        try:
            where2 = {"functionality_name": {"$ne": "__ALL__"}}
            if document_id:
                where2 = {"$and": [
                    {"functionality_name": {"$ne": "__ALL__"}},
                    {"document_id": str(document_id)},
                ]}
            results = collection.get(where=where2, include=["metadatas"])
            for meta in (results.get("metadatas") or []):
                fn = (meta or {}).get("functionality_name", "")
                if fn and fn != "__ALL__":
                    functionalities.add(fn)
        except Exception as e:
            print(f"[WARN] Chroma fallback scan failed: {e}")
 
    return sorted(functionalities)

def vector_search(  
    question: str,
    document_id: Optional[str] = None,
    top_k: int = 10,
    min_score: Optional[float] = None,
) -> List[dict]:
    """Embed question and query Chroma. Internal use only — always called via hybrid_search."""
    collection = get_chroma_collection()
    embedding  = embed(question)
    threshold  = min_score if min_score is not None else VECTOR_MIN_SCORE

    where_conditions = [{"functionality_name": {"$ne": "__ALL__"}}]
    if document_id:
        where_conditions.append({"document_id": str(document_id)})
    where = {"$and": where_conditions} if len(where_conditions) > 1 else where_conditions[0]

    try:
        result = collection.query(
            query_embeddings=[embedding],
            n_results=max(top_k * 4, VECTOR_CANDIDATE_K),
            include=["documents", "metadatas", "distances"],
            where=where,
        )
    except Exception as e:
        print(f"[ERROR] Chroma query failed: {e}")
        return []

    ids       = result.get("ids",       [[]])[0]
    documents = result.get("documents", [[]])[0]
    metadatas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]

    rows = []
    for chunk_id, content, metadata, distance in zip(ids, documents, metadatas, distances):
        row = chroma_row_to_dict(chunk_id, content, metadata, distance)
        if row["vector_score"] < threshold:
            continue
        rows.append(row)

    rows.sort(key=lambda r: r["vector_score"], reverse=True)
    return rows[:top_k]



def rrf_score(rank: int, k: int = RRF_K) -> float:
    """Reciprocal Rank Fusion — rank-based scoring, immune to score scale differences."""
    return 1.0 / (k + rank)


def hybrid_search(   #done
    question: str,
    document_id: Optional[str] = None,
    top_k: int = 8,
    min_score: Optional[float] = None,
) -> List[dict]:
    """
    Combines Postgres FTS and Chroma vector search with RRF-weighted scoring.
    - FTS rows:    parsed via _parse_row_fields (DB rows need JSON field parsing)
    - Vector rows: already parsed by _chroma_row_to_dict, no re-parsing needed
    """
    fts_rows    = db_fts_search(question, document_id, top_k=max(top_k * 2, 15))
    vector_rows = vector_search(question, document_id, top_k=max(top_k * 2, 15), min_score=min_score)

    if not fts_rows and not vector_rows:
        print(f"[HYBRID] Both empty — broad fallback search")
        vector_rows = vector_search(question, document_id, top_k=top_k * 3, min_score=0.0)
        if not vector_rows:
            return []
        
    max_fts    = max((float(r.get("fts_score",    0) or 0) for r in fts_rows),    default=1.0)
    max_vector = max((float(r.get("vector_score", 0) or 0) for r in vector_rows), default=1.0)

    merged: dict = {}

    for rank, row in enumerate(fts_rows):
        row  = parse_row_fields(row)   
        uid  = str(row.get("uuid", ""))
        frrf = rrf_score(rank)    

        row["fts_score"]    = float(row.get("fts_score", 0) or 0) / max_fts
        row["fts_rrf"]      = frrf
        row["vector_score"] = 0.0
        row["vector_rrf"]   = 0.0
        row["hybrid_score"] = HYBRID_FTS_WEIGHT * frrf
        merged[uid] = row

    for rank, row in enumerate(vector_rows):
        uid         = str(row.get("uuid", ""))
        vrrf        = rrf_score(rank)
        norm_vscore = float(row.get("vector_score", 0) or 0) / max_vector

        if uid in merged:
            merged[uid]["vector_score"] = norm_vscore
            merged[uid]["vector_rrf"]   = vrrf
            merged[uid]["hybrid_score"] = (
                HYBRID_FTS_WEIGHT    * merged[uid]["fts_rrf"] +
                HYBRID_VECTOR_WEIGHT * vrrf
            )
        else:
            row["fts_score"]    = 0.0
            row["fts_rrf"]      = 0.0
            row["vector_score"] = norm_vscore
            row["vector_rrf"]   = vrrf
            row["hybrid_score"] = HYBRID_VECTOR_WEIGHT * vrrf
            merged[uid] = row

    ranked = sorted(merged.values(), key=lambda r: r["hybrid_score"], reverse=True)

    if min_score is not None:
        ranked = [r for r in ranked if r["hybrid_score"] >= min_score]

    return ranked[:top_k]