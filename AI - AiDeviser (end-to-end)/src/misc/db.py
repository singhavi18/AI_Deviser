#db.py
from typing import List, Optional
from psycopg import connect
from psycopg.rows import dict_row
import re

from misc.config import PG_DSN, RAG_CHUNKS_TABLE, RAG_DOCS_TABLE

def db_get_document(document_id: str) -> Optional[dict]:
    with connect(PG_DSN, row_factory=dict_row) as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"SELECT * FROM {RAG_DOCS_TABLE} WHERE document_id = %s LIMIT 1",
                (str(document_id),),
            )
            row = cur.fetchone()
            return dict(row) if row else None

def db_get_functionalities(document_id: str) -> List[str]:
    with connect(PG_DSN, row_factory=dict_row) as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT DISTINCT functionality_name
                FROM {RAG_CHUNKS_TABLE}
                WHERE document_id = %s
                  AND functionality_name IS NOT NULL
                  AND functionality_name != ''
                ORDER BY functionality_name
                """,
                (str(document_id),),
            )
            return [r["functionality_name"] for r in cur.fetchall()]
        
def db_get_summary_chunks(document_id: str, max_total: int = 15) -> List[dict]:
    """
    Fetch the richest chunk per functionality (most text content).
    Used for summarise_document intent.
    """
    with connect(PG_DSN, row_factory=dict_row) as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT DISTINCT ON (functionality_name) *
                FROM {RAG_CHUNKS_TABLE}
                WHERE document_id = %s
                  AND functionality_name IS NOT NULL
                  AND functionality_name != ''
                ORDER BY
                    functionality_name,
                    (
                        COALESCE(length(detailed_description), 0) +
                        COALESCE(length(text_from_doc), 0) +
                        COALESCE(length(summary), 0)
                    ) DESC
                LIMIT %s
                """,
                (str(document_id), max_total),
            )
            return [dict(r) for r in cur.fetchall()]


def db_fts_search(  
    question: str,
    document_id: Optional[str],
    top_k: int = 10,
) -> List[dict]:
    """Full-text search against Postgres. Returns [] if no useful terms found."""
    stop_words = {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
        "i", "in", "is", "it", "me", "my", "of", "on", "or",
        "that", "the", "to", "was", "with", "you", "your",
    }
    raw_terms = re.findall(r"[a-zA-Z0-9]+", question.lower())
    terms = [t for t in raw_terms if len(t) >= 3 and t not in stop_words]
    if not terms:
        return []

    tsquery = " | ".join(terms)

    with connect(PG_DSN, row_factory=dict_row) as conn:
        with conn.cursor() as cur:
            base_sql = f"""
                SELECT *,
                    ts_rank_cd(
                        to_tsvector('english',
                            COALESCE(functionality_name,'') || ' ' ||
                            COALESCE(text_from_doc,'') || ' ' ||
                            COALESCE(summary,'') || ' ' ||
                            COALESCE(detailed_description,'')
                        ),
                        to_tsquery('english', %s)
                    ) AS fts_score
                FROM {RAG_CHUNKS_TABLE}
                WHERE
                    to_tsvector('english',
                        COALESCE(functionality_name,'') || ' ' ||
                        COALESCE(text_from_doc,'') || ' ' ||
                        COALESCE(summary,'') || ' ' ||
                        COALESCE(detailed_description,'')
                    ) @@ to_tsquery('english', %s)
            """
            params = [tsquery, tsquery]
            if document_id:
                base_sql += " AND document_id = %s"
                params.append(str(document_id))
            base_sql += " ORDER BY fts_score DESC LIMIT %s"
            params.append(top_k)
            cur.execute(base_sql, params)
            return [dict(r) for r in cur.fetchall()]