import json
import logging
import os
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Dict, List, Optional

import psycopg2
from psycopg2.extras import RealDictCursor
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

PG_HOST     = os.getenv("PG_HOST",     "localhost")
PG_PORT     = int(os.getenv("PG_PORT", "5432"))
PG_NAME     = os.getenv("PG_NAME",     "rag_chunks")
PG_USER     = os.getenv("PG_USER",     "postgres")
PG_PASSWORD = os.getenv("PG_PASSWORD", "")


# ── Connection ────────────────────────────────────────────────────────────────

def _get_db_connection() -> Optional[psycopg2.extensions.connection]:
    try:
        return psycopg2.connect(
            host=PG_HOST, port=PG_PORT,
            dbname=PG_NAME, user=PG_USER, password=PG_PASSWORD,
        )
    except Exception as e:
        logger.error("DB connection failed: %s", e)
        return None


@contextmanager
def open_conn():
    conn = _get_db_connection()
    if conn is None:
        raise RuntimeError("Could not open a database connection.")
    try:
        yield conn
    finally:
        conn.close()


# ── Schema ────────────────────────────────────────────────────────────────────

def ensure_table():
    ddl = """
    CREATE TABLE IF NOT EXISTS public.test_cases (
        id               SERIAL       PRIMARY KEY,
        document_id      INT          NULL,
        requirement      TEXT         NULL,
        functionality    TEXT,
        scenario_id      TEXT,
        test_case_id     TEXT,
        test_case_name   TEXT,
        description      TEXT,
        preconditions    TEXT,
        postconditions   TEXT,
        steps            JSONB        DEFAULT '[]'::jsonb,
        test_data        JSONB        DEFAULT '{}'::jsonb,
        expected         JSONB        DEFAULT '[]'::jsonb,
        priority         TEXT,
        tags             JSONB        DEFAULT '[]'::jsonb,
        actual_result    TEXT         DEFAULT '',
        execution_result TEXT         DEFAULT '',
        created_at       TIMESTAMPTZ  DEFAULT NOW()
    );
    """
    with open_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(ddl)
        conn.commit()


# ── RAG chunks ────────────────────────────────────────────────────────────────

def get_chunks_by_document(document_id: str, functionality_name: str) -> List[Dict[str, Any]]:
    """Fetch all RAG chunks matching document_id + functionality_name."""
    with open_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                """
                SELECT  document_id,
                        functionality_name,
                        text_from_doc,
                        summary,
                        detailed_description,
                        actors
                FROM    public.rag_chunks
                WHERE   document_id               = %s
                  AND   LOWER(functionality_name) = LOWER(%s)
                ORDER BY created_at NULLS LAST
                """,
                (document_id, functionality_name),
            )
            rows = cur.fetchall()

    if not rows:
        logger.warning(
            "No chunks found for document_id='%s', functionality='%s'",
            document_id, functionality_name,
        )
    return [dict(r) for r in rows]


def validate_document_and_functionality(document_id: int, functionality: str) -> bool:
    """Ensure document_id + functionality_name exists in rag_chunks."""
    with open_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT 1 FROM public.rag_chunks
                WHERE document_id = %s
                AND LOWER(functionality_name) = LOWER(%s)
                LIMIT 1
                """,
                (str(document_id), functionality),
            )
            return cur.fetchone() is not None


# ── Test cases ────────────────────────────────────────────────────────────────

def insert_test_cases(rows: List[dict]) -> List[dict]:
    """Insert test case rows and return them with id + created_at."""
    sql = """
        INSERT INTO public.test_cases (
            document_id, requirement, functionality, scenario_id, test_case_id,
            test_case_name, description, preconditions, postconditions,
            steps, test_data, expected, priority, tags,
            actual_result, execution_result
        ) VALUES (
            %(document_id)s, %(requirement)s, %(functionality)s, %(scenario_id)s, %(test_case_id)s,
            %(test_case_name)s, %(description)s, %(preconditions)s, %(postconditions)s,
            %(steps)s, %(test_data)s, %(expected)s, %(priority)s, %(tags)s,
            %(actual_result)s, %(execution_result)s
        )
        RETURNING id, created_at;
    """
    saved = []
    with open_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            for row in rows:
                row.pop("id",         None)
                row.pop("created_at", None)

                row["document_id"] = int(row["document_id"])
                row["steps"]       = json.dumps(row.get("steps")     or [])
                row["expected"]    = json.dumps(row.get("expected")  or [])
                row["tags"]        = json.dumps(row.get("tags")      or [])
                row["test_data"]   = json.dumps(row.get("test_data") or {})

                row.setdefault("actual_result",    "")
                row.setdefault("execution_result", "")

                cur.execute(sql, row)
                result = cur.fetchone()
                saved.append({**row, **dict(result)})
        conn.commit()
    return saved


def save_to_json(test_cases: list, output_path: str = "output/test_cases.json") -> None:
    """Serialise test cases (Pydantic models or dicts) to a JSON file."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    data = {
        "test_cases": [
            tc.model_dump() if hasattr(tc, "model_dump") else tc
            for tc in test_cases
        ]
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)
    logger.info("Saved %d test cases → %s", len(test_cases), output_path)


def save_to_db(test_cases: list) -> None:
    """Persist test cases (Pydantic models) to the test_cases table."""
    conn = _get_db_connection()
    if conn is None:
        logger.warning("DB connection unavailable — skipping DB insert.")
        return
    try:
        with conn.cursor() as cur:
            for tc in test_cases:
                cur.execute(
                    """
                    INSERT INTO test_cases (
                        scenario_id, test_case_id, test_case_name, functionality,
                        description, steps, expected,
                        preconditions, postconditions,
                        priority, tags, test_type, test_data
                    ) VALUES (
                        %s, %s, %s, %s,
                        %s, %s, %s,
                        %s, %s,
                        %s, %s, %s, %s
                    )
                    """,
                    (
                        tc.scenario_id, tc.test_case_id, tc.test_case_name, tc.functionality,
                        tc.description,
                        json.dumps(tc.steps), json.dumps(tc.expected),
                        tc.preconditions, tc.postconditions,
                        tc.priority, json.dumps(tc.tags), tc.test_type,
                        json.dumps(tc.test_data) if tc.test_data is not None else None,
                    ),
                )
        conn.commit()
        logger.info("Inserted %d test cases.", len(test_cases))
    except Exception as e:
        logger.error("DB insert failed: %s", e)
        conn.rollback()
    finally:
        conn.close()

