#utils.py
import json
import hashlib
import os

def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


def safe_title(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]

def coerce_int(v):
    try:
        return int(v)
    except Exception:
        return None

JSON_FIELDS = (
    "actors", "business_rules", "dependencies",
    "edge_cases", "assumptions", "methods_involved",
)

def parse_json_field(val) -> list:
    """Safely parse a JSON field — handles already-parsed lists, JSON strings, and None."""
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        try:
            return json.loads(val)
        except Exception:
            return []
    return []

def parse_row_fields(row: dict) -> dict:
    """Returns a shallow copy of a DB row with all JSON fields parsed."""
    row = dict(row) 
    for f in JSON_FIELDS:
        row[f] = parse_json_field(row.get(f))
    return row


def chunk_to_source(c: dict, doc_name: str = "") -> dict: #pending put where handle functions
    return {
        "uuid":                 str(c.get("uuid", "")),
        "document_id":          c.get("document_id", ""),
        "document_name":        c.get("document_name") or doc_name,
        "functionality_name":   c.get("functionality_name", ""),
        "summary":              c.get("summary", ""),
        "detailed_description": c.get("detailed_description", ""),
        "actors":               c.get("actors") or [],
        "business_rules":       c.get("business_rules") or [],
        "dependencies":         c.get("dependencies") or [],
        "edge_cases":           c.get("edge_cases") or [],
        "assumptions":          c.get("assumptions") or [],
        "methods_involved":     c.get("methods_involved") or [],
        "vector_score":         round(float(c.get("vector_score", 0) or 0), 4),
        "fts_score":            round(float(c.get("fts_score", 0) or 0), 4),
        "hybrid_score":         round(float(c.get("hybrid_score", 0) or 0), 4),
    }

