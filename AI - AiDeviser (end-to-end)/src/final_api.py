import os
import logging
from datetime import datetime

import requests
from dotenv import load_dotenv
from flask import Flask, request, jsonify
from openai import OpenAI
from up_ingestion import ingest

from misc.prompt import build_rag_prompt
from misc.services import (detect_intent, handle_summarise_document, handle_specific_query,handle_list_functionalities, llm_answer)
from misc.db import (db_get_document)
from misc.vector_store import (vector_search, hybrid_search)
from misc.config import (OPENAI_API_KEY, EMBEDDING_MODEL, STATUS_API_URL, OPENAI_MODEL, API_PORT)
from misc.utils import (parse_json_field, chunk_to_source, coerce_int)

load_dotenv(override=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)

if not OPENAI_API_KEY:
    raise RuntimeError("Set OPENAI_API_KEY in .env")

openai_client = OpenAI(api_key=OPENAI_API_KEY)
app = Flask(__name__)

print(f"[INIT] Model: {OPENAI_MODEL} | Embedding: {EMBEDDING_MODEL}")

@app.after_request
def log_response(response):
    logger.info(f"{request.method} {request.path} - {response.status_code} {response.status}")
    return response

# ====== STATUS PUSH ========

def _coerce_int(v):
    try:
        return int(v)
    except Exception:
        return None

def push_status(project_id, user_id, document_id, process_status: int) -> dict:
    payload = {
        "ProjectId":     _coerce_int(project_id),
        "UserId":        _coerce_int(user_id),
        "DocumentId":    _coerce_int(document_id),
        "ProcessStatus": int(process_status),
    }
    try:
        r = requests.post(STATUS_API_URL, json=payload, timeout=60)
        return {"ok": True, "status_code": r.status_code, "text": (r.text or "")[:400]}
    except Exception as e:
        return {"ok": False, "status_code": None, "error": str(e)}

# ======== ENDPOINTS ========

@app.route("/health", methods=["GET"])
def health_check():
    return jsonify({
        "status":    "healthy",
        "timestamp": datetime.now().isoformat(),
        "model":     OPENAI_MODEL,
    }), 200


@app.route("/api/v1/chunk-and-save", methods=["POST"])
def chunk_and_save():
    """
    Request:
    {
        "project_id": "33",
        "user_id": "26",
        "documents": [
            { "document_Id": "54", "document_path": "/path/to/file.pdf" }
        ]
    }
    """
    try:
        data = request.get_json(silent=True)
        if not data:
            return jsonify({"error": "Invalid or empty JSON body"}), 400

        project_id = data.get("project_id")
        user_id    = data.get("user_id")
        documents  = data.get("documents")

        if project_id in (None, ""):
            return jsonify({"error": "Missing 'project_id'"}), 400
        if user_id in (None, ""):
            return jsonify({"error": "Missing 'user_id'"}), 400
        if not isinstance(documents, list) or not documents:
            return jsonify({"error": "Missing or empty 'documents' list"}), 400

        results, success_count, failed_count = [], 0, 0

        for item in documents:
            if not isinstance(item, dict):
                failed_count += 1
                results.append({
                    "document_Id": None, "status": "failed",
                    "error": "Each documents[] item must be an object",
                    "status_push": push_status(project_id, user_id, None, 2),
                })
                continue

            document_id   = item.get("document_Id") or item.get("document_id")
            document_path = (item.get("document_path") or "").strip()

            if not document_path:
                failed_count += 1
                results.append({
                    "document_Id": document_id, "status": "failed",
                    "error": "Missing 'document_path'",
                    "status_push": push_status(project_id, user_id, document_id, 2),
                })
                continue

            if not os.path.isfile(document_path):
                failed_count += 1
                results.append({
                    "document_Id": document_id, "document_path": document_path,
                    "status": "failed", "error": "File not found",
                    "status_push": push_status(project_id, user_id, document_id, 2),
                })
                continue

            try:
                logger.info(f"[INGEST START] doc={document_id}")
                result = ingest(file_path=document_path, external_document_id=document_id)
                logger.info(f"[INGEST RESULT] doc={document_id} -> {result}")
                success_count += 1
                results.append({
                    "document_Id":     document_id,
                    "document_path":   document_path,
                    "status":          "success",
                    "document_id":     result.get("document_id"),
                    "doc_title":       result.get("doc_title"),
                    "chunk_count":     result.get("chunk_count", 0),
                    "functionalities": result.get("functionalities", []),
                    "status_push":     push_status(project_id, user_id, document_id, 1),
                })
            except Exception as ingest_err:
                failed_count += 1
                results.append({
                    "document_Id": document_id, "document_path": document_path,
                    "status": "failed", "error": str(ingest_err),
                    "status_push": push_status(project_id, user_id, document_id, 0),
                })

        overall = "success" if failed_count == 0 else ("partial_success" if success_count > 0 else "failed")
        return jsonify({
            "project_id":           str(project_id),
            "user_id":              str(user_id),
            "status":               overall,
            "total_documents":      len(documents),
            "successful_documents": success_count,
            "failed_documents":     failed_count,
            "results":              results,
            "timestamp":            datetime.now().isoformat(),
        }), 200

    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/v1/rag/query", methods=["POST"])
def rag_query():
    """

    Request:
    {
        "project_id":  "33",
        "user_id":     "26",
        "document_id": "54",
        "question":    "what are the payment rules?",
        "top_k":       5,         // optional, default 5
        "temperature": 0.2        // optional, default 0.2
    }
    """
    try:
        data = request.get_json(silent=True)
        if not data:
            return jsonify({"error": "Invalid or empty JSON body"}), 400

        project_id  = data.get("project_id")
        user_id     = data.get("user_id")
        document_id = data.get("document_id")
        question    = (data.get("question") or "").strip()
        top_k       = int(data.get("top_k", 5))
        temperature = float(data.get("temperature", 0))

        if project_id in (None, ""):
            return jsonify({"error": "Missing 'project_id'"}), 400
        if user_id in (None, ""):
            return jsonify({"error": "Missing 'user_id'"}), 400
        if document_id in (None, ""):
            return jsonify({"error": "Missing 'document_id'"}), 400
        if not question:
            return jsonify({"error": "Missing 'question'"}), 400

        doc = db_get_document(str(document_id))
        if not doc:
            return jsonify({"error": f"Document '{document_id}' not found."}), 404

        doc_name = doc.get("document_name", str(document_id))
        intent   = detect_intent(question)
        print(f"[RAG_QUERY] intent={intent} | doc={document_id} | q={question[:80]}")

        if intent == "list_functionalities":
            result = handle_list_functionalities(str(document_id), doc_name)
        if intent == "summarise_document":
            result = handle_summarise_document(str(document_id), doc_name, question, temperature)
        else:
            result = handle_specific_query(question, str(document_id), doc_name, top_k, temperature)

        func_refs = list({
            s.get("functionality_name")
            for s in result.get("sources", [])
            if s.get("functionality_name")
        })

        return jsonify({
            "project_id":         str(project_id),
            "user_id":            str(user_id),
            "document_id":        document_id,
            "document_name":      doc_name,
            "question":           question,
            "answer":             result["answer"],
            "intent":             result.get("intent", intent),
            "functionality_refs": func_refs,
            "sources":            result.get("sources", []),
            "retrieval_mode":     "hybrid",
            "model":              OPENAI_MODEL,
            "timestamp":          datetime.now().isoformat(),
        }), 200

    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({"error": str(e)}), 500


# ======== ERROR HANDLERS ========

@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "Endpoint not found"}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({"error": "Internal server error"}), 500

# ======== MAIN ========

if __name__ == "__main__":
    print(f"""
RAG + LLM Flask API
   Model     : {OPENAI_MODEL}
   Embedding : {EMBEDDING_MODEL}
   Port      : {API_PORT}

Endpoints:
   GET  /health                    - health check
   POST /api/v1/chunk-and-save     - ingest PDF(s) into Postgres + Chroma
   POST /api/v1/rag/query          - RAG Q&A with hybrid retrieval (auto intent)
""")
    app.run(host="0.0.0.0", port=API_PORT, debug=False)