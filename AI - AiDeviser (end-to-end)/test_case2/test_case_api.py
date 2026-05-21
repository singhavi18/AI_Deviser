import os
import json
from contextlib import contextmanager
from datetime import datetime

from flask import Flask, request, jsonify
from dotenv import load_dotenv
import psycopg2
from psycopg2.extras import RealDictCursor
from db_config import ensure_table, validate_document_and_functionality
from generate_up import TestCaseGeneratorAgent, TestCaseStep

load_dotenv()

app = Flask(__name__)

agent = TestCaseGeneratorAgent()

def _parse_and_validate_body(body: dict) -> tuple[int | None, str, str, dict | None]:
    """
    Returns (document_id, functionality, requirement, errors).
    errors is None if valid.
    """
    raw_document_id = body.get("document_id")
    functionality   = (body.get("functionality") or "").strip()
    requirement     = (body.get("requirement")   or "").strip()

    errors = {}
    if raw_document_id is None:
        errors["document_id"] = "Required"
    if not functionality:
        errors["functionality"] = "Required"
    if errors:
        return None, functionality, requirement, errors

    try:
        document_id = int(raw_document_id)
    except (TypeError, ValueError):
        return None, functionality, requirement, {"document_id": "Must be a valid integer"}

    return document_id, functionality, requirement, None


# ── Endpoints ────────────────────────────────────────────────────────────────────
@app.route("/health", methods=["GET"])
def health_check():
    return jsonify({
        "status":    "healthy",
        "timestamp": datetime.now().isoformat(),
        "model":     os.getenv("OPENAI_MODEL") or "",
    }), 200


@app.route("/generate-test-cases", methods=["POST"])
def generate_and_refine():
    """
    Generate test cases and optionally refine in one call.
    {
        "document_id":   123,
        "functionality": "Login",
        "requirement":   "Users must...",  # optional
        "instruction":   "Add edge cases"  # optional — triggers refine
    }
    """
    body = request.get_json(silent=True) or {}
    document_id, functionality, requirement, errors = _parse_and_validate_body(body)
    instruction = (body.get("instruction") or "").strip()

    if errors:
        return jsonify({"success": False, "errors": errors}), 400

    if not validate_document_and_functionality(document_id, functionality):
        return jsonify({"success": False, "error": "No chunks found."}), 404

    requirement_text = requirement or f"Generate detailed test cases for functionality: {functionality}"

    try:
        test_cases = agent.generate_test_cases(
            document_id=str(document_id),
            functionality_name=functionality,
            requirement_text=requirement_text,
        )
        if not test_cases:
            return jsonify({"success": False, "error": "No test cases generated."}), 500

        if instruction:
            test_cases = agent.refine_test_cases(
                test_cases=test_cases,   
                instruction=instruction,
            )
            if not test_cases:
                return jsonify({"success": False, "error": "Refinement returned no test cases."}), 500

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

    return jsonify({
        "success":       True,
        "document_id":   document_id,
        "functionality": functionality,
        "refined":       bool(instruction),
        "count":         len(test_cases),
        "test_cases":    test_cases,
    }), 200




# ── Startup ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    API_PORT = 5000

    print(f"""
🚀 Test Case Generation API
────────────────────────────────────────
📡 Available Endpoints:

   🧪 POST /generate-test-cases   - Generate test cases
   ❤️  GET  /health                - API status

🌐 Server running at: http://localhost:{API_PORT}
────────────────────────────────────────
""")

    ensure_table()
    app.run(debug=True, use_reloader=False, port=API_PORT)