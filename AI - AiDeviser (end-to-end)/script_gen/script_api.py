from flask import Flask, Response, jsonify, request

from script_gen import (
    fetch_script_generation_inputs_by_doc,
    generate_automation_script,
)

app = Flask(__name__)

@app.post("/generate-scripts")
def generate_scripts():
    body = request.get_json(silent=True)

    if isinstance(body, list):
        body = body[0] if body else {}

    doc_id = body.get("doc_id")
    test_case_ids = body.get("test_case_ids")

    if doc_id is None:
        return jsonify({"error": "'doc_id' is required"}), 400

    if test_case_ids is not None and not isinstance(test_case_ids, list):
        return jsonify({"error": "'test_case_ids' must be a list when provided"}), 400

    inputs_by_test_case = fetch_script_generation_inputs_by_doc(
        document_id=str(doc_id),
        test_case_ids=test_case_ids,
    )

    if not inputs_by_test_case:
        return jsonify({"error": f"No test cases found for doc_id={doc_id}"}), 404

    output_data = {}
    for tc_id, tc_inputs in inputs_by_test_case.items():
        try:
            output_data[tc_id] = {
                "inputs": tc_inputs,
                "generated_script": generate_automation_script(**tc_inputs),
            }
        except Exception as exc:
            output_data[tc_id] = {"error": str(exc)}

    return jsonify({"doc_id": doc_id, "data": output_data}), 200


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True)






