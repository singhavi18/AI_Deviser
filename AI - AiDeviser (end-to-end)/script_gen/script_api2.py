from flask import Flask, jsonify, request

from script_gen import generate_automation_script

app = Flask(__name__)

@app.post("/generate-scripts")
def generate_scripts():
    body = request.get_json(silent=True)

    if isinstance(body, list):
        test_cases = body
    elif isinstance(body, dict) and isinstance(body.get("payload"), list):
        test_cases = body["payload"]
    else:
        return jsonify({"error": "Request body must be a list of test cases or {'payload': [...]}"}), 400

    output_data = {}
    for idx, tc in enumerate(test_cases, start=1):
        if not isinstance(tc, dict):
            output_data[f"item_{idx}"] = {"error": "Each payload item must be an object"}
            continue

        item_key = str(tc.get("test_case_id") or f"item_{idx}")

        description = tc.get("description")
        steps = tc.get("steps")
        expected_result = tc.get("expected_result", tc.get("expected"))
        test_data = tc.get("test_data")
        language = tc.get("language")
        framework = tc.get("framework")

        if description is None or steps is None or expected_result is None or language is None or framework is None:
            output_data[item_key] = {
                "error": "Each item must include description, steps, expected/expected_result, language, and framework"
            }
            continue

        try:
            generated_script = generate_automation_script(
                description=description,
                steps=steps,
                expected_result=expected_result,
                test_data=test_data,
                language_token=language,
                framework=framework,
            )
            output_data[item_key] = {
                "success": True,
                "code": generated_script,
            }
        except Exception as e:
            output_data[item_key] = {
                "success": False,
                "code": "",
                "error": str(e),
            }

    return jsonify(output_data), 200


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True)






