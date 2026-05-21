import json
import os
from typing import Any, Mapping, Sequence, Union
import psycopg2
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

load_dotenv()

PROMPT_TEMPLATE = """
You are an expert test automation engineer.

Using ONLY the following test case details, generate a clean, runnable
{language_token}-based {framework} end-to-end automation script that:
- Implements each step precisely (derive locators sensibly; add comments per step).
- Uses robust waits and clear assertions; avoid sleeps.
- Includes minimal setup/teardown (and base URL placeholder if needed).
- Do NOT invent requirements beyond the given details.

Return ONLY the code (no explanation).

TEST CASE DETAILS:
Description:
{description}

Test Steps:
{steps_text}

Expected Result:
{expected_result}

Test Data:
{test_data_text}
""".strip()


def generate_automation_script(
    *,
    description: str,
    steps: Union[str, Sequence[Any]],
    expected_result: str,
    test_data: Union[str, Mapping[str, Any], None] = None,
    language_token: str = "javascript",
    framework: str = "Cypress",
    model: str = "gpt-4o-mini",
    temperature: float = 0.0,
) -> str:
    
    """Generate an automation script from caller-provided values using LangChain."""
    
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY is not set")

    if steps is None:
        steps_text = ""
    elif isinstance(steps, str):
        steps_text = steps.strip()
    else:
        steps_text = "\n".join(f"- {str(step).strip()}" for step in steps if str(step).strip())

    if test_data is None:
        test_data_text = "{}"
    elif isinstance(test_data, str):
        test_data_text = test_data.strip() or "{}"
    else:
        test_data_text = json.dumps(dict(test_data), ensure_ascii=True)

    llm = ChatOpenAI(model=model, temperature=temperature, api_key=api_key)
    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)

    chain = prompt | llm | StrOutputParser()

    return chain.invoke(
        {
            "language_token": language_token,
            "framework": framework,
            "description": description or "",
            "steps_text": steps_text,
            "expected_result": expected_result or "",
            "test_data_text": test_data_text,
        }
    )


def open_pg_connection():
    return psycopg2.connect(
        host=os.getenv("PG_HOST"),
        port=int(os.getenv("PG_PORT", "5432")),
        dbname=os.getenv("PG_NAME"),
        user=os.getenv("PG_USER"),
        password=os.getenv("PG_PASSWORD"),
    )

def fetch_script_generation_inputs_by_doc(document_id: str, test_case_ids=None):
    with open_pg_connection() as conn:
        with conn.cursor() as cur:
            if test_case_ids:
                cur.execute(
                    """
                    SELECT test_case_id, test_case_description, test_case_step, expected_result, test_data
                    FROM public.rag_test_cases
                    WHERE document_id = %s
                      AND test_case_id = ANY(%s)
                    ORDER BY id ASC
                    """,
                    (str(document_id), list(test_case_ids)),
                )
            else:
                cur.execute(
                    """
                    SELECT test_case_id, test_case_description, test_case_step, expected_result, test_data
                    FROM public.rag_test_cases
                    WHERE document_id = %s
                    ORDER BY id ASC
                    """,
                    (str(document_id),),
                )
            rows = cur.fetchall()

    result = {}
    for row in rows:
        test_case_id, description, steps, expected_result, test_data = row

        if isinstance(test_data, str):
            try:
                test_data = json.loads(test_data)
            except Exception:
                pass

        result[str(test_case_id)] = {
            "description": description,
            "steps": steps,
            "expected_result": expected_result,
            "test_data": test_data,
        }

    return result


def script_gen_manual(desc, steps, exp, test_data):
    return generate_automation_script(
        description=desc,
        steps=steps,
        expected_result=exp,
        test_data=test_data,
    )


if __name__ == "__main__":
    script = script_gen_manual(
        desc="Verify that an error message is displayed when the email format is incorrect.",
        steps=[
            "Navigate to the login page.",
            "Enter an invalid email format in the email field.",
            "Click on the Sign in button.",
        ],
        exp="Please enter valid email address.",
        test_data={"email": "invalidemail.com"},
    )
    print(script)
