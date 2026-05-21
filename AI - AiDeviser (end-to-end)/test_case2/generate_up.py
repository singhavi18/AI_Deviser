import json
import logging
import os
from typing import Any, Dict, List, Optional, Union

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field, ValidationError, model_validator
from langchain.prompts import PromptTemplate
from langchain.output_parsers import PydanticOutputParser

from db_config import get_chunks_by_document
from prompts_up import GEN_PROMPT, REFINE_PROMPT


load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL   = os.getenv("OPENAI_MODEL", "gpt-4o-mini")


class StepDetail(BaseModel):
    step: str = Field(..., description="The sequential action or check. Use direct imperative verbs (e.g., 'Navigate to...', 'Enter...').")
    expected: str = Field(..., description="The expected outcome for this specific step. Must be an assertion (e.g., '... should open successfully.'). Use 'N/A' if none.")

class TestCaseStep(BaseModel):
    description:    str            = Field(..., description="Overall description of this specific test case.")
    functionality:  str            = Field(..., description="Feature or module under test.")
    postconditions: str            = Field(..., description="System state after successful execution.")
    preconditions:  str            = Field(..., description="Conditions that must be true before execution.")
    priority:       str            = Field(..., description="High | Medium | Low")
    scenario_id:    str            = Field(..., description="Unique scenario identifier, e.g. SC_LOGIN_001.")
    test_steps:     List[StepDetail] = Field(..., description="Sequential actions and their expected outcomes.")
    tags:           List[str]      = Field(..., description="Labels for categorising the test case.")
    test_case_id:   str            = Field(..., description="Unique test case ID, e.g. TC_LOGIN_VALID_001.")
    test_case_name: str            = Field(..., description="Short human-readable name.")
    test_data:      Optional[dict] = Field(None, description="Input values used in steps.")
    test_type:      str            = Field(..., description="Positive | Negative | Boundary | Edge Case")

    # @model_validator(mode="after")
    # def validate_steps_expected_alignment(self):
    #     if len(self.steps) != len(self.expected):
    #         raise ValueError(
    #             f"Mismatch between steps ({len(self.steps)}) "
    #             f"and expected ({len(self.expected)})"
    #         )

    #     return self

class TestCaseOutput(BaseModel):
    test_cases: List[TestCaseStep] = Field(..., description="List of generated test cases.")


def build_context_block(chunks: List[Dict[str, Any]]) -> str:
    """Combine multiple chunks into a structured, LLM-friendly context block."""
    if not chunks:
        return "(No chunks found for this document.)"

    parts: List[str] = []
    for i, c in enumerate(chunks, 1):
        actors_raw = c.get("actors")
        if isinstance(actors_raw, list):
            actors_str = "\n".join(f"  - {a}" for a in actors_raw)
        elif isinstance(actors_raw, dict):
            actors_str = "\n".join(f"  - {k}: {v}" for k, v in actors_raw.items())
        elif actors_raw:
            actors_str = f"  - {actors_raw}"
        else:
            actors_str = "  - N/A"

        parts.append(
            f"**Chunk {i}**\n"
            f"\n**Functionality**\n"
            f"  - {c.get('functionality_name') or 'N/A'}\n"
            f"\n**Document Text**\n"
            f"{(c.get('text_from_doc') or 'N/A').strip()}\n"
            f"\n**Summary**\n"
            f"{(c.get('summary') or 'N/A').strip()}\n"
            f"\n**Description**\n"
            f"{(c.get('detailed_description') or 'N/A').strip()}\n"
            f"\n**Actors**\n"
            f"{actors_str}\n"
        )

    return "\n\n".join(parts)

# def align_expected_results(test_case: dict) -> dict:

#     steps = test_case.get("steps", [])
#     expected = test_case.get("expected", [])

#     if not isinstance(expected, list):
#         expected = []

#     expected = [
#         item.strip() if isinstance(item, str) and item.strip()
#         else "N/A"
#         for item in expected
#     ]

#     step_count = len(steps)
#     expected_count = len(expected)

#     if expected_count < step_count:
#         logger.warning(
#             "Mismatch in test_case_id=%s | steps=%d expected=%d",
#             test_case.get("test_case_id"),
#             step_count,
#             expected_count
#         )

#         expected.extend(
#             ["N/A"] * (step_count - expected_count)
#         )

#     elif expected_count > step_count:
#         logger.warning(
#             "Extra expected results in test_case_id=%s",
#             test_case.get("test_case_id")
#         )

#         expected = expected[:step_count]

#     test_case["expected"] = expected
#     return test_case


class TestCaseGeneratorAgent:
    """
    Agent that fetches RAG chunks, calls the LLM with JSON mode,
    validates output with Pydantic, and persists results.
    """

    def __init__(self, model_name: str = OPENAI_MODEL, temperature: float = 0.3):
        if not OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY not found. Set it in a .env file or export it.")

        self.llm = ChatOpenAI(
            model_name=model_name,
            temperature=temperature,
            openai_api_key=OPENAI_API_KEY,
            model_kwargs={"response_format": {"type": "json_object"}},
        )

        self.output_parser = PydanticOutputParser(pydantic_object=TestCaseOutput)
        self.chain = self._build_chain()
        self.refine_chain = self._build_refine_chain()

    def _build_chain(self):
        prompt = PromptTemplate(
            template=GEN_PROMPT,
            input_variables=["context_block", "requirement_text"],
            partial_variables={
                "format_instructions": self.output_parser.get_format_instructions()
            },
        )
        return prompt | self.llm | self.output_parser

    def _build_refine_chain(self):
        prompt = PromptTemplate(
            template=REFINE_PROMPT,
            input_variables=["current_test_cases", "instruction"],
            partial_variables={
                "format_instructions": self.output_parser.get_format_instructions()
            },
        )
        return prompt | self.llm | self.output_parser
    
    def generate_test_cases(
        self,
        document_id: str,
        functionality_name: str,
        requirement_text: Optional[str] = None,

    ) -> Optional[List[dict]]:
        """
        Full pipeline: fetch chunks → build context → call LLM →
        validate → optionally persist → return list of dicts.
        """
        if not document_id:
            logger.error("document_id is required.")
            return []

        logger.info("Fetching chunks for document_id='%s', functionality='%s'…",
                    document_id, functionality_name)
        chunks = get_chunks_by_document(document_id, functionality_name)
        logger.info("Found %d chunk(s).", len(chunks))

        if not chunks:
            return []

        context_block = build_context_block(chunks)
        # logger.debug("Context block:\n%s", context_block)

        logger.info("Sending generation request to %s…", self.llm.model_name)
        try:
            result: TestCaseOutput = self.chain.invoke({
                "context_block": context_block,
                "requirement_text": requirement_text or "",
            })
        except Exception as e:
            logger.error("Generation failed: %s", e)
            return []

        test_cases_list = []
        for tc in result.test_cases:
            row = tc.model_dump()
            test_steps = row.pop("test_steps", [])
            row["steps"] = [ts["step"] for ts in test_steps]
            row["expected"] = [ts["expected"] for ts in test_steps]
            # row = align_expected_results(row)
            test_cases_list.append(row)
        

        return test_cases_list


    def refine_test_cases(
        self,
        test_cases: List[Union[TestCaseStep, dict]],
        instruction: str,

    ) -> List[dict]:
        """
        Refine an existing set of test cases via a second LLM call.
        Accepts either TestCaseStep objects or plain dicts.
        """
        if not test_cases:
            logger.warning("No test cases passed to refine.")
            return []
        
        serialisable = []
        for tc in test_cases:
            if isinstance(tc, TestCaseStep):
                row = tc.model_dump()
            else:
                row = dict(tc)
                if "steps" in row and "expected" in row and "test_steps" not in row:
                    steps = row.get("steps", [])
                    expected = row.get("expected", [])
                    test_steps = []
                    for i in range(max(len(steps), len(expected))):
                        s = steps[i] if i < len(steps) else ""
                        e = expected[i] if i < len(expected) else ""
                        test_steps.append({"step": s, "expected": e})
                    row["test_steps"] = test_steps
                    row.pop("steps", None)
                    row.pop("expected", None)
            serialisable.append(row)

        payload = json.dumps(serialisable, ensure_ascii=False)

        logger.info("Sending refinement request to %s…", self.llm.model_name)
        try:
            result: TestCaseOutput = self.refine_chain.invoke({
                "current_test_cases": payload,
                "instruction": instruction or "Refine test cases to improve coverage and clarity.",
            })
        except Exception as e:
            logger.error("LLM refinement failed: %s", e)
            return []

        # refined_list = [tc.model_dump() for tc in result.test_cases]
        refined_list = []

        for tc in result.test_cases:
            row = tc.model_dump()
            test_steps = row.pop("test_steps", [])
            row["steps"] = [ts["step"] for ts in test_steps]
            row["expected"] = [ts["expected"] for ts in test_steps]
            # row = align_expected_results(row)
            refined_list.append(row)

        logger.info("Refined to %d test case(s).", len(refined_list))

        return refined_list



#----------- Entry point ---------------------

if __name__ == "__main__":
    DOCUMENT_ID        = "439"
    FUNCTIONALITY_NAME = "Insert Column Details"
    JSON_OUTPUT_PATH   = "output/test_cases_meow.json"
    REFINED_OUTPUT_PATH = "output/refined_test_cases_meow.json"

    agent = TestCaseGeneratorAgent()
    requirement_text = f"Generate detailed test cases for functionality: {FUNCTIONALITY_NAME}"

    logger.info("🚀 Running Test Case Generator…")
    logger.info("📄 Document ID   : %s", DOCUMENT_ID)
    logger.info("⚙️  Functionality : %s", FUNCTIONALITY_NAME)

    result = agent.generate_test_cases(
        document_id=DOCUMENT_ID,
        functionality_name=FUNCTIONALITY_NAME,
        requirement_text=requirement_text,
        # save_json=True,
        json_output_path=JSON_OUTPUT_PATH,
        # persist_to_db=False,
    )

    if result:
        logger.info("✅ %d test case(s) generated successfully.", len(result))
        logger.info("First case:\n%s", json.dumps(result[0], indent=2))

        logger.info("🔄 Refining with edge cases…")
        refined = agent.refine_test_cases(
            test_cases=result,
            instruction="Add 2 edge cases: empty column name, duplicate column name.",
            json_output_path=REFINED_OUTPUT_PATH,
            # persist_to_db=False,
        )
        logger.info("Refined to %d test case(s).", len(refined))
    else:
        logger.error("❌ Failed to generate test cases.")