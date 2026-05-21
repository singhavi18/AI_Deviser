from typing import List, Dict

def detect_functionalities_prompt(file_content: str) -> str:
    return f"""
You are analyzing a Business Requirement Document (BRD).

Task:
- Identify all distinct functionalities / modules described in the document.
- Do NOT split one feature into multiple items unless they are truly separate.
- Use short, clear names (3-8 words).
- Return ONLY the list of functionality names.

BRD (verbatim):
{file_content}
"""

def hybrid_chunk_by_functionality_prompt(func_name: str, file_content: str) -> str:
    return f"""
You are extracting BRD content related to a specific functionality.

Functionality:
{func_name}

Instructions:
- Extract ALL text relevant to this functionality from the BRD.
- Include requirements, business rules, acceptance criteria, validations, flows, and edge cases if present.
- Prefer verbatim excerpts and preserve key bullet points/numbering.
- If content is not found, return "NOT_FOUND".

BRD (verbatim):
{file_content}

Return ONLY the extracted text.
"""

def analyze_functionality_subnode_prompt(func_name: str, func_text: str) -> str:
    return f"""
You are a senior software architect and tech lead.

Analyze this BRD functionality and produce an implementation-ready specification.

Functionality name:
{func_name}

Extracted BRD text (verbatim):
{func_text}

Return the following fields:
1) summary: 2-3 lines describing what the functionality does.
2) detailed_description: engineering-ready description (flows, key validations, data, integrations). Keep it concise but complete.
3) methods_involved: list of likely methods/functions for implementation (backend/frontend). Use clean names like:
   - validateInput()
   - createUser()
   - authenticate()
   - sendNotification()
   Only include methods that are supported by the text; do NOT invent external systems.
4) actors: list of involved actors/roles (e.g., User, Admin, System).
5) business_rules: list of rules/constraints.
6) dependencies: list of other modules/services implied by the BRD text (keep conservative).
7) edge_cases: list of edge cases / failure cases.
8) assumptions: list of assumptions you made due to missing info.

Important:
- If extracted text is "NOT_FOUND" or empty, still return a best-effort analysis but clearly note uncertainty in assumptions.
"""


def best_text(chunk: dict) -> str:
    parts = []

    text        = (chunk.get("text_from_doc") or "").strip()
    summary     = (chunk.get("summary") or "").strip()
    description = (chunk.get("detailed_description") or "").strip()
    actors      = chunk.get("actors") or []
    rules       = chunk.get("business_rules") or []

    if text:        parts.append(text)
    if summary:     parts.append(f"Summary: {summary}")
    if description: parts.append(f"Description: {description}")
    if actors:      parts.append(f"Actors: {', '.join(actors)}")
    if rules:       parts.append(f"Business Rules: {'; '.join(rules)}")

    if parts:
        return "\n".join(parts)

    fallback_parts = []
    deps    = chunk.get("dependencies") or []
    assums  = chunk.get("assumptions") or []
    methods = chunk.get("methods_involved") or []
    edges       = chunk.get("edge_cases") or []

    if deps:    fallback_parts.append(f"Dependencies: {', '.join(deps)}")
    if assums:  fallback_parts.append(f"Assumptions: {'; '.join(assums)}")
    if methods: fallback_parts.append(f"Methods: {', '.join(methods)}")
    if edges:   fallback_parts.append(f"Edge Cases: {'; '.join(edges)}")

    return "\n".join(fallback_parts) if fallback_parts else "(no description available)"


def build_rag_prompt(question: str, chunks: List[dict], intent: str = "specific_query") -> str: #need to be updated
    """
    Builds the LLM prompt from chunks.
    best_text is the single source of truth for chunk content — no manual field appends.
    """
    context_parts = []
    for i, c in enumerate(chunks[:10], 1):
        fn   = c.get("functionality_name") or "Unknown"
        body  = best_text(c)
        block = f"[{i}] Functionality: {fn}\n{body}"
        context_parts.append(block)

    context = "\n\n---\n\n".join(context_parts)

    if intent == "summarise_document":
        instruction = """Your task is to summarise the document based ONLY on the excerpts provided.

                            RULES:
                            - Do NOT add any information not present in the excerpts.
                            - If a field is missing for a functionality, skip it entirely — do not infer or assume.
                            - Be brief. One to two lines per functionality maximum.

                            OUTPUT FORMAT — use this exact structure:
                            **1. <Functionality Name>**
                            - **Purpose:** <what it does>
                            - **Actors:** <if available>
                            - **Key Rules:** <if available>
                            - **Dependencies:** <if available>

                            2. <Functionality Name>
                            ...

                            If no meaningful content is found, respond with:
                            "I'm sorry, I wasn't able to find enough information in this document."
                            """
        
    else:
        instruction = """Answer the user's question using ONLY the document excerpts above. Nothing else.

        STRICT RULES:
        - Read ALL excerpts carefully before concluding the answer is missing.
        - If the exact term isn't present, look for related concepts, synonyms, or adjacent information in the excerpts.
        - Only say the information is unavailable if you have read every excerpt and found absolutely nothing relevant.
        - Use only what is explicitly written — do NOT infer, assume, or add your own knowledge.
        - Keep the answer short and direct — 1 to 4 sentences unless the content is a list or steps.
        - Do NOT mention functionality names, chunk names, or retrieval details.
        - If the question is vague (e.g. "explain that", "tell me more"), respond with:
        "Could you clarify which feature or process you're referring to?"

        TABLE HANDLING:
        - If a table is explicitly present in the document excerpts:
        - Extract and return it as a clean HTML table string.
        - Preserve original rows, columns, and headers.
        - If no table is present:
            Do NOT mention the table field at all.

        RESPONSE FORMAT (STRICT):

        1. text:
            - A structured markdown answer using:
                - bold headings
                - bullet points
                - numbered steps (if applicable)
        2. table:
            - HTML table string OR null

        FORMATTING RULES:

            - Steps → numbered list
            - Features / rules → bullet points
            - Single fact → 1–2 sentences with bold keyword

        FALLBACK:
        If nothing relevant is found:
        "I'm sorry, I wasn't able to find any information related to your query in this document."
        """

    return f"""You are a document assistant. You answer questions strictly based on the provided document excerpts.
You have no knowledge outside of what is given below. Do not guess, infer, or expand beyond the text.

---
DOCUMENT EXCERPTS:
{context}

---
USER QUESTION:
{question}

---
INSTRUCTIONS:
{instruction}

ANSWER:"""

#--system prompt--

SYSTEM_PROMPT = (
    "You are a requirement-analysis assistant. "
    "Answer only from the document excerpts provided to you."
)



