#services.py
import re
from typing import Optional,List
from openai import OpenAI
from misc.db import (db_get_summary_chunks,db_fts_search, db_get_functionalities)
from misc.vector_store import hybrid_search, chroma_list_all_functionalities
from misc.utils import (parse_json_field,chunk_to_source, JSON_FIELDS)
from misc.prompt import(build_rag_prompt,SYSTEM_PROMPT)
from misc.config import (OPENAI_API_KEY, OPENAI_MODEL)

if not OPENAI_API_KEY:
    raise RuntimeError("Set OPENAI_API_KEY in .env")

openai_client = OpenAI(api_key=OPENAI_API_KEY)



LIST_RE = re.compile(   
    r"\b("
    r"list\s+(all|every|the)?\s*(functionalities|functionality|features?|modules?|sections?|topics?)|"
    r"(all|every)\s+(functionalities|functionality|features?|modules?|sections?)|"
    r"what\s+(are\s+)?(all\s+)?(the\s+)?(functionalities|features?|modules?|sections?|topics?)|"
    r"show\s+(all|me|every)?\s*(functionalities|functionality|features?|modules?)|"
    r"give\s+(me\s+)?(all|every)?\s*(functionalities|functionality|features?|modules?)|"
    r"(functionalities|features?|modules?)\s+(in|of|from|covered\s+in)\s+(the|this)?\s*(doc|document)"
    r")\b",
    re.IGNORECASE,
)

SUMMARISE_RE = re.compile(  
    r"\b("
    r"summary|summarise|summarize|summarised|summarized|"
    r"overview|gist|brief|introduction|intro|"
    r"what\s+(is|does|this|the).{0,20}(document|doc|about)|"
    r"what\s+(is\s+)?this\s+(doc|document)\s+about|"
    r"describe.{0,20}(document|doc)|"
    r"tell\s+me\s+about.{0,15}(document|doc)|"
    r"(document|doc).{0,15}(about|cover|overview|summary)"
    r")\b",
    re.IGNORECASE,
)


def detect_intent(question: str) -> str: #done
    """ Returns one of: 'list_functionalities' | 'summarise_document' | 'specific_query'"""
    if LIST_RE.search(question):
        return "list_functionalities"
    if SUMMARISE_RE.search(question):
        return "summarise_document"
    return "specific_query"


def llm_answer(prompt: str, temperature: float = 0) -> str:
    if not isinstance(prompt, str):
        raise ValueError(f"llm_answer() expected a string prompt, got {type(prompt)}: {prompt!r}")
    
    response = openai_client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": prompt},
        ],
        temperature=temperature,
        max_tokens=2000,
    )
    return response.choices[0].message.content


def handle_summarise_document(
    document_id: str,
    doc_name: str,
    question: str,
    temperature: float,
) -> dict:
    chunks = db_get_summary_chunks(document_id, max_total=15)

    for c in chunks:
        for f in JSON_FIELDS:  
            c[f] = parse_json_field(c.get(f))
    print(f"[SUMMARISE] doc={document_id} chunks={len(chunks)}")

    if not chunks:
        print(f"[SUMMARISE] No DB chunks — falling back to hybrid search")
        chunks = hybrid_search(question, document_id, top_k=12, min_score=0.0)

    if not chunks:
        return {
            "answer":  f"No content found for document '{doc_name}'.",
            "intent":  "summarise_document",
            "sources": [],
        }

  
    prompt = build_rag_prompt(question, chunks, intent="summarise_document")
    answer = llm_answer(prompt, temperature)

    return {
        "answer":  answer,
        "intent":  "summarise_document",
        "sources": [chunk_to_source(c, doc_name) for c in chunks],
    }

def handle_list_functionalities(document_id: str, doc_name: str) -> dict:
    pg_funcs     = set(db_get_functionalities(document_id))
    chroma_funcs = set(chroma_list_all_functionalities(document_id))
    all_funcs    = sorted(pg_funcs | chroma_funcs)

    if not all_funcs:
        answer = f"No functionalities found for document '{doc_name}'."
    else:
        fn_list = "\n".join(f"  {i+1}. {fn}" for i, fn in enumerate(all_funcs))
        answer  = f"The document '{doc_name}' contains {len(all_funcs)} functionalities:\n\n{fn_list}"

    return {
        "answer":          answer,
        "intent":          "list_functionalities",
        "functionalities": all_funcs,
        "sources":         [],
    }

def handle_specific_query(
    question: str,
    document_id: Optional[str],
    doc_name: str,
    top_k: int,
    temperature: float,
    retrieval_mode="hybrid",
) -> dict:
    chunks = hybrid_search(question, document_id, top_k)

    if not chunks:
        print(f"[QUERY] No hybrid results — retrying with lower vector threshold")
        chunks = hybrid_search(question, document_id, top_k, min_score=0.05)

    if not chunks:
        return {
            "answer":  "No relevant content found in the selected document for this question.",
            "intent":  "specific_query",
            "sources": [],
        }

    prompt = build_rag_prompt(question, chunks, intent="specific_query")
    answer = llm_answer(prompt, temperature)

    return {
        "answer":  answer,
        "intent":  "specific_query",
        "sources": [chunk_to_source(c, doc_name) for c in chunks],
    }
