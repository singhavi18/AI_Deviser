from dotenv import load_dotenv
import os
load_dotenv()
import operator
from typing import List, Dict, TypedDict, Annotated, Any

from pydantic import BaseModel, Field

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from unstructured.partition.pdf import partition_pdf
from docx2pdf import convert
from img_sum import summarize_image_chunk  
import base64
import json
import tempfile
from pathlib import Path

# Import the multi-LLM factory
from multillm import create_llm
from misc.config import MODEL_PRICING
from misc.prompt import (
    detect_functionalities_prompt,
    hybrid_chunk_by_functionality_prompt,
    analyze_functionality_subnode_prompt
)

def calculate_cost_usd(model_name: str, input_tokens: int, output_tokens: int) -> float:
    pricing = MODEL_PRICING.get(model_name)
    if not pricing:
        return 0.0
    return (input_tokens / 1000.0) * pricing["input_per_1k"] + (output_tokens / 1000.0) * pricing["output_per_1k"]

def get_token_usage(obj: Any) -> Dict[str, int]:
    usage = {}
    try:
        meta = getattr(obj, "response_metadata", None) or {}
        usage = meta.get("token_usage", {}) or {}
    except Exception:
        usage = {}

    return {
        "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
        "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
        "total_tokens": int(usage.get("total_tokens", 0) or 0),
    }

class Functionalities(BaseModel):
    items: List[str] = Field(default_factory=list)

class FunctionalityAnalysis(BaseModel):
    functionality_name: str
    text_from_doc: str
    summary: str
    detailed_description: str
    methods_involved: List[str] = Field(default_factory=list)
    actors: List[str] = Field(default_factory=list)
    business_rules: List[str] = Field(default_factory=list)
    dependencies: List[str] = Field(default_factory=list)
    edge_cases: List[str] = Field(default_factory=list)
    assumptions: List[str] = Field(default_factory=list)

class BRDState(TypedDict):
    file_path: str
    file_content: str
    detected_functionalities: List[str]
    functionality_chunks: Dict[str, str]
    processed_functionalities: Annotated[List[FunctionalityAnalysis], operator.add]
    total_input_tokens: Annotated[int, operator.add]
    total_output_tokens: Annotated[int, operator.add]
    total_cost_usd: Annotated[float, operator.add]
    final_output: List[Dict[str, Any]]


# ── Document Extraction ───────────────────────────────────────────────────────

def convert_docx_to_pdf(docx_path: str, output_dir: str) -> str:
    stem = Path(docx_path).stem
    pdf_path = os.path.join(output_dir, f"{stem}.pdf")
    convert(docx_path, pdf_path)
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"Converted PDF not found at: {pdf_path}")
    return pdf_path


def convert_txt_to_pdf(txt_path: str, output_dir: str) -> str:
    stem = Path(txt_path).stem
    pdf_path = os.path.join(output_dir, f"{stem}.pdf")
    with open(txt_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    c = canvas.Canvas(pdf_path, pagesize=A4)
    width, height = A4
    margin, line_height, font_size = 50, 14, 11
    y = height - margin
    c.setFont("Helvetica", font_size)
    for line in lines:
        line = line.rstrip("\n")
        if y < margin:
            c.showPage()
            c.setFont("Helvetica", font_size)
            y = height - margin
        c.drawString(margin, y, line)
        y -= line_height
    c.save()
    return pdf_path

def extract_from_pdf(pdf_path: str, image_output_dir: str = "./extracted_images") -> list:
    os.makedirs(image_output_dir, exist_ok=True)
    elements = partition_pdf(
        filename=pdf_path,
        strategy="hi_res",
        extract_images_in_pdf=True,
        extract_image_block_output_dir=image_output_dir,
        extract_image_block_types=["Image"],
        infer_table_structure=True,
    )
    all_text = []
    for element in elements:
        category = element.category
        final_text = None
        if category == "Table":
            html_table = element.metadata.text_as_html or element.text or ""
            # final_text = ("table", f"FOUND TABLE:\n{html_table}")
            final_text = f"FOUND TABLE:\n{html_table}"
        elif category == "Image":
            image_path = element.metadata.image_path
            if image_path and os.path.exists(image_path):
                ext = os.path.splitext(image_path)[-1].lstrip(".") or "png"
                with open(image_path, "rb") as img_file:
                    b64 = base64.b64encode(img_file.read()).decode("utf-8")
                result = summarize_image_chunk.invoke({
                    "image_b64": b64,
                    "media_type": ext,
                })
                summary = result.get("summary", "")
                # final_text = ("image", f"IMAGE SUMMARY:\n{summary}")
                final_text = f"IMAGE SUMMARY:\n{summary}"
        else:
            raw_text = element.text.strip() if element.text else ""
            if raw_text:
                # final_text = ("text", raw_text)
                final_text = raw_text
        if final_text:
            all_text.append(final_text)
    return all_text

def load_document_text(file_path: str) -> list:
    ext = Path(file_path).suffix.lower()

    if ext == ".json":
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return [json.dumps(data, indent=2)]

    if ext not in {".pdf", ".docx", ".txt"}:
        raise ValueError(f"Unsupported file type: {ext}")

    with tempfile.TemporaryDirectory() as tmp_dir:
        if ext == ".pdf":
            pdf_path = file_path
        elif ext == ".docx":
            pdf_path = convert_docx_to_pdf(file_path, tmp_dir)
        elif ext == ".txt":
            pdf_path = convert_txt_to_pdf(file_path, tmp_dir)

        return extract_from_pdf(pdf_path)

# def load_document(state: BRDState) -> Dict:
#     all_text = load_document_text(state["file_path"])
#     return {
#         "file_content": all_text,
#     }
def load_document(state: BRDState) -> Dict:
    all_text = load_document_text(state["file_path"])

    if isinstance(all_text, list):
        file_content = "\n\n".join(all_text) 
    else:
        file_content = all_text   

    with open("save1.txt", "w", encoding="utf-8") as file:
        file.write(file_content)             

    return {"file_content": file_content}

def parallelize_functionality_processing(state: BRDState):
    sends: List[Send] = []
    for func_name, func_text in state["functionality_chunks"].items():
        sends.append(
            Send(
                "process_functionality",
                {"functionality_name": func_name, "functionality_text": func_text},
            )
        )
    return sends

def assemble_output(state: BRDState) -> Dict[str, Any]:
    by_name: Dict[str, FunctionalityAnalysis] = {}
    for item in state.get("processed_functionalities", []):
        by_name[item.functionality_name.strip().lower()] = item
    ordered: List[Dict[str, Any]] = []
    for name in state.get("detected_functionalities", []):
        key = name.strip().lower()
        if key in by_name:
            ordered.append(by_name[key].model_dump())
        else:
            ordered.append(
                FunctionalityAnalysis(
                    functionality_name=name,
                    text_from_doc=state["functionality_chunks"].get(name, ""),
                    summary="",
                    detailed_description="",
                    methods_involved=[],
                    actors=[],
                    business_rules=[],
                    dependencies=[],
                    edge_cases=[],
                    assumptions=["No analysis produced for this functionality (missing sub-agent output)."],
                ).model_dump()
            )
    return {
        "final_output": ordered,
        "total_input_tokens": int(state.get("total_input_tokens", 0) or 0),
        "total_output_tokens": int(state.get("total_output_tokens", 0) or 0),
        "total_cost_usd": round(float(state.get("total_cost_usd", 0.0) or 0.0), 6),
    }

# ── Dynamic Graph Builder ─────────────────────────────────────────────────────

def build_graph(dynamic_llm: BaseChatModel, model_name: str):
    """
    Builds the LangGraph dynamically around the provided LLM instance.
    This allows us to process different UI requests with completely 
    different models (e.g. OpenAI vs Anthropic) concurrently.
    """
    
    # We define the LLM-dependent nodes as inner functions (closures) 
    # so they can access `dynamic_llm` uniquely for this graph compilation.
    
    def detect_functionalities(state: BRDState) -> Dict[str, Any]:
        prompt = detect_functionalities_prompt(state["file_content"])
        structured = dynamic_llm.with_structured_output(Functionalities)
        resp: Functionalities = structured.invoke(prompt)
        usage = get_token_usage(resp)
        in_toks = usage["prompt_tokens"]
        out_toks = usage["completion_tokens"]
        cost = calculate_cost_usd(model_name, in_toks, out_toks)
        seen = set()
        cleaned: List[str] = []
        for item in resp.items:
            name = (item or "").strip()
            if not name:
                continue
            key = name.lower()
            if key not in seen:
                seen.add(key)
                cleaned.append(name)
        return {
            "detected_functionalities": cleaned,
            "total_input_tokens": in_toks,
            "total_output_tokens": out_toks,
            "total_cost_usd": cost,
        }

    def hybrid_chunk_by_functionality(state: BRDState) -> Dict[str, Any]:
        chunks = {}
        total_in = 0
        total_out = 0
        total_cost = 0.0

        for func_name in state["detected_functionalities"]:
            prompt = hybrid_chunk_by_functionality_prompt(func_name, state["file_content"])
            msg = dynamic_llm.invoke(prompt)
            extracted = (msg.content or "").strip()
            chunks[func_name] = extracted

            usage = get_token_usage(msg)
            in_toks = usage["prompt_tokens"]
            out_toks = usage["completion_tokens"]
            total_in += in_toks
            total_out += out_toks
            total_cost += calculate_cost_usd(model_name, in_toks, out_toks)

        return {
            "functionality_chunks": chunks,
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
            "total_cost_usd": total_cost,
        }

    def analyze_functionality_subnode(state: Dict[str, Any]) -> Dict[str, Any]:
        func_name: str = state["functionality_name"]
        func_text: str = state["functionality_text"]
        prompt = analyze_functionality_subnode_prompt(func_name, func_text)
        structured = dynamic_llm.with_structured_output(FunctionalityAnalysis)
        resp: FunctionalityAnalysis = structured.invoke(prompt)
        usage = get_token_usage(resp)
        in_toks = usage["prompt_tokens"]
        out_toks = usage["completion_tokens"]
        cost = calculate_cost_usd(model_name, in_toks, out_toks)
        return {
            "processed_functionalities": [resp],
            "total_input_tokens": in_toks,
            "total_output_tokens": out_toks,
            "total_cost_usd": cost,
        }

    # Compile subgraph
    sub_builder = StateGraph(dict)
    sub_builder.add_node("process_functionality", analyze_functionality_subnode)
    sub_builder.set_entry_point("process_functionality")
    sub_builder.set_finish_point("process_functionality")
    functionality_subgraph = sub_builder.compile()

    # Compile main graph
    builder = StateGraph(BRDState)
    builder.add_node("load_document", load_document)
    builder.add_node("detect_functionalities", detect_functionalities)
    builder.add_node("hybrid_chunk_by_functionality", hybrid_chunk_by_functionality)
    builder.add_node("process_functionality", functionality_subgraph)
    builder.add_node("assemble_output", assemble_output)

    builder.add_edge(START, "load_document")
    builder.add_edge("load_document", "detect_functionalities")
    builder.add_edge("detect_functionalities", "hybrid_chunk_by_functionality")

    builder.add_conditional_edges(
        "hybrid_chunk_by_functionality",
        parallelize_functionality_processing,
        ["process_functionality"],
    )

    builder.add_edge("process_functionality", "assemble_output")
    builder.add_edge("assemble_output", END)

    return builder.compile()

def run_brd_agent(
    file_path: str, 
    provider: str = "openai", 
    model_name: str = "gpt-4o-mini", 
    api_key: str = None
) -> Dict[str, Any]:
    """
    Main entry point for UI integration. 
    Accepts dynamic parameters for which model to use.
    """
    
    # 1. Provide a default API key from environment if None is passed (for local testing)
    if not api_key:
        if provider in ("openai", "deepseek"):
            api_key = os.getenv("OPENAI_API_KEY")
        elif provider in ("anthropic", "claude"):
            api_key = os.getenv("ANTHROPIC_API_KEY")
        elif provider in ("gemini", "google"):
            api_key = os.getenv("GOOGLE_API_KEY")
        elif provider in ("grok", "xai"):
            api_key = os.getenv("XAI_API_KEY")
            
    if not api_key:
        raise ValueError(f"API key for {provider} was not provided and was not found in environment variables.")

    # 2. Instantiate the exact LLM required for this request
    dynamic_llm = create_llm(
        provider=provider,
        model_name=model_name,
        api_key=api_key,
        temperature=0.0
    )
    
    # 3. Build a specific graph bound to this LLM
    graph = build_graph(dynamic_llm, model_name)
    
    # 4. Invoke it
    initial_state: BRDState = {
        "file_path": file_path,
        "file_content": "",
        "detected_functionalities": [],
        "functionality_chunks": {},
        "processed_functionalities": [],
        "total_input_tokens": 0,
        "total_output_tokens": 0,
        "total_cost_usd": 0.0,
        "final_output": [],
    }
    return graph.invoke(initial_state)

if __name__ == "__main__":
    from tqdm import tqdm
    import pandas as pd
    
    doc_process = [r"D:\AI - AiDeviser (end-to-end)\RequirementDocs\amazon_auth_FR.pdf"]
    output_dir = "new_output"
    os.makedirs(output_dir, exist_ok=True)
    
    for doc_name in tqdm(doc_process):
        save_file = os.path.join(
            output_dir,
            os.path.basename(doc_name).replace('.pdf', '.xlsx')
        )
        print(f"Processing {doc_name} and saving results to {save_file}...")
        
        # Test with the dynamic structure
        result = run_brd_agent(
            file_path=doc_name,
            provider="openai",
            model_name="gpt-4o-mini",
            api_key=os.getenv("OPENAI_API_KEY")
        )
        
        df1 = pd.DataFrame(result['final_output'])
        df2 = pd.DataFrame({
            "Input_token": [result["total_input_tokens"]],
            "Tokens out": [result["total_output_tokens"]],
            "Cost (USD)": [result["total_cost_usd"]]
        })
        
        if os.path.exists(save_file):
            os.remove(save_file)
            
        with pd.ExcelWriter(save_file, engine="openpyxl") as writer:
            df1.to_excel(writer, sheet_name="chunks", index=False)
            df2.to_excel(writer, sheet_name="cost", index=False)
