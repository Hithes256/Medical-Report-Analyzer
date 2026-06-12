"""
graph.py — 6-node LangGraph analysis pipeline.

Nodes:
  0. index_report        — chunk + embed the uploaded report
  1. classify_report     — detect report type and sections
  2. analyse_content     — RAG-powered detailed analysis
  3. detect_abnormals    — extract abnormal lab values with severity
  4. generate_recommendations — actionable advice JSON
  5. summarise_report    — plain-language 2–4 paragraph summary
"""

import json
import re
import requests
from typing import TypedDict, Any

from langgraph.graph import StateGraph, END

from rag_engine import RAGRetriever
from utils import safe_parse_json, truncate_text

# ─── Ollama Configuration ──────────────────────────────────────────────────────

OLLAMA_URL       = "http://localhost:11434/api/chat"
DEFAULT_MODEL    = "llama3.2"
LLM_TEMPERATURE  = 0.1
LLM_MAX_TOKENS   = 2048


def call_ollama(prompt: str, model: str = DEFAULT_MODEL) -> str:
    """
    Send a prompt to Ollama local LLM and return the response text.
    Uses /api/chat with a single user message.
    Raises on connection errors to surface clearly in the UI.
    """
    payload = {
        "model"  : model,
        "stream" : False,
        "options": {
            "temperature": LLM_TEMPERATURE,
            "num_predict": LLM_MAX_TOKENS,
        },
        "messages": [
            {"role": "user", "content": prompt}
        ],
    }

    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=180)
        response.raise_for_status()
        data = response.json()
        return data.get("message", {}).get("content", "")
    except requests.exceptions.ConnectionError:
        raise ConnectionError(
            "Cannot connect to Ollama. "
            "Make sure Ollama is running: `ollama serve` and "
            f"model is pulled: `ollama pull {model}`"
        )
    except Exception as e:
        raise RuntimeError(f"Ollama call failed: {e}")


def check_ollama_available(model: str = DEFAULT_MODEL) -> bool:
    """Quick liveness check for Ollama server."""
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=5)
        if r.status_code == 200:
            models = [m["name"] for m in r.json().get("models", [])]
            return any(model in m for m in models)
        return False
    except Exception:
        return False


# ─── Pipeline State ────────────────────────────────────────────────────────────

class AnalysisState(TypedDict):
    # Input
    report_text  : str
    patient_name : str
    report_date  : str
    model        : str
    # Intermediate
    report_chunks: int
    report_type  : str
    sections     : list[str]
    analysis     : str
    # Output
    abnormals    : list[dict]
    recommendations: list[dict]
    summary      : str
    error        : str


# ─── Node Implementations ──────────────────────────────────────────────────────

# We use a module-level retriever singleton so the KB is shared across runs.
_retriever: RAGRetriever = None


def _get_retriever() -> RAGRetriever:
    global _retriever
    if _retriever is None:
        _retriever = RAGRetriever()
    return _retriever


# --- Node 0: index_report ---

def node_index_report(state: AnalysisState) -> AnalysisState:
    """
    Chunk the report text, generate embeddings, and build the in-memory FAISS index.
    """
    try:
        retriever = _get_retriever()
        n_chunks  = retriever.index_report(state["report_text"], source_name="report")
        state["report_chunks"] = n_chunks
        print(f"[Node 0] Indexed {n_chunks} chunks.")
    except Exception as e:
        state["error"] = f"Indexing failed: {e}"
    return state


# --- Node 1: classify_report ---

def node_classify_report(state: AnalysisState) -> AnalysisState:
    """
    Ask the LLM to identify the report type and the sections it contains.
    """
    try:
        snippet = truncate_text(state["report_text"], 1500)
        prompt  = f"""You are a medical document classifier.

Analyze the following medical report excerpt and identify:
1. The report type (e.g., "Complete Blood Count", "Lipid Panel", "Liver Function Test", "Thyroid Function Test", "Urine Analysis", "Metabolic Panel", "Radiology Report", "Discharge Summary", "Prescription", "Other")
2. Key sections/parameters detected (as a list)

Respond ONLY with a valid JSON object in this exact format, no extra text:
{{
  "report_type": "<type>",
  "detected_sections": ["<section1>", "<section2>", ...]
}}

Report excerpt:
{snippet}"""

        raw    = call_ollama(prompt, model=state.get("model", DEFAULT_MODEL))
        parsed = safe_parse_json(raw)

        if parsed and isinstance(parsed, dict):
            state["report_type"] = parsed.get("report_type", "Unknown")
            state["sections"]    = parsed.get("detected_sections", [])
        else:
            state["report_type"] = "Unknown"
            state["sections"]    = []
    except Exception as e:
        state["error"]       = f"Classification error: {e}"
        state["report_type"] = "Unknown"
        state["sections"]    = []

    print(f"[Node 1] Report type: {state['report_type']}")
    return state


# --- Node 2: analyse_content ---

def node_analyse_content(state: AnalysisState) -> AnalysisState:
    """
    Use RAG to retrieve relevant context, then ask the LLM for a detailed analysis.
    """
    try:
        retriever = _get_retriever()
        query     = f"medical analysis of {state.get('report_type', 'medical report')} findings values"
        context   = retriever.retrieve(query, source="both", top_k_report=4, top_k_kb=2)
        snippet   = truncate_text(state["report_text"], 2500)

        ctx_block = f"\n\n[RELEVANT MEDICAL KNOWLEDGE]\n{truncate_text(context, 800)}" if context else ""

        prompt = f"""You are an experienced clinical physician reviewing a medical report.

Patient: {state.get('patient_name', 'Unknown')}
Report Date: {state.get('report_date', 'Unknown')}
Report Type: {state.get('report_type', 'Unknown')}
Detected Sections: {', '.join(state.get('sections', []))}
{ctx_block}

MEDICAL REPORT:
{snippet}

Provide a thorough clinical analysis of this report covering:
- Key findings and what they indicate
- Which values are concerning and why
- Overall patient health picture based on these results
- Important trends or patterns in the data

Write in clear medical language but be detailed and specific."""

        analysis         = call_ollama(prompt, model=state.get("model", DEFAULT_MODEL))
        state["analysis"] = analysis
        print(f"[Node 2] Analysis generated ({len(analysis)} chars).")
    except Exception as e:
        state["error"]    = f"Analysis error: {e}"
        state["analysis"] = "Analysis unavailable."
    return state


# --- Node 3: detect_abnormals ---

def node_detect_abnormals(state: AnalysisState) -> AnalysisState:
    """
    Extract all lab values, compare with reference ranges, and classify severity.
    """
    try:
        snippet = truncate_text(state["report_text"], 2500)
        prompt  = f"""You are a medical lab result interpreter.

Extract ALL measurable parameters from the report below. For each:
- Identify the value and unit
- State the normal reference range
- Classify severity: "normal", "warning" (mildly out of range), or "critical" (significantly abnormal)
- Give a brief explanation

Return ONLY a valid JSON array. No extra text. Use this exact structure:
[
  {{
    "parameter": "Hemoglobin",
    "value": "9.2",
    "unit": "g/dL",
    "reference_range": "13.5–17.5 g/dL",
    "severity": "warning",
    "explanation": "Hemoglobin is below normal range, indicating mild anemia."
  }}
]

If no measurable parameters are found, return an empty array: []

REPORT:
{snippet}"""

        raw     = call_ollama(prompt, model=state.get("model", DEFAULT_MODEL))
        parsed  = safe_parse_json(raw)

        if isinstance(parsed, list):
            state["abnormals"] = parsed
        else:
            state["abnormals"] = []

        print(f"[Node 3] Detected {len(state['abnormals'])} parameters.")
    except Exception as e:
        state["error"]     = f"Abnormal detection error: {e}"
        state["abnormals"] = []
    return state


# --- Node 4: generate_recommendations ---

def node_generate_recommendations(state: AnalysisState) -> AnalysisState:
    """
    Generate actionable, prioritised health recommendations based on findings.
    """
    try:
        abnormals_str = json.dumps(state.get("abnormals", []), indent=2)
        analysis_snip = truncate_text(state.get("analysis", ""), 1000)

        prompt = f"""You are a clinical advisor creating patient recommendations.

Based on the following medical findings, generate 4–7 specific, actionable recommendations.

ABNORMAL PARAMETERS:
{abnormals_str}

ANALYSIS SUMMARY:
{analysis_snip}

Return ONLY a valid JSON array. No extra text. Use this exact format:
[
  {{
    "title": "Monitor Blood Pressure Daily",
    "detail": "Your blood pressure reading was elevated. Check it daily at the same time and log results to share with your doctor.",
    "priority": "high"
  }}
]

Priority must be: "high", "medium", or "low".
Include dietary, lifestyle, follow-up, and medication-review recommendations as appropriate."""

        raw     = call_ollama(prompt, model=state.get("model", DEFAULT_MODEL))
        parsed  = safe_parse_json(raw)

        if isinstance(parsed, list):
            state["recommendations"] = parsed
        else:
            state["recommendations"] = []

        print(f"[Node 4] Generated {len(state['recommendations'])} recommendations.")
    except Exception as e:
        state["error"]           = f"Recommendations error: {e}"
        state["recommendations"] = []
    return state


# --- Node 5: summarise_report ---

def node_summarise_report(state: AnalysisState) -> AnalysisState:
    """
    Write a 2–4 paragraph plain-language summary for the patient.
    """
    try:
        abnormal_count = len([a for a in state.get("abnormals", []) if a.get("severity") != "normal"])
        critical_count = len([a for a in state.get("abnormals", []) if a.get("severity") == "critical"])

        prompt = f"""You are a compassionate doctor explaining medical results to a patient.

Patient: {state.get('patient_name', 'the patient')}
Report Type: {state.get('report_type', 'medical report')}
Total Parameters: {len(state.get('abnormals', []))}
Abnormal Values: {abnormal_count}
Critical Values: {critical_count}

DETAILED ANALYSIS:
{truncate_text(state.get('analysis', ''), 1500)}

Write a clear, reassuring but honest summary in 2–4 paragraphs that:
1. Explains what the report is about in simple terms
2. Highlights the most important findings (good and concerning)
3. Explains what the abnormal values mean for the patient's health
4. What the patient should do next

Use simple language — avoid medical jargon. Be direct but compassionate.
Do NOT include JSON, bullet points, or headers — write in flowing paragraphs."""

        summary         = call_ollama(prompt, model=state.get("model", DEFAULT_MODEL))
        state["summary"] = summary
        print(f"[Node 5] Summary written ({len(summary)} chars).")
    except Exception as e:
        state["error"]   = f"Summary error: {e}"
        state["summary"] = "Summary unavailable."
    return state


# ─── LangGraph Pipeline ────────────────────────────────────────────────────────

def build_pipeline():
    """
    Construct and compile the 6-node LangGraph pipeline.
    Returns a compiled graph that accepts AnalysisState as input.
    """
    workflow = StateGraph(AnalysisState)

    # Register nodes
    workflow.add_node("index_report",             node_index_report)
    workflow.add_node("classify_report",          node_classify_report)
    workflow.add_node("analyse_content",          node_analyse_content)
    workflow.add_node("detect_abnormals",         node_detect_abnormals)
    workflow.add_node("generate_recommendations", node_generate_recommendations)
    workflow.add_node("summarise_report",         node_summarise_report)

    # Linear edges
    workflow.set_entry_point("index_report")
    workflow.add_edge("index_report",             "classify_report")
    workflow.add_edge("classify_report",          "analyse_content")
    workflow.add_edge("analyse_content",          "detect_abnormals")
    workflow.add_edge("detect_abnormals",         "generate_recommendations")
    workflow.add_edge("generate_recommendations", "summarise_report")
    workflow.add_edge("summarise_report",         END)

    return workflow.compile()


def run_analysis(
    report_text : str,
    patient_name: str = "Unknown",
    report_date : str = "",
    model       : str = DEFAULT_MODEL,
) -> dict:
    """
    Run the full 6-node analysis pipeline.
    Returns the final state dict.
    """
    from datetime import datetime

    initial_state: AnalysisState = {
        "report_text"    : report_text,
        "patient_name"   : patient_name,
        "report_date"    : report_date or datetime.now().strftime("%Y-%m-%d"),
        "model"          : model,
        "report_chunks"  : 0,
        "report_type"    : "",
        "sections"       : [],
        "analysis"       : "",
        "abnormals"      : [],
        "recommendations": [],
        "summary"        : "",
        "error"          : "",
    }

    pipeline = build_pipeline()
    final    = pipeline.invoke(initial_state)
    return final


def get_retriever() -> RAGRetriever:
    """Expose the shared retriever for use in app.py."""
    return _get_retriever()
