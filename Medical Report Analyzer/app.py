"""
app.py — Streamlit UI for the Medical Report Analyser.

Tabs:
  1. 🔬 Upload & Analyse   — Run the full LangGraph pipeline
  2. 📈 Trend Analysis     — Plotly charts of historical abnormal counts
  3. 📋 History            — Browse previous reports
  4. 🧠 Knowledge Base     — Manage the medical KB
"""

import json
import os
import tempfile
from datetime import datetime
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# ─── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Medical Report Analyser",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:wght@300;400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}
h1, h2, h3, .big-title {
    font-family: 'DM Serif Display', serif;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f2027 0%, #203a43 50%, #2c5364 100%);
    color: #e0f0ff;
}
section[data-testid="stSidebar"] * { color: #e0f0ff !important; }

/* ── Cards ── */
.metric-card {
    background: linear-gradient(135deg, #1e3a5f 0%, #0d2137 100%);
    border: 1px solid #2a5a8a;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    text-align: center;
    color: white;
}
.metric-card .value { font-size: 2.2rem; font-weight: 700; color: #5bc8fa; }
.metric-card .label { font-size: 0.85rem; color: #9ec8e8; margin-top: 4px; }

/* ── Severity badges ── */
.badge-critical { background:#ff4b4b; color:white; padding:2px 10px; border-radius:20px; font-size:0.78rem; font-weight:600; }
.badge-warning  { background:#ffa500; color:white; padding:2px 10px; border-radius:20px; font-size:0.78rem; font-weight:600; }
.badge-normal   { background:#21c45d; color:white; padding:2px 10px; border-radius:20px; font-size:0.78rem; font-weight:600; }

/* ── Priority badges ── */
.priority-high   { background:#ff4b4b; color:white; padding:2px 10px; border-radius:20px; font-size:0.78rem; }
.priority-medium { background:#ffa500; color:white; padding:2px 10px; border-radius:20px; font-size:0.78rem; }
.priority-low    { background:#21c45d; color:white; padding:2px 10px; border-radius:20px; font-size:0.78rem; }

/* ── Parameter rows ── */
.param-row {
    background: #0d1f33;
    border-left: 4px solid #2a5a8a;
    border-radius: 0 8px 8px 0;
    padding: 0.8rem 1rem;
    margin-bottom: 0.6rem;
}
.param-row.critical { border-left-color: #ff4b4b; background: #1a0d0d; }
.param-row.warning  { border-left-color: #ffa500; background: #1a130d; }
.param-row.normal   { border-left-color: #21c45d; background: #0d1a0f; }

/* ── Rec card ── */
.rec-card {
    background: #0d1f33;
    border: 1px solid #1e4060;
    border-radius: 10px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.7rem;
}

/* ── Summary box ── */
.summary-box {
    background: linear-gradient(135deg, #0d2137 0%, #0a1929 100%);
    border: 1px solid #1e4060;
    border-radius: 14px;
    padding: 1.5rem 2rem;
    line-height: 1.8;
    color: #cce4f7;
    font-size: 1rem;
}

/* ── Step indicator ── */
.step-active   { color: #5bc8fa; font-weight: 600; }
.step-done     { color: #21c45d; }
.step-pending  { color: #4a6a80; }

/* ── Main bg ── */
.main .block-container { background: #071826; }
</style>
""", unsafe_allow_html=True)

# ─── History Helpers ───────────────────────────────────────────────────────────

HISTORY_FILE = "report_history.json"


def load_history() -> list:
    if not os.path.exists(HISTORY_FILE):
        return []
    try:
        with open(HISTORY_FILE, "r") as f:
            return json.load(f)
    except Exception:
        return []


def save_history(entry: dict):
    history = load_history()
    history.append(entry)
    with open(HISTORY_FILE, "w") as f:
        json.dump(history, f, indent=2, default=str)


# ─── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🩺 MedReport AI")
    st.markdown("*RAG-Powered Clinical Intelligence*")
    st.divider()

    # Ollama status
    from graph import check_ollama_available, DEFAULT_MODEL
    model_choice = st.selectbox(
        "🤖 LLM Model",
        ["llama3.2", "mistral", "llama3.1", "phi3"],
        index=0,
    )

    ollama_ok = check_ollama_available(model_choice)
    if ollama_ok:
        st.success(f"✅ Ollama connected ({model_choice})")
    else:
        st.error("❌ Ollama not reachable")
        st.markdown("""
**Fix:**
```bash
ollama serve
ollama pull llama3.2
```
""")

    st.divider()
    st.markdown("""
**🔐 Privacy First**
- 100% local processing
- No cloud API calls
- All data stays on your machine
""")
    st.divider()
    st.caption("Medical Report Analyser v1.0")
    st.caption("Powered by LangGraph + FAISS + Ollama")


# ─── Tabs ──────────────────────────────────────────────────────────────────────

tab1, tab2, tab3, tab4 = st.tabs([
    "🔬 Upload & Analyse",
    "📈 Trend Analysis",
    "📋 History",
    "🧠 Knowledge Base",
])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Upload & Analyse
# ══════════════════════════════════════════════════════════════════════════════

with tab1:
    st.markdown("## 🔬 Medical Report Analyser")
    st.markdown("Upload a medical report (PDF, TXT, or Markdown) for AI-powered analysis.")
    st.divider()

    # ── Upload form ──────────────────────────────────────────────────────────
    col_left, col_right = st.columns([3, 2])

    with col_left:
        uploaded_file = st.file_uploader(
            "📄 Upload Medical Report",
            type=["pdf", "txt", "md"],
            help="Supported formats: PDF, TXT, Markdown",
        )

    with col_right:
        patient_name = st.text_input("👤 Patient Name", placeholder="e.g. John Doe")
        report_date  = st.date_input("📅 Report Date", value=datetime.today())

    run_btn = st.button(
        "🚀 Run Full Analysis",
        type="primary",
        disabled=(uploaded_file is None or not ollama_ok),
        use_container_width=True,
    )

    if uploaded_file is None:
        st.info("👆 Upload a medical report to begin analysis.")

    # ── Run analysis ─────────────────────────────────────────────────────────
    if run_btn and uploaded_file:
        from utils import extract_text_from_uploaded_file
        from graph import run_analysis

        # Extract text
        with st.spinner("📖 Extracting text from document..."):
            uploaded_file.seek(0)
            report_text = extract_text_from_uploaded_file(uploaded_file)

        if not report_text.strip():
            st.error("❌ Could not extract text from the uploaded file. Please check the file.")
            st.stop()

        # Show progress
        progress_placeholder = st.empty()
        status_cols = st.columns(6)
        step_labels = [
            "Index", "Classify", "Analyse",
            "Abnormals", "Recommendations", "Summary"
        ]

        def update_steps(current: int):
            with progress_placeholder.container():
                cols = st.columns(6)
                for i, (col, label) in enumerate(zip(cols, step_labels)):
                    if i < current:
                        col.markdown(f"<div style='text-align:center;color:#21c45d'>✅<br><small>{label}</small></div>", unsafe_allow_html=True)
                    elif i == current:
                        col.markdown(f"<div style='text-align:center;color:#5bc8fa'>⏳<br><small><b>{label}</b></small></div>", unsafe_allow_html=True)
                    else:
                        col.markdown(f"<div style='text-align:center;color:#4a6a80'>○<br><small>{label}</small></div>", unsafe_allow_html=True)

        update_steps(0)
        with st.spinner("🧠 Running AI analysis pipeline (this may take 1–3 minutes)..."):
            try:
                # We monkey-patch a bit — for simplicity just run the full pipeline
                result = run_analysis(
                    report_text  = report_text,
                    patient_name = patient_name or "Unknown",
                    report_date  = str(report_date),
                    model        = model_choice,
                )
                update_steps(6)
            except Exception as e:
                st.error(f"❌ Analysis failed: {e}")
                st.stop()

        st.success("✅ Analysis complete!")

        # Save to history
        history_entry = {
            "timestamp"      : datetime.now().isoformat(),
            "patient_name"   : patient_name or "Unknown",
            "report_date"    : str(report_date),
            "filename"       : uploaded_file.name,
            "report_type"    : result.get("report_type", "Unknown"),
            "total_params"   : len(result.get("abnormals", [])),
            "abnormal_count" : len([a for a in result.get("abnormals", []) if a.get("severity") != "normal"]),
            "critical_count" : len([a for a in result.get("abnormals", []) if a.get("severity") == "critical"]),
            "summary"        : result.get("summary", ""),
            "abnormals"      : result.get("abnormals", []),
            "recommendations": result.get("recommendations", []),
            "analysis"       : result.get("analysis", ""),
        }
        save_history(history_entry)

        # ── Results ──────────────────────────────────────────────────────────
        st.divider()
        st.markdown(f"### 📊 Results — {result.get('report_type', 'Medical Report')}")
        st.markdown(f"*Patient: **{patient_name or 'Unknown'}** | Date: **{report_date}***")

        # Metric cards
        c1, c2, c3, c4 = st.columns(4)
        total   = len(result.get("abnormals", []))
        abnorm  = len([a for a in result.get("abnormals", []) if a.get("severity") != "normal"])
        crit    = len([a for a in result.get("abnormals", []) if a.get("severity") == "critical"])
        recc    = len(result.get("recommendations", []))

        for col, val, label, color in [
            (c1, total,  "Parameters",     "#5bc8fa"),
            (c2, abnorm, "Abnormal",        "#ffa500"),
            (c3, crit,   "Critical",        "#ff4b4b"),
            (c4, recc,   "Recommendations", "#21c45d"),
        ]:
            col.markdown(f"""
<div class="metric-card">
  <div class="value" style="color:{color}">{val}</div>
  <div class="label">{label}</div>
</div>""", unsafe_allow_html=True)

        st.divider()

        # Sub-tabs for results
        res_tab1, res_tab2, res_tab3, res_tab4 = st.tabs([
            "📝 Summary", "⚠️ Abnormal Values", "💊 Recommendations", "🔍 Raw JSON"
        ])

        # ── Summary ──────────────────────────────────────────────────────────
        with res_tab1:
            st.markdown("### Patient Summary")
            summary_text = result.get("summary", "No summary generated.")
            st.markdown(
                f'<div class="summary-box">{summary_text}</div>',
                unsafe_allow_html=True,
            )

            if result.get("analysis"):
                with st.expander("📋 Detailed Clinical Analysis"):
                    st.markdown(result["analysis"])

        # ── Abnormal Values ───────────────────────────────────────────────────
        with res_tab2:
            st.markdown("### Parameter Analysis")
            abnormals = result.get("abnormals", [])

            if not abnormals:
                st.info("No measurable parameters extracted.")
            else:
                # Filter controls
                filter_col1, filter_col2 = st.columns(2)
                with filter_col1:
                    show_sev = st.multiselect(
                        "Filter by Severity",
                        ["critical", "warning", "normal"],
                        default=["critical", "warning", "normal"],
                    )
                with filter_col2:
                    search_param = st.text_input("🔎 Search parameter", "")

                filtered = [
                    a for a in abnormals
                    if a.get("severity", "normal") in show_sev
                    and (not search_param or search_param.lower() in a.get("parameter", "").lower())
                ]

                for item in filtered:
                    sev   = item.get("severity", "normal")
                    badge = f'<span class="badge-{sev}">{sev.upper()}</span>'
                    st.markdown(f"""
<div class="param-row {sev}">
  <div style="display:flex; justify-content:space-between; align-items:center;">
    <b style="font-size:1.05rem;color:#e0f0ff">{item.get('parameter','—')}</b>
    {badge}
  </div>
  <div style="color:#9ec8e8; margin-top:6px; font-size:0.9rem">
    <b>Value:</b> {item.get('value','—')} {item.get('unit','')} &nbsp;|&nbsp;
    <b>Reference:</b> {item.get('reference_range','—')}
  </div>
  <div style="color:#cce4f7; margin-top:4px; font-size:0.88rem">{item.get('explanation','')}</div>
</div>""", unsafe_allow_html=True)

                # Mini chart
                if filtered:
                    sev_counts = {"critical": 0, "warning": 0, "normal": 0}
                    for a in filtered:
                        sev_counts[a.get("severity", "normal")] += 1
                    fig = go.Figure(go.Bar(
                        x=list(sev_counts.keys()),
                        y=list(sev_counts.values()),
                        marker_color=["#ff4b4b", "#ffa500", "#21c45d"],
                    ))
                    fig.update_layout(
                        title="Parameter Severity Distribution",
                        paper_bgcolor="#071826",
                        plot_bgcolor="#071826",
                        font_color="#9ec8e8",
                        height=250,
                        margin=dict(t=40, b=30, l=30, r=10),
                    )
                    st.plotly_chart(fig, use_container_width=True)

        # ── Recommendations ───────────────────────────────────────────────────
        with res_tab3:
            st.markdown("### Health Recommendations")
            recommendations = result.get("recommendations", [])

            if not recommendations:
                st.info("No recommendations generated.")
            else:
                # Sort by priority
                priority_order = {"high": 0, "medium": 1, "low": 2}
                recommendations_sorted = sorted(
                    recommendations,
                    key=lambda r: priority_order.get(r.get("priority", "low"), 2),
                )

                for rec in recommendations_sorted:
                    pri   = rec.get("priority", "low")
                    badge = f'<span class="priority-{pri}">{pri.upper()}</span>'
                    st.markdown(f"""
<div class="rec-card">
  <div style="display:flex; justify-content:space-between; align-items:flex-start;">
    <b style="color:#e0f0ff; font-size:1rem">{rec.get('title','Recommendation')}</b>
    {badge}
  </div>
  <p style="color:#9ec8e8; margin-top:6px; font-size:0.9rem">{rec.get('detail','')}</p>
</div>""", unsafe_allow_html=True)

        # ── Raw JSON ──────────────────────────────────────────────────────────
        with res_tab4:
            st.markdown("### Raw Analysis Data")
            st.json({
                "report_type"    : result.get("report_type"),
                "sections"       : result.get("sections"),
                "report_chunks"  : result.get("report_chunks"),
                "abnormals"      : result.get("abnormals"),
                "recommendations": result.get("recommendations"),
                "error"          : result.get("error"),
            })


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Trend Analysis
# ══════════════════════════════════════════════════════════════════════════════

with tab2:
    st.markdown("## 📈 Trend Analysis")
    st.markdown("Visualise abnormal findings over time across all analysed reports.")
    st.divider()

    history = load_history()

    if not history:
        st.info("No history yet. Analyse some reports first.")
    else:
        df = pd.DataFrame([
            {
                "Date"          : h.get("report_date", h.get("timestamp", "")[:10]),
                "Patient"       : h.get("patient_name", "Unknown"),
                "Report Type"   : h.get("report_type", "Unknown"),
                "Total Params"  : h.get("total_params", 0),
                "Abnormal Count": h.get("abnormal_count", 0),
                "Critical Count": h.get("critical_count", 0),
                "Filename"      : h.get("filename", ""),
            }
            for h in history
        ])

        # Filter by patient
        patients = ["All"] + sorted(df["Patient"].unique().tolist())
        sel_patient = st.selectbox("Filter by Patient", patients)
        if sel_patient != "All":
            df = df[df["Patient"] == sel_patient]

        # ── Chart 1: Abnormal count over time ────────────────────────────────
        fig1 = go.Figure()
        fig1.add_trace(go.Scatter(
            x=df["Date"], y=df["Abnormal Count"],
            mode="lines+markers", name="Abnormal",
            line=dict(color="#ffa500", width=2),
            marker=dict(size=8),
        ))
        fig1.add_trace(go.Scatter(
            x=df["Date"], y=df["Critical Count"],
            mode="lines+markers", name="Critical",
            line=dict(color="#ff4b4b", width=2, dash="dot"),
            marker=dict(size=8),
        ))
        fig1.add_trace(go.Bar(
            x=df["Date"], y=df["Total Params"],
            name="Total Params", opacity=0.3,
            marker_color="#5bc8fa",
        ))
        fig1.update_layout(
            title="Abnormal Parameters Over Time",
            xaxis_title="Report Date",
            yaxis_title="Count",
            paper_bgcolor="#071826",
            plot_bgcolor="#071826",
            font_color="#9ec8e8",
            legend=dict(bgcolor="#0d1f33"),
            height=380,
        )
        st.plotly_chart(fig1, use_container_width=True)

        # ── Chart 2: Report type distribution ────────────────────────────────
        col_a, col_b = st.columns(2)
        with col_a:
            type_counts = df["Report Type"].value_counts().reset_index()
            type_counts.columns = ["Report Type", "Count"]
            fig2 = px.pie(
                type_counts, names="Report Type", values="Count",
                title="Report Type Distribution",
                color_discrete_sequence=px.colors.sequential.Blues_r,
            )
            fig2.update_layout(
                paper_bgcolor="#071826", font_color="#9ec8e8", height=300,
            )
            st.plotly_chart(fig2, use_container_width=True)

        with col_b:
            fig3 = px.bar(
                df, x="Date", y=["Abnormal Count", "Critical Count"],
                title="Abnormals per Report",
                barmode="group",
                color_discrete_map={"Abnormal Count": "#ffa500", "Critical Count": "#ff4b4b"},
            )
            fig3.update_layout(
                paper_bgcolor="#071826", plot_bgcolor="#071826",
                font_color="#9ec8e8", height=300, legend_title="",
            )
            st.plotly_chart(fig3, use_container_width=True)

        # Summary table
        st.markdown("### 📊 Summary Table")
        st.dataframe(
            df[["Date", "Patient", "Report Type", "Total Params", "Abnormal Count", "Critical Count"]],
            use_container_width=True,
            hide_index=True,
        )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — History
# ══════════════════════════════════════════════════════════════════════════════

with tab3:
    st.markdown("## 📋 Report History")
    st.divider()

    history = load_history()

    if not history:
        st.info("No report history found. Analyse your first report to get started.")
    else:
        st.markdown(f"**{len(history)} reports** in history")

        # Sort newest first
        history_sorted = sorted(
            history,
            key=lambda h: h.get("timestamp", ""),
            reverse=True,
        )

        for i, h in enumerate(history_sorted):
            ts    = h.get("timestamp", "")[:10]
            pt    = h.get("patient_name", "Unknown")
            rt    = h.get("report_type", "Unknown")
            fn    = h.get("filename", "—")
            abn   = h.get("abnormal_count", 0)
            crit  = h.get("critical_count", 0)

            with st.expander(f"🗂  {ts} | {pt} | {rt}  —  {fn}"):
                c1, c2, c3 = st.columns(3)
                c1.metric("Abnormal", abn)
                c2.metric("Critical", crit)
                c3.metric("Recs", len(h.get("recommendations", [])))

                inner_tab1, inner_tab2, inner_tab3 = st.tabs(["Summary", "Abnormals", "Recommendations"])

                with inner_tab1:
                    summary = h.get("summary", "No summary.")
                    st.markdown(f'<div class="summary-box" style="font-size:0.9rem">{summary}</div>', unsafe_allow_html=True)

                with inner_tab2:
                    for item in h.get("abnormals", []):
                        sev = item.get("severity", "normal")
                        badge = f'<span class="badge-{sev}">{sev.upper()}</span>'
                        st.markdown(f"""
<div class="param-row {sev}" style="margin-bottom:0.4rem">
  <b style="color:#e0f0ff">{item.get('parameter','—')}</b> {badge}
  <span style="color:#9ec8e8;font-size:0.85rem">
    &nbsp;{item.get('value','—')} {item.get('unit','')} | ref: {item.get('reference_range','—')}
  </span>
</div>""", unsafe_allow_html=True)

                with inner_tab3:
                    for rec in h.get("recommendations", []):
                        pri   = rec.get("priority", "low")
                        badge = f'<span class="priority-{pri}">{pri.upper()}</span>'
                        st.markdown(f"""
<div class="rec-card" style="padding:0.7rem">
  <b style="color:#e0f0ff">{rec.get('title','')}</b> {badge}
  <p style="color:#9ec8e8;font-size:0.85rem;margin:4px 0 0">{rec.get('detail','')}</p>
</div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — Knowledge Base Manager
# ══════════════════════════════════════════════════════════════════════════════

with tab4:
    st.markdown("## 🧠 Medical Knowledge Base")
    st.markdown("Upload reference documents to improve analysis quality via RAG.")
    st.divider()

    from rag_engine import RAGRetriever
    from utils import extract_text_from_uploaded_file, compute_md5_bytes

    @st.cache_resource
    def get_kb_retriever():
        return RAGRetriever()

    retriever = get_kb_retriever()

    # ── Upload new documents ──────────────────────────────────────────────────
    st.markdown("### 📤 Add Documents to Knowledge Base")

    kb_col1, kb_col2 = st.columns([3, 1])
    with kb_col1:
        kb_files = st.file_uploader(
            "Upload medical reference documents",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
            key="kb_upload",
        )
    with kb_col2:
        kb_category = st.selectbox(
            "Category",
            ["guidelines", "reference_ranges", "pathology", "pharmacology", "general"],
        )

    if st.button("📥 Add to Knowledge Base", disabled=(not kb_files)):
        for kf in kb_files:
            kf.seek(0)
            raw_bytes = kf.read()
            md5 = compute_md5_bytes(raw_bytes)

            # Re-read as file-like for extraction
            import io
            kf_copy = io.BytesIO(raw_bytes)
            kf_copy.name = kf.name

            class FakeUploadedFile:
                def __init__(self, buf, name):
                    self._buf = buf
                    self.name = name
                def read(self): return self._buf.read()
                def seek(self, n): self._buf.seek(n)

            fake = FakeUploadedFile(kf_copy, kf.name)

            with st.spinner(f"Processing {kf.name}..."):
                try:
                    text   = extract_text_from_uploaded_file(fake)
                    result = retriever.add_to_kb(
                        text     = text,
                        filename = kf.name,
                        file_md5 = md5,
                        category = kb_category,
                    )
                    if result == -1:
                        st.warning(f"⏭️ {kf.name} — already in KB (duplicate).")
                    else:
                        st.success(f"✅ {kf.name} — added {result} chunks.")
                except Exception as e:
                    st.error(f"❌ {kf.name} — error: {e}")

    st.divider()

    # ── Current KB contents ───────────────────────────────────────────────────
    st.markdown("### 📚 Indexed Documents")

    stats    = retriever.kb_stats()
    manifest = stats.get("manifest", {})

    if not manifest:
        st.info("Knowledge base is empty. Upload reference documents above.")
    else:
        c1, c2 = st.columns(2)
        c1.metric("📄 Documents", stats["total_documents"])
        c2.metric("🧩 Total Chunks", stats["total_chunks"])

        for md5, info in manifest.items():
            with st.expander(f"📄 {info['filename']}  [{info['category']}]  — {info['chunks']} chunks"):
                st.caption(f"Added: {info.get('timestamp','')[:10]}  |  MD5: {md5[:12]}...")
                if st.button(f"🗑️ Remove '{info['filename']}'", key=f"rm_{md5}"):
                    if retriever.remove_from_kb(md5):
                        st.success(f"Removed '{info['filename']}'")
                        st.rerun()
                    else:
                        st.error("Removal failed.")

    st.divider()

    # ── Test retrieval ────────────────────────────────────────────────────────
    st.markdown("### 🔍 Test Retrieval")

    test_query = st.text_input(
        "Enter a test query",
        placeholder="e.g., normal range for hemoglobin in adults",
    )
    top_k_test = st.slider("Top-K results", 1, 5, 2)

    if st.button("🔎 Search KB", disabled=(not test_query or not retriever.kb_index.is_ready())):
        with st.spinner("Searching..."):
            results = retriever.kb_index.search(test_query, top_k=top_k_test)

        if not results:
            st.warning("No results above similarity threshold.")
        else:
            for i, r in enumerate(results, 1):
                src   = r["metadata"].get("source", "unknown")
                score = r["score"]
                st.markdown(f"""
<div class="param-row normal" style="margin-bottom:0.5rem">
  <b style="color:#21c45d">Result {i}</b>
  <span style="color:#9ec8e8; font-size:0.82rem">  Source: {src}  |  Score: {score:.4f}</span>
  <p style="color:#cce4f7; font-size:0.88rem; margin-top:6px">{r['text'][:400]}...</p>
</div>""", unsafe_allow_html=True)
