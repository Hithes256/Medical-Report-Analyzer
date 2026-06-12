# 🩺 Medical Report Analyser
### RAG-Powered Clinical Document Intelligence System

> Fully **local**, privacy-first AI medical report analysis.  
> No cloud APIs. No data leaves your machine.

---

## 🏗️ Architecture

```
Upload PDF/TXT/MD
     │
     ▼
[Node 0] index_report     ← chunk → embed → FAISS (in-memory)
     │
     ▼
[Node 1] classify_report  ← LLM identifies report type & sections
     │
     ▼
[Node 2] analyse_content  ← RAG (report + KB) → detailed clinical analysis
     │
     ▼
[Node 3] detect_abnormals ← Extract all parameters → severity classification
     │
     ▼
[Node 4] generate_recs    ← Actionable health recommendations
     │
     ▼
[Node 5] summarise_report ← Plain-language patient summary
```

---

## 📋 Prerequisites

| Requirement | Version |
|---|---|
| Python | 3.10+ |
| Ollama | Latest |
| RAM | 8 GB minimum (16 GB recommended) |
| Disk | 5–10 GB free (for LLM model) |

---

## 🚀 Setup Instructions (Step by Step)

### Step 1 — Install Ollama

**macOS / Linux:**
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

**Windows:**
Download the installer from [https://ollama.com/download](https://ollama.com/download)

---

### Step 2 — Start Ollama & Pull a Model

```bash
# Start the Ollama server (keep this running in a terminal)
ollama serve

# In a NEW terminal — pull the default model (≈2 GB)
ollama pull llama3.2

# Optional: pull mistral for a different model
ollama pull mistral
```

**Verify it's working:**
```bash
ollama list        # should show llama3.2 in the list
```

---

### Step 3 — Clone / Download the Project

```bash
# If you have it as a zip, just unzip to a folder named medical_analyzer
# OR if you have git:
git clone <your-repo-url> medical_analyzer
cd medical_analyzer
```

---

### Step 4 — Create a Python Virtual Environment

```bash
# Create virtual environment
python3 -m venv venv

# Activate it
# macOS / Linux:
source venv/bin/activate

# Windows (CMD):
venv\Scripts\activate.bat

# Windows (PowerShell):
venv\Scripts\Activate.ps1
```

---

### Step 5 — Install Python Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

This installs:
- `streamlit` — UI
- `langgraph`, `langchain-core` — pipeline
- `sentence-transformers` — local embeddings
- `faiss-cpu` — vector search
- `pdfplumber`, `pypdf` — PDF reading
- `plotly`, `pandas` — charts

> **First run note:** `sentence-transformers` will download the `all-MiniLM-L6-v2` model (~90 MB) automatically on first use.

---

### Step 6 — (Optional) Seed the Knowledge Base

Put any medical reference PDFs in the `data/` folder, then run:

```bash
python build_kb.py add data/ --category reference

# List what was indexed
python build_kb.py list
```

Good free sources for medical reference PDFs:
- WHO clinical guidelines
- NIH lab reference sheets
- CDC diagnostic guidelines

---

### Step 7 — Run the App

```bash
# Make sure your virtual env is activated AND Ollama is running
streamlit run app.py
```

Open your browser to: **http://localhost:8501**

---

## 📁 Project Structure

```
medical_analyzer/
│
├── app.py                  # Streamlit UI (4 tabs)
├── graph.py                # LangGraph 6-node pipeline
├── rag_engine.py           # FAISS + embeddings + retrieval
├── utils.py                # Text extraction + helpers
├── build_kb.py             # CLI for KB management
├── requirements.txt
│
├── data/                   # Put your KB reference PDFs here
│
├── medical_kb.faiss        # ← auto-created when you add KB docs
├── medical_kb_meta.pkl     # ← auto-created
├── medical_kb_manifest.json# ← auto-created
└── report_history.json     # ← auto-created after first analysis
```

---

## 🖥️ Using the App

### Tab 1 — Upload & Analyse
1. Upload a medical report (PDF, TXT, or Markdown)
2. Enter the patient name and report date
3. Select your LLM model from the sidebar
4. Click **"Run Full Analysis"**
5. View: Summary, Abnormal Values, Recommendations, Raw JSON

### Tab 2 — Trend Analysis
- View charts of abnormal findings over time
- Filter by patient name
- See severity trends across multiple reports

### Tab 3 — History
- Browse all previously analysed reports
- Expand any entry to see its full results

### Tab 4 — Knowledge Base
- Upload reference PDFs to improve RAG accuracy
- Test retrieval queries
- Remove documents

---

## 🔧 CLI Knowledge Base Commands

```bash
# Add a file
python build_kb.py add path/to/guide.pdf --category guidelines

# Add all PDFs in a directory
python build_kb.py add data/ --category reference

# List all indexed documents
python build_kb.py list

# Test a retrieval query
python build_kb.py query "normal hemoglobin range adult male"

# Remove a document (use first 8+ chars of MD5 from list)
python build_kb.py remove a1b2c3d4

# Print full stats JSON
python build_kb.py stats
```

---

## ⚡ Performance Tips

| Setting | Value | File |
|---|---|---|
| Chunk size | 500 chars | `rag_engine.py` |
| Overlap | 100 chars | `rag_engine.py` |
| Embed batch size | 64 | `rag_engine.py` |
| Report FAISS top-k | 4 | `graph.py` |
| KB FAISS top-k | 2 | `graph.py` |
| Similarity threshold | 0.1 | `rag_engine.py` |
| LLM temperature | 0.1 | `graph.py` |
| LLM max tokens | 2048 | `graph.py` |

---

## 🐛 Troubleshooting

### "Cannot connect to Ollama"
```bash
# Make sure Ollama is running:
ollama serve

# Verify the model is downloaded:
ollama list
# should show: llama3.2:latest

# Test manually:
curl http://localhost:11434/api/tags
```

### "ModuleNotFoundError"
```bash
# Activate your virtual environment first:
source venv/bin/activate   # macOS/Linux
# Then re-install:
pip install -r requirements.txt
```

### Analysis takes very long (>5 min)
- This is normal for the first run (model cold start)
- Subsequent runs are faster
- Consider using `mistral` which may be faster on some hardware
- Make sure you have at least 8 GB RAM free

### PDF extraction returns empty text
- Try converting the PDF to TXT first
- Some scanned PDFs need OCR (beyond scope — use `tesseract` pre-processing)
- TXT and Markdown files always work reliably

---

## 🔐 Privacy & Security

- ✅ 100% local processing
- ✅ No internet connection required after setup
- ✅ No API keys needed
- ✅ All data stored locally in JSON/FAISS files
- ✅ LLM runs entirely on your machine via Ollama

---

## 📄 Supported File Formats

| Format | Extension | Notes |
|---|---|---|
| PDF | `.pdf` | pdfplumber primary, pypdf fallback |
| Plain Text | `.txt` | Full support |
| Markdown | `.md`, `.markdown` | Full support |

---

## 🧬 Supported Report Types (Auto-Detected)

- Complete Blood Count (CBC)
- Lipid Panel / Cholesterol
- Liver Function Tests (LFT)
- Thyroid Function Tests (TFT)
- Urine Analysis
- Comprehensive Metabolic Panel
- Kidney Function Tests
- Radiology Reports
- Discharge Summaries
- General Lab Reports

---

*Built with ❤️ using LangGraph · FAISS · Ollama · Streamlit*
