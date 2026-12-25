# LangGraph Projects

A collection of hands-on **LangGraph** workflows, notebooks, and a full-featured **Agentic Chatbot** built progressively with memory persistence, SQLite checkpointing, tool calling, PDF RAG (FAISS), and Human-in-the-Loop (HITL) approvals.

---

## Repository Structure

```text
LangGraph-Code/
├── 1_Temperature_Conversion_workflow.ipynb
├── 2_Simple_QA_LLM_Workflow.ipynb
├── 3_Prompt_Chaining_Workflow.ipynb
├── 4_Employee_analytics_Workflow.ipynb
├── 5_Essay_workflow.ipynb
├── 6_Content_Moderation_Workflow.ipynb
├── 7_Review_workflow.ipynb
├── 8_Iterative_Workflows.ipynb
├── 9_Persistence.ipynb
├── 10_HITL.ipynb
├── 11_subgraphs.ipynb
├── 12_subgraph_shared.ipynb
├── 13_guardrails_crash_course.ipynb
├── 14_Football_match_statistics.ipynb
├── AI_Agent_Evaluation.ipynb
├── llm_gateway.ipynb
├── requirements.txt
└── Agentic-Chatbot-using-LangGraph/
    ├── agentic_chatbot_backend.py        # In-memory chatbot (MemorySaver)
    ├── agentic_chatbot_db_backend.py     # SQLite-backed chatbot (SqliteSaver)
    ├── agentic_chatbot_tool_backend.py   # Chatbot with web, math, stock & weather tools
    ├── agentic_chatbot_rag_backend.py    # Chatbot with tools + PDF RAG (FAISS)
    ├── agentic_chatbot_hitl_backend.py   # Full backend: tools + RAG + HITL interrupt
    ├── app_simple.py                     # Basic streaming Streamlit UI
    ├── non_stream.py                     # Non-streaming Streamlit UI variant
    ├── app_thread.py                     # Multi-thread Streamlit UI with sidebar
    ├── app_db.py                         # Streamlit UI with SQLite persistence
    ├── app_tool.py                       # Streamlit UI with tool execution status
    ├── app_rag.py                        # Streamlit UI with PDF upload & RAG
    ├── app_hitl.py                       # Streamlit UI with HITL approve/reject controls
    ├── chatbot_without_hitl.py           # CLI chatbot with tools & RAG (no HITL)
    ├── chatbot_with_hitl.py              # CLI chatbot with tools, RAG & HITL approval
    ├── test.py                           # Quick CLI streaming smoke test
    ├── requirements.txt
    ├── README.md
    └── notebooks/
        ├── Chatbot_workflow.ipynb        # Chatbot graph prototyping
        ├── tools_demo.ipynb              # Tool-calling demo notebook
        ├── rag_demo.ipynb                # PDF RAG with FAISS demo notebook
        ├── HITL_demo.ipynb               # Human-in-the-Loop demo notebook
        ├── my_paper.pdf                  # Sample PDF for RAG demos
        └── requirements.txt
```

---

## Core LangGraph Notebooks

The root-level notebooks cover LangGraph concepts from fundamentals to production patterns:

| Notebook | Topic |
| --- | --- |
| `1_Temperature_Conversion_workflow.ipynb` | Basic `StateGraph` with deterministic state transitions |
| `2_Simple_QA_LLM_Workflow.ipynb` | Single-node LLM Q&A workflow using `ChatGroq` |
| `3_Prompt_Chaining_Workflow.ipynb` | Sequential multi-step prompt chaining |
| `4_Employee_analytics_Workflow.ipynb` | Structured state analytics without LLM calls |
| `5_Essay_workflow.ipynb` | Parallel / multi-criteria essay evaluation workflow |
| `6_Content_Moderation_Workflow.ipynb` | Conditional routing for content moderation |
| `7_Review_workflow.ipynb` | LLM-powered review classification & conditional branching |
| `8_Iterative_Workflows.ipynb` | Iterative refinement loops with feedback and exit conditions |
| `9_Persistence.ipynb` | Checkpointing, thread state, and time-travel debugging |
| `10_HITL.ipynb` | Human-in-the-Loop interrupts and resuming graph execution |
| `11_subgraphs.ipynb` | Composing modular subgraphs with separate state schemas |
| `12_subgraph_shared.ipynb` | Composing subgraphs with a shared parent state |
| `13_guardrails_crash_course.ipynb` | Input/output guardrails (including secret/PII detection) |
| `14_Football_match_statistics.ipynb` | LLM workflow for football match statistics analysis |
| `AI_Agent_Evaluation.ipynb` | Evaluating agents across correctness, tool selection, trajectory, latency, and safety |
| `llm_gateway.ipynb` | Building a multi-provider LLM gateway with LiteLLM |

---

## Agentic Chatbot (`Agentic-Chatbot-using-LangGraph/`)

An end-to-end chatbot project built in incremental stages, moving from a minimal graph to a tool-calling RAG assistant with Human-in-the-Loop controls:

1. **Simple & Streaming (`agentic_chatbot_backend.py`, `app_simple.py`, `non_stream.py`, `test.py`)**: Basic LangGraph chat loop with `MemorySaver` and streaming vs. non-streaming Streamlit UIs.
2. **Multi-Thread Conversations (`app_thread.py`)**: Sidebar thread switcher to start new chats and revisit previous conversations.
3. **Persistent Memory (`agentic_chatbot_db_backend.py`, `app_db.py`)**: Replaces in-memory checkpoints with `SqliteSaver` (`chatbot.db`, excluded from Git).
4. **Tool Calling (`agentic_chatbot_tool_backend.py`, `app_tool.py`)**: Adds `ToolNode` with:
   - Web search (`TavilySearch`)
   - Calculator (`calculator`)
   - Real-time weather (`get_current_weather` via WeatherAPI)
   - Stock quote lookup (`get_stock_price` via Alpha Vantage)
5. **Document RAG (`agentic_chatbot_rag_backend.py`, `app_rag.py`)**: Adds PDF upload, chunking (`RecursiveCharacterTextSplitter`), local FAISS vector storage (`faiss_db/`, excluded from Git), and a `rag_tool` retriever. Uses `ChatGroq` (`qwen/qwen3.8-27b`) and `HuggingFaceEmbeddings` (`sentence-transformers/all-MiniLM-L6-v2`).
6. **Human-in-the-Loop (`agentic_chatbot_hitl_backend.py`, `app_hitl.py`, `chatbot_with_hitl.py`, `chatbot_without_hitl.py`)**: Adds a simulated `purchase_stock` tool that calls `interrupt(...)` to pause graph execution and wait for explicit user approval (`yes`/`no`) via Streamlit buttons or CLI input, resuming with `Command(resume=decision)`. Uses `ChatGroq` (`qwen/qwen3.8-27b`) and a shared `extract_text()` helper to normalize model outputs to plain text.

> Note: `agentic_chatbot_rag_backend.py` uses `HuggingFaceEmbeddings`, while `agentic_chatbot_hitl_backend.py`, `chatbot_with_hitl.py`, and `chatbot_without_hitl.py` use `GoogleGenerativeAIEmbeddings`. Keep separate vector indexes or align the embedding model if sharing `faiss_db/`.

---

## Setup & Installation

### 1. Create a virtual environment and install dependencies

For the root notebooks:

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

For the Agentic Chatbot apps:

```bash
cd Agentic-Chatbot-using-LangGraph
pip install -r requirements.txt
```

### 2. Configure environment variables

Create a `.env` file in the directory where you run the notebook or app (never commit `.env`):

```env
GROQ_API_KEY=your_groq_api_key
GOOGLE_API_KEY=your_google_api_key
TAVILY_API_KEY=your_tavily_api_key
WEATHERAPI_KEY=your_weatherapi_key
```

---

## Running the Chatbot

From inside `Agentic-Chatbot-using-LangGraph/`:

```bash
# Streamlit UIs
streamlit run app_simple.py
streamlit run app_thread.py
streamlit run app_db.py
streamlit run app_tool.py
streamlit run app_rag.py
streamlit run app_hitl.py

# CLI versions
python chatbot_without_hitl.py
python chatbot_with_hitl.py
```

---

## Ignored / Local Files

The root `.gitignore` excludes sensitive and generated artifacts across the entire repository, including:

- `.env` and secret/credential files
- Virtual environments (`langgraph/`, `langgraph1/`, `langgraph2/`, `.venv/`, `venv/`)
- Local SQLite databases (`*.db`, `*.db-shm`, `*.db-wal`)
- Generated FAISS vector stores (`faiss_db/`, `faiss_index/`, `*.faiss`, `*.pkl`)
- Python caches (`__pycache__/`, `*.pyc`) and Jupyter checkpoints (`.ipynb_checkpoints/`)
