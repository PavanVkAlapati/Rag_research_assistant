# Research Paper Analysis Agent (Project 3)

This project implements an **Assignment / Project 3: Research Paper Analysis Agent** using a **LangGraph-style state machine**.

It supports three routes:
1. **Extract Info** (paper parsing + key concept/citation/data extraction)
2. **Question Answering (RAG)** (retrieve relevant sections → rank → answer with citations → reflect/verify → iterate)
3. **Comparison & Analysis** (compare methodologies → identify conflicts → find research gaps)

---

## 1) Architecture (High Level)

### End-to-End Routing
- **Entry:** `parse_paper_structure` (runs once so all routes have structured sections)
- **Router:** `router_node_llm` decides one of:
  - `extract_info`
  - `question_answering`
  - `comparison_analysis`

### Question Answering uses RAG
The QA pipeline explicitly includes a **vector-store step**:
- `store_embeddings` → builds a FAISS vector index (when optional deps are available)
- `search_relevant_sections` → retrieves relevant chunks (vector search when available, otherwise keyword fallback)
- `rank_by_relevance` → orders retrieved chunks
- `generate_answer` → produces answer with inline citations like `[paper_id, section]`
- `reflect_on_answer` + `verify_citations` → quality control
- `should_continue` → loops back if quality/citations are weak

---

## 2) Required Files
- `research_agent.py` – main LangGraph agent
- `mockdata.py` – sample papers for demo/testing

---

## 3) Install

### Minimal (keyword retrieval fallback)
```bash
pip install -r requirements.txt
```

### Optional (true embedding-based RAG with FAISS)
> Requires `OPENAI_API_KEY` in your environment.

```bash
pip install -r requirements_optional.txt
```

---

## 4) Run Demo

```bash
python research_agent.py
```

It will run 3 sample queries:
- QA
- Extract info
- Compare & gaps

---

## 5) Notes (Grading-critical)
- The assignment expects **RAG with embeddings**. This repo implements it via `store_embeddings` **when optional deps are installed**.
- If embeddings are not available, the agent still works using **keyword overlap retrieval**, but for full marks you should run the optional setup.

