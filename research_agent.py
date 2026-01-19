from __future__ import annotations

import asyncio
import re
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, END


# ----------------------------
# Routing tokens (must match graph)
# ----------------------------
QueryType = Literal["extract_info", "question_answering", "comparison_analysis"]


# ----------------------------
# State
# ----------------------------
class ResearchState(BaseModel):
    model_config = {"arbitrary_types_allowed": True}

    # inputs
    query: str = ""
    papers: List[Dict[str, Any]] = Field(default_factory=list)

    # router decision
    route: Optional[QueryType] = None

    # parsed structure
    paper_sections: Dict[str, Dict[str, str]] = Field(default_factory=dict)

    # extract info artifacts
    key_concepts: Dict[str, Any] = Field(default_factory=dict)
    extracted_data: Dict[str, Any] = Field(default_factory=dict)
    citations: Dict[str, List[str]] = Field(default_factory=dict)

    # QA artifacts
    search_results: List[Dict[str, Any]] = Field(default_factory=list)
    answer: str = ""
    reflection: str = ""
    citations_ok: bool = False
    # optional vector store for RAG (built once per run)
    vectorstore: Any = None
    embeddings_ready: bool = False


    # comparison & analysis artifacts
    comparison_matrix: Dict[str, Any] = Field(default_factory=dict)
    conflicts: List[str] = Field(default_factory=list)
    research_gaps: List[str] = Field(default_factory=list)

    # loop control
    iteration_count: int = 0
    max_iterations: int = 3
    should_continue: bool = False


# ----------------------------
# Optional LLM adapter (Chat model)
# ----------------------------
class LLMAdapter:
    def __init__(self, kind: Literal["none", "openai"] = "none", **kwargs):
        self.kind = kind
        self.kwargs = kwargs
        self._llm = None

        if kind == "openai":
            # Correct chat model class
            from langchain_openai import ChatOpenAI
            self._llm = ChatOpenAI(**kwargs)

    async def acomplete(self, system: str, user: str) -> str:
        if self.kind != "openai":
            return ""

        from langchain_core.messages import SystemMessage, HumanMessage
        resp = await self._llm.ainvoke(
            [SystemMessage(content=system), HumanMessage(content=user)]
        )
        return resp.content or ""


# ----------------------------
# Helpers
# ----------------------------
SECTION_HEADERS = [
    "abstract",
    "introduction",
    "methods",
    "methodology",
    "results",
    "discussion",
    "conclusion",
    "references",
    "bibliography",
]


def normalize(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def split_sections(text: str) -> Dict[str, str]:
    lines = text.splitlines()
    header_idxs: List[Tuple[int, str]] = []

    for i, line in enumerate(lines):
        h = line.strip().lower()
        if h in SECTION_HEADERS:
            header_idxs.append((i, h))

    if not header_idxs:
        return {"full_text": text.strip()}

    sections: Dict[str, str] = {}
    for idx, (line_no, header) in enumerate(header_idxs):
        start = line_no + 1
        end = header_idxs[idx + 1][0] if idx + 1 < len(header_idxs) else len(lines)
        sections[header] = "\n".join(lines[start:end]).strip()
    return sections


def extract_citations_from_references(text: str) -> List[str]:
    refs: List[str] = []
    for line in text.splitlines():
        l = line.strip()
        if not l:
            continue
        if re.search(r"\(\d{4}\)", l) or re.search(r"\b\d{4}\b", l):
            refs.append(l)

    out: List[str] = []
    seen = set()
    for r in refs:
        if r not in seen:
            out.append(r)
            seen.add(r)
    return out


def top_keywords(text: str, k: int = 10) -> List[str]:
    stop = {
        "the", "is", "in", "and", "to", "of", "a", "for", "on", "with",
        "as", "by", "an", "be", "this", "that", "are", "at", "from",
        "it", "or", "which", "we", "these", "can", "have", "not",
        "but", "our", "all", "their", "more", "such"
    }
    toks = re.findall(r"[a-zA-Z]{3,}", text.lower())
    freq: Dict[str, int] = {}
    for t in toks:
        if t in stop:
            continue
        freq[t] = freq.get(t, 0) + 1

    ranked = sorted(freq.items(), key=lambda x: x[1], reverse=True)
    return [w for w, _ in ranked[:k]]


def keyword_search(query: str, sections: Dict[str, Dict[str, str]], top_n: int = 6) -> List[Dict[str, Any]]:
    q_tokens = set(re.findall(r"[a-zA-Z]{3,}", query.lower()))
    results: List[Dict[str, Any]] = []

    for paper_id, sec_map in sections.items():
        for sec_name, sec_text in sec_map.items():
            t_tokens = re.findall(r"[a-zA-Z]{3,}", sec_text.lower())
            if not t_tokens:
                continue
            overlap = len(q_tokens.intersection(set(t_tokens)))
            score = overlap / (1 + 0.02 * len(t_tokens))
            if score > 0:
                results.append({
                    "paper_id": paper_id,
                    "section": sec_name,
                    "snippet": normalize(sec_text)[:300],
                    "score": float(score),
                })

    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_n]


def router_rule_based(query: str) -> QueryType:
    q = query.lower()
    if any(w in q for w in ["compare", "vs", "versus", "difference", "contrast"]):
        return "comparison_analysis"
    if any(w in q for w in ["gap", "gaps", "limitations", "future work", "what is missing", "open problem"]):
        return "comparison_analysis"
    if any(w in q for w in ["extract", "key concepts", "citations", "summary of paper", "methodology of"]):
        return "extract_info"
    return "question_answering"


# ----------------------------
# Nodes (match diagram)
# ----------------------------
async def router_node_llm(state: ResearchState, router_llm: LLMAdapter) -> ResearchState:
    """
    Router Node | LLM
    Output must be one of: extract_info, question_answering, comparison_analysis
    """
    if router_llm.kind == "openai":
        system = (
            "You are a router. Output ONLY one token: "
            "extract_info, question_answering, or comparison_analysis."
        )
        user = f"User query:\n{state.query}"
        raw = (await router_llm.acomplete(system, user)).strip().lower()

        if "extract_info" in raw:
            state.route = "extract_info"
        elif "comparison_analysis" in raw or "comparison" in raw:
            state.route = "comparison_analysis"
        elif "question_answering" in raw or "answer" in raw:
            state.route = "question_answering"
        else:
            state.route = router_rule_based(state.query)
    else:
        state.route = router_rule_based(state.query)

    return state


def parse_paper_structure(state: ResearchState) -> ResearchState:
    out: Dict[str, Dict[str, str]] = {}
    for paper in state.papers:
        # accept both "paper_id" and "id"
        paper_id = str(paper.get("paper_id") or paper.get("id") or paper.get("title") or f"paper_{len(out)+1}")
        out[paper_id] = split_sections(paper.get("text", ""))
    state.paper_sections = out
    return state


def extract_key_concepts(state: ResearchState) -> ResearchState:
    concepts: Dict[str, Any] = {}
    for p in state.papers:
        pid = str(p.get("paper_id") or p.get("id") or p.get("title"))
        sec = state.paper_sections.get(pid, {})
        blob = "\n".join(sec.values()) if sec else p.get("text", "")

        methods_text = sec.get("methodology") or sec.get("methods") or ""
        results_text = sec.get("results") or ""

        concepts[pid] = {
            "title": p.get("title", ""),
            "authors": p.get("authors", []),
            "year": p.get("year", None),
            "keywords": top_keywords(blob, k=12),
            "methods": top_keywords(methods_text, k=8),
            "results": top_keywords(results_text, k=8),
        }

    state.key_concepts = concepts
    return state


def extract_citations(state: ResearchState) -> ResearchState:
    cites: Dict[str, List[str]] = {}
    for p in state.papers:
        pid = str(p.get("paper_id") or p.get("id") or p.get("title"))
        sec = state.paper_sections.get(pid, {})
        ref_text = sec.get("references") or sec.get("bibliography") or ""
        cites[pid] = extract_citations_from_references(ref_text)

    state.citations = cites
    return state


def extract_data(state: ResearchState) -> ResearchState:
    state.extracted_data = {
        "papers": [
            {
                "paper_id": pid,
                "concepts": state.key_concepts.get(pid, {}),
                "citations": state.citations.get(pid, []),
            }
            for pid in state.paper_sections.keys()
        ]
    }
    return state



def store_embeddings(state: ResearchState) -> ResearchState:
    """
    Build a vector store for retrieval-augmented generation (RAG).

    Assignment-3 expects vector search with embeddings (e.g., OpenAIEmbeddings + FAISS).
    This node attempts to build a FAISS index when optional dependencies are installed
    and the LLM adapter is configured for OpenAI. If not available, it safely no-ops
    and the agent falls back to keyword search.
    """
    if state.embeddings_ready and state.vectorstore is not None:
        return state

    # Build documents from parsed sections
    docs = []
    for paper_id, sec_map in state.paper_sections.items():
        for sec_name, sec_text in sec_map.items():
            txt = (sec_text or "").strip()
            if not txt:
                continue
            docs.append({
                "paper_id": paper_id,
                "section": sec_name,
                "text": txt,
            })

    # Try FAISS + OpenAIEmbeddings (optional)
    try:
        from langchain_core.documents import Document
        from langchain_community.vectorstores import FAISS
        from langchain_openai import OpenAIEmbeddings

        lc_docs = [
            Document(
                page_content=d["text"],
                metadata={"paper_id": d["paper_id"], "section": d["section"]},
            )
            for d in docs
        ]

        # Requires OPENAI_API_KEY in env. If missing, this will raise and we fallback.
        embeddings = OpenAIEmbeddings()
        state.vectorstore = FAISS.from_documents(lc_docs, embeddings)
        state.embeddings_ready = True
        return state
    except Exception:
        # Fallback: keep embeddings_ready False; downstream will use keyword search
        state.vectorstore = None
        state.embeddings_ready = False
        return state

async def answering_llm(state: ResearchState, answer_llm: LLMAdapter) -> ResearchState:
    """
    Diagram: answering_llm
    """
    state.iteration_count += 1

    if answer_llm.kind == "openai":
        system = "Rewrite the question to be specific and searchable. Return ONLY the rewritten question."
        user = f"Question:\n{state.query}"
        rewritten = (await answer_llm.acomplete(system, user)).strip()
        if rewritten:
            state.query = rewritten

    return state


def search_relevant_sections(state: ResearchState) -> ResearchState:
    """Retrieve relevant sections for RAG.

    Tries vector search (embeddings + FAISS) if available, otherwise falls back to
    a simple keyword-overlap search.
    """
    if state.embeddings_ready and state.vectorstore is not None:
        try:
            hits = state.vectorstore.similarity_search_with_score(state.query, k=8)
            results: List[Dict[str, Any]] = []
            for doc, dist in hits:
                # Convert FAISS distance to a higher-is-better score.
                score = 1.0 / (1.0 + float(dist))
                md = getattr(doc, "metadata", {}) or {}
                paper_id = str(md.get("paper_id", "unknown"))
                section = str(md.get("section", "unknown"))
                snippet = normalize(getattr(doc, "page_content", ""))[:300]
                results.append({
                    "paper_id": paper_id,
                    "section": section,
                    "snippet": snippet,
                    "score": score,
                })
            results.sort(key=lambda x: x["score"], reverse=True)
            state.search_results = results
            return state
        except Exception:
            # If vector retrieval fails for any reason, fall back to keyword search
            pass

    state.search_results = keyword_search(state.query, state.paper_sections, top_n=8)
    return state

def rank_by_relevance(state: ResearchState) -> ResearchState:
    state.search_results.sort(key=lambda x: x["score"], reverse=True)
    return state


async def generate_answer(state: ResearchState, answer_llm: LLMAdapter) -> ResearchState:
    hits = state.search_results[:5]
    if not hits:
        state.answer = "I’m not sure. I couldn’t find relevant sections in the provided papers."
        return state

    context_lines = [f"- ({h['paper_id']} / {h['section']}) {h['snippet']}" for h in hits]

    if answer_llm.kind == "openai":
        system = (
            "Answer using ONLY the provided context. "
            "Cite inline like [paper_id, section]. If not supported, say you are unsure."
        )
        user = f"Question: {state.query}\n\nContext:\n" + "\n".join(context_lines)
        state.answer = (await answer_llm.acomplete(system, user)).strip()
        return state

    citations = ", ".join([f"[{h['paper_id']}, {h['section']}]" for h in hits[:3]])
    state.answer = "Answer (from retrieved sections):\n" + "\n".join(context_lines) + f"\n\nCitations: {citations}"
    return state


async def reflect_on_answer(state: ResearchState, answer_llm: LLMAdapter) -> ResearchState:
    if answer_llm.kind == "openai":
        system = "You are a strict reviewer. Identify missing points, weak logic, or missing citations. Keep it short."
        user = f"Question: {state.query}\n\nAnswer:\n{state.answer}"
        state.reflection = (await answer_llm.acomplete(system, user)).strip()
    else:
        if "couldn’t find relevant" in state.answer.lower():
            state.reflection = "Needs improvement: retrieval returned no strong evidence."
        else:
            state.reflection = "OK: answer is based on retrieved snippets."
    return state


def verify_citations(state: ResearchState) -> ResearchState:
    txt = state.answer
    has_inline = bool(re.search(r"\[[^\]]+,\s*[^\]]+\]", txt))
    has_block = "Citations:" in txt
    state.citations_ok = has_inline or has_block
    return state


def should_continue(state: ResearchState) -> str:
    """
    Diagram decision node:
    Yes -> answering_llm
    No  -> END
    """
    needs = False

    if not state.citations_ok:
        needs = True
    if "i’m not sure" in state.answer.lower() or "i'm not sure" in state.answer.lower():
        needs = True
    if "needs improvement" in state.reflection.lower():
        needs = True

    if needs and state.iteration_count < state.max_iterations:
        state.should_continue = True
        return "yes"

    state.should_continue = False
    return "no"


async def compare_methodologies(state: ResearchState, answer_llm: LLMAdapter) -> ResearchState:
    async def one(pid: str, p: Dict[str, Any]) -> Dict[str, Any]:
        sec = state.paper_sections.get(pid, {})
        methods = normalize(sec.get("methodology") or sec.get("methods") or "")[:500]
        results = normalize(sec.get("results") or "")[:400]
        base: Dict[str, Any] = {"paper_id": pid, "title": p.get("title", ""), "methods": methods, "results": results}

        if answer_llm.kind == "openai":
            system = "Summarize methodology + results in 4-6 bullet points."
            user = f"Title: {p.get('title','')}\n\nMethodology:\n{methods}\n\nResults:\n{results}"
            base["llm_summary"] = (await answer_llm.acomplete(system, user)).strip()

        return base

    tasks = []
    for p in state.papers:
        pid = str(p.get("paper_id") or p.get("id") or p.get("title"))
        tasks.append(one(pid, p))

    analyses = await asyncio.gather(*tasks)
    state.comparison_matrix = {"papers": analyses}
    return state


def identify_conflicts(state: ResearchState) -> ResearchState:
    conflicts: List[str] = []
    blob = " ".join(
        (a.get("methods", "") + " " + a.get("results", "")).lower()
        for a in state.comparison_matrix.get("papers", [])
    )
    if "replace recurrence" in blob and "recurrent" in blob:
        conflicts.append(
            "Conflict/theme: Some approaches replace recurrence with attention (Transformers), "
            "while others rely on recurrence and gating (LSTMs)."
        )
    state.conflicts = conflicts
    return state


def find_research_gaps(state: ResearchState) -> ResearchState:
    gaps: List[str] = []
    all_text = " ".join([p.get("text", "") for p in state.papers]).lower()

    if "attention" in all_text or "transformer" in all_text:
        gaps.append("Efficiency gap: standard attention has O(n^2) cost for long sequences; efficient attention is a major open area.")
        gaps.append("Interpretability gap: limited understanding of what attention heads encode in real deployments.")
    if "recurrent" in all_text or "lstm" in all_text:
        gaps.append("Parallelization gap: recurrent models are harder to parallelize than attention-only architectures.")
    if not gaps:
        gaps.append("Uncertain gaps: provided texts don’t explicitly discuss limitations/future work.")

    state.research_gaps = gaps
    return state


# ----------------------------
# Build graph (diagram-aligned + two LLMs)
# ----------------------------
def build_research_agent(
    router_llm: Optional[LLMAdapter] = None,
    answer_llm: Optional[LLMAdapter] = None,
):
    router_llm = router_llm or LLMAdapter("none")
    answer_llm = answer_llm or LLMAdapter("none")

    g = StateGraph(ResearchState)

    # wrappers with correct llm per node
    async def _router(state: ResearchState) -> ResearchState:
        return await router_node_llm(state, router_llm)

    async def _answering(state: ResearchState) -> ResearchState:
        return await answering_llm(state, answer_llm)

    async def _gen(state: ResearchState) -> ResearchState:
        return await generate_answer(state, answer_llm)

    async def _reflect(state: ResearchState) -> ResearchState:
        return await reflect_on_answer(state, answer_llm)

    async def _compare(state: ResearchState) -> ResearchState:
        return await compare_methodologies(state, answer_llm)

    # nodes
    g.add_node("router_node_llm", _router)

    # extract-info branch
    g.add_node("parse_paper_structure", parse_paper_structure)
    g.add_node("Extract_key_concepts", extract_key_concepts)
    g.add_node("extract_citations", extract_citations)
    g.add_node("extract_data", extract_data)

    # QA branch
    g.add_node("answering_llm", _answering)
    g.add_node("store_embeddings", store_embeddings)
    g.add_node("search_relevant_sections", search_relevant_sections)
    g.add_node("rank_by_relevance", rank_by_relevance)
    g.add_node("generate_answer", _gen)
    g.add_node("reflect_on_answer", _reflect)
    g.add_node("verify_citations", verify_citations)

    # comparison branch
    g.add_node("Compare_methodologies", _compare)
    g.add_node("identify_conflicts", identify_conflicts)
    g.add_node("find_research_gaps", find_research_gaps)

    # entry (pre-parse papers so all routes can use sections + RAG)
    g.set_entry_point("parse_paper_structure")
    g.add_edge("parse_paper_structure", "router_node_llm")

    def route_selector(state: ResearchState) -> QueryType:
        assert state.route is not None
        return state.route

    g.add_conditional_edges(
        "router_node_llm",
        route_selector,
        {
            "extract_info": "Extract_key_concepts",
            "question_answering": "answering_llm",
            "comparison_analysis": "Compare_methodologies",
        },
    )

    # extract-info chain
    g.add_edge("Extract_key_concepts", "extract_citations")
    g.add_edge("extract_citations", "extract_data")
    g.add_edge("extract_data", END)

    # QA chain + loop
    g.add_edge("answering_llm", "store_embeddings")
    g.add_edge("store_embeddings", "search_relevant_sections")
    g.add_edge("search_relevant_sections", "rank_by_relevance")
    g.add_edge("rank_by_relevance", "generate_answer")
    g.add_edge("generate_answer", "reflect_on_answer")
    g.add_edge("reflect_on_answer", "verify_citations")
    g.add_conditional_edges(
        "verify_citations",
        should_continue,
        {"yes": "answering_llm", "no": END},
    )

    # comparison chain
    g.add_edge("Compare_methodologies", "identify_conflicts")
    g.add_edge("identify_conflicts", "find_research_gaps")
    g.add_edge("find_research_gaps", END)

    return g.compile()


# ----------------------------
# Runner (two models)
# ----------------------------
async def run_agent(query: str, papers: List[Dict[str, Any]], use_openai: bool = False) -> ResearchState:
    if use_openai:
        router_llm = LLMAdapter("openai", model="gpt-4o-mini", temperature=0.0)  # lightweight router
        answer_llm = LLMAdapter("openai", model="gpt-4o", temperature=0.2)       # versatile answering
    else:
        router_llm = LLMAdapter("none")
        answer_llm = LLMAdapter("none")

    app = build_research_agent(router_llm=router_llm, answer_llm=answer_llm)
    init = ResearchState(query=query, papers=papers)
    out = await app.ainvoke(init)
    return out


if __name__ == "__main__":
    from mockdata import PAPERS

    async def demo():
        out = await run_agent("What does the LSTM do?", PAPERS, use_openai=False)
        print("Route:", out["route"])
        print("Iterations:", out["iteration_count"])
        print("\nAnswer:\n", out["answer"])
        print("\nReflection:\n", out["reflection"])


        out2 = await run_agent("Extract key concepts and citations", PAPERS, use_openai=False)
        print("\n---\nRoute:", out2["route"])
        print("Extracted:", out2["extracted_data"].keys())

        out3 = await run_agent("Compare Transformer vs LSTM and find gaps", PAPERS, use_openai=False)
        print("\n---\nRoute:", out3["route"])
        print("Conflicts:", out3["conflicts"])
        print("Gaps:", out3["research_gaps"])

    asyncio.run(demo())
