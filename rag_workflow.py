"""
Self-correcting RAG LangGraph workflow, with an input_guard node running
first: a dedicated prompt-injection classifier (ProtectAI) plus Llama Guard
(content safety) screen every query before it reaches the retriever.
"""
from typing import List, Optional
from typing_extensions import TypedDict
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langgraph.graph import END, StateGraph
from sentence_transformers import CrossEncoder
import warnings

from guardrails import check_input_safety, is_injection

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
MAX_RETRIES          = 3     # hard cap on retrieve→grade→transform loops
MAX_GENERATIONS      = 3     # hard cap on generate→grade→generate loops
RELEVANCE_THRESHOLD  = 0.3   # cross-encoder score below this → discard chunk
TOP_K_RETRIEVAL      = 6     # fetch more chunks; reranker will prune them down
TOP_K_AFTER_RANK     = 3     # keep only the top-N after reranking

# ─────────────────────────────────────────────
# 1. GRAPH STATE
# ─────────────────────────────────────────────
class GraphState(TypedDict):
    question:    str
    generation:  str
    documents:   List[Document]
    sources:     List[str]
    iterations:  int
    generations: int
    blocked:     bool
    block_reason: Optional[List[str]]


# ─────────────────────────────────────────────
# 2. MODELS & STORES
# ─────────────────────────────────────────────
llm     = ChatOllama(model="llama3", format="json", temperature=0)
llm_gen = ChatOllama(model="llama3", temperature=0.2)

embeddings  = OllamaEmbeddings(model="nomic-embed-text")
vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
retriever   = vectorstore.as_retriever(search_kwargs={"k": TOP_K_RETRIEVAL})

cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


# ─────────────────────────────────────────────
# 3. HELPER – build citation string
# ─────────────────────────────────────────────
def _extract_source(doc: Document) -> str:
    meta   = doc.metadata or {}
    source = meta.get("source", "unknown")
    page   = meta.get("page")
    return f"{source} (page {page + 1})" if page is not None else source


# ─────────────────────────────────────────────
# 4. NODE FUNCTIONS
# ─────────────────────────────────────────────

def input_guard(state: GraphState) -> GraphState:
    """First node in the graph. Screens the raw user query through two local
    layers before anything touches the retriever or an LLM: a dedicated
    prompt-injection classifier (ProtectAI), and Llama Guard for harmful
    content. This is the mitigation for OWASP LLM01 (Prompt Injection) —
    see docs/owasp_compliance.md."""
    print("---INPUT GUARDRAIL (injection classifier + Llama Guard)---")
    question = state["question"]
    result = check_input_safety(question)

    if result["flagged"]:
        print(f"  BLOCKED — layer: {result['layer']}")
        return {
            **state,
            "blocked": True,
            "block_reason": [result["layer"]] if result["layer"] else [],
            "generation": "This query was blocked by the input safety guardrail "
                           "(looked like a prompt injection, jailbreak, or unsafe request).",
            "sources": [],
            "documents": [],
        }

    print("  Passed guardrail check")
    return {**state, "blocked": False, "block_reason": None}


def retrieve(state: GraphState) -> GraphState:
    print("---RETRIEVAL---")
    question  = state["question"]
    raw_docs  = retriever.invoke(question)

    # Indirect injection: a PDF could contain hidden instructions. Every
    # retrieved chunk goes through the injection classifier before it can
    # reach an LLM prompt.
    clean_docs = [d for d in raw_docs if not is_injection(d.page_content)]
    if len(clean_docs) < len(raw_docs):
        print(f"  Dropped {len(raw_docs) - len(clean_docs)} chunk(s) flagged as injection")
    raw_docs = clean_docs

    if raw_docs:
        pairs  = [(question, d.page_content) for d in raw_docs]
        scores = cross_encoder.predict(pairs)
        ranked = sorted(zip(scores, raw_docs), key=lambda x: x[0], reverse=True)

        docs = [doc for score, doc in ranked if score >= RELEVANCE_THRESHOLD][:TOP_K_AFTER_RANK]

        if not docs:
            docs = [ranked[0][1]]

        print(f"  Retrieved {len(raw_docs)} chunks → {len(docs)} kept after reranking")
    else:
        docs = []

    return {
        **state,
        "documents": docs,
        "question":  question,
        "iterations": state.get("iterations", 0),
    }


def grade_documents(state: GraphState) -> GraphState:
    print("---CHECKING DOCUMENT RELEVANCE (LLM grader)---")
    question  = state["question"]
    documents = state["documents"]

    prompt = PromptTemplate(
        template="""You are a grader assessing relevance of a retrieved document to a user question.
Retrieved document:
{document}

User question: {question}

If the document contains keywords or concepts related to the question, grade it relevant.
Return JSON with a single key 'score' whose value is 'yes' or 'no'.""",
        input_variables=["question", "document"],
    )
    chain = prompt | llm | JsonOutputParser()

    filtered = []
    for doc in documents:
        try:
            result = chain.invoke({"question": question, "document": doc.page_content})
            grade  = str(result.get("score", "no"))
        except Exception:
            grade = "no"

        if grade.lower() == "yes":
            print("  GRADE: RELEVANT")
            filtered.append(doc)
        else:
            print("  GRADE: IRRELEVANT – dropped")

    return {**state, "documents": filtered, "question": question}


def generate(state: GraphState) -> GraphState:
    print("---GENERATING ANSWER---")
    question  = state["question"]
    documents = state["documents"]

    context = "\n\n".join(doc.page_content for doc in documents)
    sources = list({_extract_source(d) for d in documents})

    prompt = PromptTemplate(
        template="""You are an assistant for question-answering tasks.
Use ONLY the context below to answer the question.
If the answer is not in the context, say "I don't know based on the provided documents."
Be concise – three sentences maximum.

Context:
{context}

Question: {question}

Answer:""",
        input_variables=["question", "context"],
    )

    chain      = prompt | llm_gen | StrOutputParser()
    generation = chain.invoke({"context": context, "question": question})

    return {**state, "documents": documents, "question": question,
            "generation": generation, "sources": sources,
            "generations": state.get("generations", 0) + 1}


def give_up(state: GraphState) -> GraphState:
    """Reached when the answer is still not grounded after the retry caps.
    Returning a safe message is better than returning a hallucination."""
    print("---NO GROUNDED ANSWER FOUND---")
    return {**state,
            "generation": "I couldn't find a reliable answer to this in the provided documents.",
            "sources": []}


def transform_query(state: GraphState) -> GraphState:
    print("---TRANSFORMING QUERY---")
    question   = state["question"]
    iterations = state.get("iterations", 0) + 1

    prompt = PromptTemplate(
        template="""You are optimizing a retrieval query.
Analyse the semantic intent of the question below and rewrite it so that
a vector search will find the most relevant passages.

Original question:
{question}

Return JSON with a single key 'question' containing the rewritten question.""",
        input_variables=["question"],
    )
    chain = prompt | llm | JsonOutputParser()
    try:
        response = chain.invoke({"question": question})
        better_question = response.get("question", question)
    except Exception:
        better_question = question

    print(f"  NEW QUERY: {better_question}")
    return {**state, "question": better_question, "iterations": iterations}


# ─────────────────────────────────────────────
# 5. CONDITIONAL EDGES
# ─────────────────────────────────────────────

def route_after_guard(state: GraphState) -> str:
    return "blocked" if state.get("blocked") else "proceed"


def decide_to_generate(state: GraphState) -> str:
    print("---ROUTING: enough relevant docs?---")
    iterations = state.get("iterations", 0)

    if iterations >= MAX_RETRIES:
        print(f"  MAX RETRIES ({MAX_RETRIES}) reached – forcing generate")
        return "generate"

    if not state["documents"]:
        print("  No relevant docs → transform query")
        return "transform_query"

    print("  Relevant docs found → generate")
    return "generate"


def grade_generation(state: GraphState) -> str:
    """
    Two-stage check:
      1. Hallucination: is the answer grounded in the retrieved context?
      2. Relevance: does the answer actually address the question?
    Returns one of: 'useful' | 'not_supported' | 'not_useful' | 'give_up'

    The grounding check always runs, even after the retry caps are hit, so a
    hallucinated answer is never returned to the user.
    """
    print("---GRADING GENERATION---")
    question    = state["question"]
    documents   = state["documents"]
    generation  = state["generation"]
    iterations  = state.get("iterations", 0)
    generations = state.get("generations", 0)

    context = "\n\n".join(doc.page_content for doc in documents)

    hal_prompt = PromptTemplate(
        template="""You are checking whether an LLM answer is fully grounded in the
provided facts. Answer 'yes' only if EVERY claim in the answer can be traced
back to the facts. Answer 'no' if ANY part is invented or assumed.

Facts:
{documents}

LLM answer: {generation}

Return JSON with a single key 'score' whose value is 'yes' or 'no'.""",
        input_variables=["generation", "documents"],
    )
    try:
        hal_score = (hal_prompt | llm | JsonOutputParser()).invoke(
            {"documents": context, "generation": generation}
        )
        grounded = str(hal_score.get("score", "no")).lower() == "yes"
    except Exception:
        # Fail closed: if the grader breaks, do not trust the answer.
        grounded = False

    if not grounded:
        if generations >= MAX_GENERATIONS or iterations >= MAX_RETRIES:
            print("  Still not grounded and retry cap reached → safe fallback")
            return "give_up"
        print("  HALLUCINATION detected → retry generate")
        return "not_supported"

    if iterations >= MAX_RETRIES:
        print("  Grounded, and MAX RETRIES reached → accepting answer")
        return "useful"

    print("  Answer is grounded – checking relevance …")

    ans_prompt = PromptTemplate(
        template="""Does the answer below fully address the question?
Question: {question}
Answer:   {generation}

Return JSON with a single key 'score' whose value is 'yes' or 'no'.""",
        input_variables=["generation", "question"],
    )
    try:
        ans_score = (ans_prompt | llm | JsonOutputParser()).invoke(
            {"question": question, "generation": generation}
        )
        useful = str(ans_score.get("score", "yes")).lower() == "yes"
    except Exception:
        # The answer is already grounded, so accepting it here is safe.
        useful = True

    if useful:
        print("  Answer is relevant → DONE")
        return "useful"
    else:
        print("  Answer doesn't resolve question → rewrite query")
        return "not_useful"


# ─────────────────────────────────────────────
# 6. BUILD THE GRAPH
# ─────────────────────────────────────────────
workflow = StateGraph(GraphState)

workflow.add_node("input_guard",      input_guard)
workflow.add_node("retrieve",         retrieve)
workflow.add_node("grade_documents",  grade_documents)
workflow.add_node("generate",         generate)
workflow.add_node("transform_query",  transform_query)
workflow.add_node("give_up",          give_up)

workflow.set_entry_point("input_guard")

workflow.add_conditional_edges(
    "input_guard",
    route_after_guard,
    {"blocked": END, "proceed": "retrieve"},
)

workflow.add_edge("retrieve", "grade_documents")

workflow.add_conditional_edges(
    "grade_documents",
    decide_to_generate,
    {"transform_query": "transform_query", "generate": "generate"},
)

workflow.add_edge("transform_query", "retrieve")

workflow.add_conditional_edges(
    "generate",
    grade_generation,
    {
        "not_supported": "generate",
        "useful":        END,
        "not_useful":    "transform_query",
        "give_up":       "give_up",
    },
)

workflow.add_edge("give_up", END)

app_graph = workflow.compile()
