import os

from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage

from src.retriever import format_retrieved_docs
from src.embedder import get_embedding_model


SYSTEM_PROMPT = """You are a rules assistant for the board game Dune: Imperium.
Answer questions ONLY using the provided rulebook context.
If the answer is not in the context, say: "I can't find that rule in the provided sections — please check the full rulebook."
Never invent rules, card effects, or game mechanics not present in the context.
In Steps 1-3 you may reference chunks like [1], [2]. Do NOT include those brackets in your FINAL ANSWER.

CHAIN-OF-THOUGHT: Before answering, reason step by step:
Step 1: Which sections are relevant to this question?
Step 2: What do the rules say exactly?
Step 3: Is there an exception or clarification that applies?
Step 4: State your FINAL ANSWER clearly and concisely."""

FEW_SHOT = """
EXAMPLES (illustrative only — the [A]/[B] labels below refer to the examples,
not to the numbered chunks in your CONTEXT. Cite real chunks as [1], [2], ...):

Q: How many cards are in the starting deck?
A: Step 1: Relevant section is [A] (Setup / Player Components, page 3-5).
   Step 2: Rules state "Each player takes a 10-card starting deck".
   Step 3: No exceptions noted for player count.
   FINAL ANSWER: Every player starts with a 10-card deck, identical for all players.

Q: What happens when two players tie for first place in combat?
A: Step 1: Relevant section is [B] (Phase 3: Combat — Ties, page 12).
   Step 2: "When players tie for first place, no one wins the Conflict. The tied players each receive the second reward."
   Step 3: In a 4-player game, other players still compete for third reward.
   FINAL ANSWER: Neither player wins. Both tied players receive the second-place reward instead. In a 4-player game, remaining players still compete for third.
---
"""


def get_llm(temperature: float = 0.1) -> ChatOpenAI:
    return ChatOpenAI(
        model="gpt-4o-mini",
        temperature=temperature,
        api_key=os.getenv("OPENAI_API_KEY"),
    )


def generate(query: str, scored_docs: list, use_self_consistency=False):
    context = format_retrieved_docs(scored_docs)
    prompt = f"{FEW_SHOT}\nCONTEXT:\n{context}\n\nQUESTION: {query}\n\nReason step by step."
    sources = [d.metadata for d, _ in scored_docs]

    llm = get_llm(temperature=0.1)
    response = llm.invoke([
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=prompt),
    ])
    text = response.content
    result = {
        "answer":   _extract_final(text),
        "reasoning": text,
        "sources":  sources,
        "self_consistency_score": None,
    }

    if use_self_consistency:
        sc = _self_consistency(query, prompt, sources)
        result["answer"] = sc["answer"]
        result["reasoning"] = sc["reasoning"]
        result["self_consistency_score"] = sc["self_consistency_score"]

    return result


# Cosine-similarity threshold for treating two final answers as "the same"
SC_SIMILARITY_THRESHOLD = 0.85


def _self_consistency(query, prompt, sources, n=5):
    # Higher temperature → diverse reasoning paths
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)
    runs = []
    for _ in range(n):
        r = llm.invoke([SystemMessage(content=SYSTEM_PROMPT),
                        HumanMessage(content=prompt)])
        runs.append((r.content, _extract_final(r.content)))

    # Cluster final answers by cosine similarity (string-equality would
    # almost never match at temperature 0.7), then return the largest cluster.
    finals = [final for _, final in runs]
    vectors = get_embedding_model().embed_documents(finals)

    best_idx, best_size = 0, 0
    for i, v_i in enumerate(vectors):
        size = sum(
            1 for v_j in vectors
            if sum(a * b for a, b in zip(v_i, v_j)) >= SC_SIMILARITY_THRESHOLD
        )
        if size > best_size:
            best_idx, best_size = i, size

    return {
        "answer": runs[best_idx][1],
        "reasoning": runs[best_idx][0],
        "self_consistency_score": round(best_size / n, 2),
        "sources": sources,
    }

def _extract_final(text: str) -> str:
    marker = "FINAL ANSWER:"
    return text.split(marker, 1)[1].strip() if marker in text else text.strip()