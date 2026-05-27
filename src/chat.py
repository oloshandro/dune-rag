from collections import deque
from typing import Optional
from langchain_community.vectorstores import FAISS

from src.retriever import retrieve, format_retrieved_docs
from src.generator import get_llm, SYSTEM_PROMPT, FEW_SHOT, _extract_final
from langchain.schema import HumanMessage, SystemMessage, AIMessage


class ChatSession:
    def __init__(self, vector_store, session_id, max_turns=3, top_k=4):
        self.vector_store = vector_store
        self.session_id = session_id
        self.top_k = top_k
        # deque auto-drops oldest when maxlen exceeded
        # max_turns=3 → 6 messages (3 user + 3 assistant)
        self._history = deque(maxlen=max_turns * 2)
        self._llm = get_llm(temperature=0.1)

    def chat(self, query: str) -> dict:
        """
        Process one conversational turn.

        Returns:
            answer          : final answer string
            reasoning       : full CoT trace
            sources         : list of source metadata dicts
            session_id      : echoed back for the client
            history_length  : number of messages currently in history
        """

        # 1. Retrieve fresh context for this query
        scored_docs = retrieve(
            query, self.vector_store, top_k=self.top_k
        )
        context = format_retrieved_docs(scored_docs)
        prompt = f"{FEW_SHOT}\nCONTEXT:\n{context}\n\nQUESTION: {query}"

        # 2. Build: system + rolling history + current question
        messages = (
            [SystemMessage(content=SYSTEM_PROMPT)]
            + list(self._history)
            + [HumanMessage(content=prompt)]
        )

        # 3. Generate
        response = self._llm.invoke(messages)
        answer_text = response.content
        final_answer = _extract_final(answer_text)

        # 4. Update rolling history
        self._history.append(HumanMessage(content=query))
        self._history.append(AIMessage(content=final_answer))

        return {
            "answer": final_answer,
            "sources": [d.metadata for d, _ in scored_docs],
            "session_id": self.session_id,
            "history_length": len(self._history),
        }

    def clear(self):
        self._history.clear()