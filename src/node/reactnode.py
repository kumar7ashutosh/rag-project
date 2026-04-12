from typing import List, Optional
from src.state.rag_state import RAGState
from langchain_core.documents import Document
from langchain_core.tools import Tool
from langchain_core.messages import HumanMessage
from langchain.agents import create_agent
from langchain_classic.tools import WikipediaAPIWrapper, WikipediaQueryRun

class RAGNodes:
    def __init__(self,retriever,llm):
        self.retriever=retriever
        self.llm=llm
        self._agent=None
        
    def retrieve_docs(self,state:RAGState)->RAGState:
        docs = self.retriever.invoke(state["question"])

        return {
            "question": state["question"],
            "retrieved_docs": docs,
            "answer": state.get("answer", "")
        }
        
    def build_tools(self)->List[Tool]:
        def retriever_tool_fn(query:str)->str:
            docs:List[Document]=self.retriever.invoke(query)
            if not docs:
                return "No documents found."
            merged=[]
            for i,d in enumerate(docs[:8],start=1):
                meta= d.metadata if hasattr(d,"metadata") else {}
                title = meta.get("title") or meta.get("source") or f"doc_{i}"
                merged.append(f"[{i}] {title}\n{d.page_content}")
            return "\n\n".join(merged)
        
        retriever_tool=Tool(
            name="retriever",
            description="Fetch passages from indexed corpus.",
            func=retriever_tool_fn
        )
        
        wiki=WikipediaQueryRun(
            api_wrapper=WikipediaAPIWrapper(top_k_results=3,lang="en")
        )
        
        wikipedia_tool=Tool(
            name="wikipedia",
            description="Search Wikipedia for general knowledge.",
            func=wiki.run
        )
        
        return [retriever_tool,wikipedia_tool]
    
    def _build_agent(self):
        tools=self.build_tools()
        system_prompt = (
            "You are a helpful RAG agent. "
            "Prefer 'retriever' for user-provided docs; use 'wikipedia' for general knowledge. "
            "Return only the final useful answer."
        )
        self._agent=create_agent(self.llm,tools=tools,system_prompt=system_prompt)
    
    def generate_answer(self,state:RAGState)->RAGState:
        if self._agent is None:
            self._build_agent()

        result = self._agent.invoke({
            "messages": [HumanMessage(content=state["question"])]
        })

        messages = result.get("messages", [])
        answer = None

        if messages:
            answer_msg = messages[-1]
            answer = getattr(answer_msg, "content", None)

        return {
            "question": state["question"],
            "retrieved_docs": state.get("retrieved_docs", []),
            "answer": answer or "No answer generated."
        }