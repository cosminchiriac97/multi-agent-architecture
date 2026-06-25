"""
Orchestrator - Supervizor care coordonează RAG Agent

Flow:
    call_rag → evaluate ──┬──→ answer → END
         ↑                │
         │   can_answer   │
         │   = false      │
         └────────────────┘

"""
import logging
from multiprocessing import context
from pathlib import Path
import re
from typing import Literal
from unittest import result

from langgraph.graph import StateGraph, START, END
from skillab import get_llm
from skillab.llm.base import LLMProvider
from skillab.prompts import PromptRegistry

from database import transaction
from repositories import ChatHistoryRepository
from state import OrchestratorState, OrchestratorFeedback
from rag_agent import RAGAgent, RAGAgentConfig

logger = logging.getLogger(__name__)

PROMPTS_DIR = Path(__file__).parent.parent / "prompts"


HISTORY_WINDOW = 5


class OrchestratorConfig:
    max_iterations: int = 3
    min_score: float = 0.25
    history_window: int = HISTORY_WINDOW


class Orchestrator:
    """
    Supervizor care coordonează RAG Agent.

    Flow:
        1. Apelează RAG Agent pentru căutare
        2. Evaluează: pot răspunde cu aceste chunks?
        3. Dacă DA → generează răspuns
        4. Dacă NU → trimite feedback la RAG Agent, repeat
    """

    def __init__(
        self,
        config: OrchestratorConfig | None = None,
        llm: LLMProvider | None = None,
    ):
        self.config = config or OrchestratorConfig()
        self.llm = llm or get_llm()
        self.prompts = PromptRegistry(str(PROMPTS_DIR))

        # RAG Agent - graf separat
        rag_config = RAGAgentConfig()
        rag_config.default_threshold = self.config.min_score
        self.rag = RAGAgent(self.llm, rag_config)

    # === NODES ===

    def node_load_history(self, state: OrchestratorState) -> dict:
        """Încarcă ultimele HISTORY_WINDOW mesaje din PostgreSQL pentru sesiunea curentă."""
        logger.info(f"[LOAD_HISTORY] session={state.session_id}")
        with transaction() as db:
            repo = ChatHistoryRepository(db)
            history = repo.get_last_n(state.session_id, self.config.history_window)
        logger.info(f"[LOAD_HISTORY] loaded {len(history)} messages")
        return {"history": history}

    def node_save_history(self, state: OrchestratorState) -> dict:
        """Salvează query + answer în PostgreSQL și aplică fereastra glisantă în memorie."""
        logger.info(f"[SAVE_HISTORY] session={state.session_id}")
        with transaction() as db:
            repo = ChatHistoryRepository(db)
            repo.add_message(state.session_id, "user", state.query)
            repo.add_message(state.session_id, "assistant", state.answer)
        # Aplică window în memorie
        updated = state.history + [
            {"role": "user", "content": state.query},
            {"role": "assistant", "content": state.answer},
        ]
        return {"history": updated[-self.config.history_window:]}

    def node_call_rag(self, state: OrchestratorState) -> dict:
        """Apelează RAG Agent pentru căutare. COMPLET - nu modifica."""
        logger.info(f"[CALL_RAG] iter {state.iteration + 1}")

        # Apelează RAG Agent cu query și feedback (dacă există)
        rag_result = self.rag.run(
            query=state.query,
            feedback=state.feedback,
            previous_result=state.rag_result,
        )
        
        return {
            "rag_result": rag_result["result"],
            "iteration": state.iteration + 1,
        }

    def node_evaluate(self, state: OrchestratorState) -> dict:
        """
        Evaluează dacă contextul RAG e suficient.

        1. Construiește context din state.rag_result.results:
           context = "\\n\\n".join(f"[{r.file_name}]\\n{r.content}" for r in results)

        2. Renderează prompt "rag_evaluate" cu:
           - query=state.query
           - context=context
           - max_score=state.rag_result.max_score
           - avg_score=state.rag_result.avg_score

        3. Apelează LLM:
           response = self.llm.generate_sync([{"role": "user", "content": prompt}])

        4. Parsează JSON în Pydantic:
           - Extrage JSON din ```json ... ```
           - feedback = OrchestratorFeedback.model_validate_json(json_str)

        5. Return {"feedback": feedback}
        """
        logger.info(f"[EVALUATE] iter {state.iteration}")
        results = state.rag_result.results if state.rag_result else []
        context = "\n\n".join(f"[{r.file_name}]\n{r.content}" for r in results)

        history_text = ""
        if state.history:
            lines = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in state.history)
            history_text = f"### Conversation History:\n{lines}\n\n"

        prompt = self.prompts.render(
            "rag_evaluate",
            query=state.query,
            context=context or "Nu s-au găsit rezultate.",
            max_score=state.rag_result.max_score if state.rag_result else 0.0,
            avg_score=state.rag_result.avg_score if state.rag_result else 0.0,
        )
        full_prompt = history_text + prompt if history_text else prompt
        response = self.llm.generate_sync([{"role": "user", "content": full_prompt}])

        match = re.search(r'```json\s*(.*?)\s*```', response, re.DOTALL)
        json_str = match.group(1) if match else response
        feedback = OrchestratorFeedback.model_validate_json(json_str)

        return {"feedback": feedback}

    def node_answer(self, state: OrchestratorState) -> dict:
        """     
        1. Construiește context din state.rag_result.results:
           context = "\\n\\n".join(f"[{r.file_name}]\\n{r.content}" for r in results)

        2. Renderează prompt "rag_answer" cu:
           - query=state.query
           - context=context

        3. Apelează LLM:
           answer = self.llm.generate_sync([{"role": "user", "content": prompt}])

        4. Determină status:
           - "success" dacă feedback.can_answer == True
           - "partial" dacă am răspuns dar fără can_answer
           - "failed" dacă nu avem rezultate

        5. Return {"answer": answer, "status": status}
        """
        logger.info("[ANSWER]")
        results = state.rag_result.results if state.rag_result else []
        context = "\n\n".join(f"[{r.file_name}]\n{r.content}" for r in results)

        if not results:
            return {"answer": "Nu am găsit informații relevante.", "status": "failed"}

        history_text = ""
        if state.history:
            lines = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in state.history)
            history_text = f"### Conversation History:\n{lines}\n\n"

        prompt = self.prompts.render(
            "rag_answer",
            query=state.query,
            context=context,
        )
        full_prompt = history_text + prompt if history_text else prompt
        answer = self.llm.generate_sync([{"role": "user", "content": full_prompt}])

        if state.feedback and state.feedback.can_answer:
            status = "success"
        else:
            status = "partial"  # am răspuns, dar orchestratorul nu era 100% sigur
        
        return {"answer": answer, "status": status}

    # === ROUTING ===

    def _should_continue(self, state: OrchestratorState) -> Literal["call_rag", "answer"]:
        """Decide dacă continuăm căutarea sau răspundem."""
        if state.feedback and state.feedback.can_answer:
            return "answer"
        if state.iteration >= self.config.max_iterations:
            logger.info(f"[ROUTING] Max iterations ({self.config.max_iterations}) reached")
            return "answer"
        return "call_rag"

    # === GRAPH ===

    def build_graph(self):
        """Construiește graful Orchestrator.

        Flow:
            load_history → call_rag → evaluate ──┬──→ answer → save_history → END
                                 ↑                │
                                 └────────────────┘ (can_answer = false)
        """
        graph = StateGraph(OrchestratorState)

        graph.add_node("load_history", self.node_load_history)
        graph.add_node("call_rag", self.node_call_rag)
        graph.add_node("evaluate", self.node_evaluate)
        graph.add_node("answer", self.node_answer)
        graph.add_node("save_history", self.node_save_history)

        graph.add_edge(START, "load_history")
        graph.add_edge("load_history", "call_rag")
        graph.add_edge("call_rag", "evaluate")
        graph.add_conditional_edges(
            "evaluate",
            self._should_continue,
            {"call_rag": "call_rag", "answer": "answer"}
        )
        graph.add_edge("answer", "save_history")
        graph.add_edge("save_history", END)

        return graph.compile()
