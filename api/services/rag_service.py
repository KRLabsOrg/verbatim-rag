"""
RAG service implementation for the API layer
"""

import logging
from typing import Any, Dict, Optional

from verbatim_core.templates import TemplateManager

from verbatim_rag import QueryResponse
from verbatim_rag.core import VerbatimRAG

logger = logging.getLogger(__name__)


class APIService:
    """Service layer for RAG operations"""

    def __init__(self, rag: VerbatimRAG, template_manager: TemplateManager):
        self.rag = rag
        self.template_manager = template_manager
        logger.info("APIService initialized")

    def validate_query_request(self, question: str) -> None:
        """Validate query request parameters"""
        if not question or not question.strip():
            raise ValueError("Question cannot be empty")

        if len(question) > 1000:
            raise ValueError("Question too long (max 1000 characters)")

    def query(
        self,
        question: str,
        template_id: Optional[str] = None,
        k: Optional[int] = None,
        hybrid_weights: Optional[Dict[str, float]] = None,
        rrf_k: int = 60,
    ) -> QueryResponse:
        """Execute a query through the RAG system"""
        try:
            # Use the RAG system to process the query
            response = self.rag.query(question, k=k, hybrid_weights=hybrid_weights, rrf_k=rrf_k)
            return response
        except Exception as e:
            logger.error("Query execution failed: %s", getattr(e, "code", None) or type(e).__name__)
            raise

    async def query_async(
        self,
        question: str,
        template_id: Optional[str] = None,
        k: Optional[int] = None,
        hybrid_weights: Optional[Dict[str, float]] = None,
        rrf_k: int = 60,
        filter: Optional[str] = None,
        search_params: Optional[Dict[str, Any]] = None,
    ) -> QueryResponse:
        """Execute an async query through the RAG system"""
        try:
            response = await self.rag.query_async(
                question,
                k=k,
                hybrid_weights=hybrid_weights,
                rrf_k=rrf_k,
                filter=filter,
                search_params=search_params,
            )
            return response
        except Exception as e:
            logger.error(
                "Async query execution failed: %s",
                getattr(e, "code", None) or type(e).__name__,
            )
            raise

    def get_templates(self) -> list:
        """Get available templates"""
        try:
            modes = self.template_manager.get_available_modes()
            return [{"mode": m} for m in modes]
        except Exception as e:
            logger.error(f"Failed to get templates: {e}")
            raise

    def health_check(self) -> dict:
        """Perform health check on the service"""
        try:
            # Check if RAG system is ready
            ready = hasattr(self.rag, "index") and self.rag.index is not None

            return {
                "status": "healthy" if ready else "initializing",
                "ready": ready,
                "components": {
                    "rag": ready,
                    "template_manager": self.template_manager is not None,
                },
            }
        except Exception as e:
            logger.error(f"Health check failed: {e}")
            return {"status": "unhealthy", "ready": False, "error": str(e)}
