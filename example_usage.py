# Interactive chat with conversation memory and cleanup after chat ends

import argparse
import logging
import uuid
from datetime import datetime, timezone
from typing import Dict, Iterator, List, Optional, Tuple

from dotenv import load_dotenv
from qdrant_client import models

from llm.embedding.service import EmbeddingService
from llm.vector_store.qdrant_client import QdrantVectorStore
from pipelines.rag_inference_pipeline import RAGInferencePipeline

load_dotenv()
logging.basicConfig(level=logging.INFO)


class ConversationManager:
    """Manages conversation history using Qdrant vector store with automatic cleanup."""

    def __init__(
        self,
        collection_name: str = "conversation_history",
        vector_store: Optional[QdrantVectorStore] = None,
        embedding_service: Optional[EmbeddingService] = None,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        self.vector_store = vector_store or QdrantVectorStore()
        self._embedding_service = embedding_service
        self._embedding_model = embedding_model
        self.collection_name = collection_name
        self._collection_ready = False

    @property
    def embedding_service(self) -> EmbeddingService:
        if self._embedding_service is None:
            self._embedding_service = EmbeddingService(model_name=self._embedding_model)
        return self._embedding_service

    def _ensure_collection(self) -> None:
        """Lazily create the conversation history collection without wiping existing turns."""
        if self._collection_ready:
            return
        self.vector_store.ensure_collection(
            self.collection_name,
            self.embedding_service.embedding_size,
        )
        self._collection_ready = True

    def add_to_conversation(
        self,
        session_id: str,
        query: str,
        response: str,
        query_embedding: Optional[List[float]] = None,
    ) -> None:
        """Add a query-response pair to the conversation history."""
        self._ensure_collection()
        embedding = (
            query_embedding
            if query_embedding is not None
            else self.embedding_service.embed_text(query)
        )

        point = models.PointStruct(
            id=str(uuid.uuid4()),
            vector=embedding,
            payload={
                "session_id": session_id,
                "query": query,
                "response": response,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            },
        )
        self.vector_store.upsert_vectors(self.collection_name, [point])

    def get_conversation_context(
        self,
        session_id: str,
        current_query: str,
        limit: int = 3,
        query_embedding: Optional[List[float]] = None,
    ) -> str:
        """Retrieve relevant conversation history for the current query."""
        if not self._collection_ready and not self.vector_store.client.collection_exists(
            self.collection_name
        ):
            return ""
        self._collection_ready = True

        embedding = (
            query_embedding
            if query_embedding is not None
            else self.embedding_service.embed_text(current_query)
        )

        results = self.vector_store.client.search(
            collection_name=self.collection_name,
            query_vector=embedding,
            query_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="session_id",
                        match=models.MatchValue(value=session_id),
                    )
                ]
            ),
            limit=limit,
        )

        if not results:
            return ""

        sorted_results = sorted(
            results,
            key=lambda r: (r.payload or {}).get("timestamp", ""),
        )

        context_lines = ["Previous conversation context:"]
        for i, result in enumerate(sorted_results, 1):
            payload = result.payload or {}
            context_lines.append(f"{i}. User: {payload.get('query', '')}")
            context_lines.append(f"   Assistant: {payload.get('response', '')}\n")

        return "\n".join(context_lines)

    def clear_session_history(self, session_id: str) -> None:
        """Clear all conversation history for a specific session."""
        if not self._collection_ready and not self.vector_store.client.collection_exists(
            self.collection_name
        ):
            return
        self._collection_ready = True

        self.vector_store.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="session_id",
                            match=models.MatchValue(value=session_id),
                        )
                    ]
                )
            ),
        )
        logging.info(f"Cleared conversation history for session: {session_id}")


class EnhancedRAGChat:
    """Enhanced RAG chat system with conversation memory and automatic cleanup."""

    def __init__(
        self,
        model_name: str = "LiquidAI/LFM2-1.2B",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        mock: bool = False,
        trust_remote_code: bool = False,
    ):
        self.rag_pipeline = RAGInferencePipeline(
            mock=mock,
            model_name=model_name,
            embedding_model=embedding_model,
            trust_remote_code=trust_remote_code,
        )
        # Reuse the retriever's EmbeddingService & QdrantVectorStore instead of loading duplicates.
        self.conversation_manager = ConversationManager(
            vector_store=self.rag_pipeline.retriever._vector_store,
            embedding_service=self.rag_pipeline.retriever._embedding_service,
            embedding_model=embedding_model,
        )
        self.session_id = str(uuid.uuid4())
        logging.info(f"Started new conversation session: {self.session_id}")

    def chat_with_sources(
        self, query: str, session_id: Optional[str] = None
    ) -> Tuple[str, List[Dict]]:
        """Process a query with conversation context and return (response, source_chunks)."""
        active_session_id = session_id or self.session_id
        query_embedding = self.conversation_manager.embedding_service.embed_text(query)
        conversation_context = self.conversation_manager.get_conversation_context(
            active_session_id, query, limit=2, query_embedding=query_embedding
        )

        response, sources = self.rag_pipeline.generate_response_with_context(
            query,
            conversation_context=conversation_context,
            query_embedding=query_embedding,
        )

        if response:
            self.conversation_manager.add_to_conversation(
                active_session_id, query, response, query_embedding=query_embedding
            )

        return response, sources

    def stream_chat_with_sources(
        self, query: str, session_id: Optional[str] = None
    ) -> Tuple[Iterator[str], List[Dict]]:
        """Stream response tokens and return (token_iterator, source_chunks), saving history on completion."""
        active_session_id = session_id or self.session_id
        query_embedding = self.conversation_manager.embedding_service.embed_text(query)
        conversation_context = self.conversation_manager.get_conversation_context(
            active_session_id, query, limit=2, query_embedding=query_embedding
        )

        token_stream, sources = self.rag_pipeline.stream_response_with_context(
            query,
            conversation_context=conversation_context,
            query_embedding=query_embedding,
        )

        def _wrapped_stream() -> Iterator[str]:
            chunks: List[str] = []
            for token in token_stream:
                chunks.append(token)
                yield token
            full_response = "".join(chunks).strip()
            if full_response:
                self.conversation_manager.add_to_conversation(
                    active_session_id,
                    query,
                    full_response,
                    query_embedding=query_embedding,
                )

        return _wrapped_stream(), sources

    def chat(self, query: str, session_id: Optional[str] = None) -> str:
        """Process a query with conversation context."""
        response, _ = self.chat_with_sources(query, session_id=session_id)
        return response

    def end_session(self, session_id: Optional[str] = None) -> None:
        """End the current session and clean up conversation history."""
        active_session_id = session_id or self.session_id
        self.conversation_manager.clear_session_history(active_session_id)
        logging.info(f"Ended session: {active_session_id}")

    def multi_turn_chat(self) -> None:
        """Run a multi-turn chat interface with automatic cleanup."""
        print("Welcome to the Enhanced RAG Chat System!")
        print("Type 'quit' to exit, 'clear' to start a new conversation session.")
        print("-" * 50)

        try:
            while True:
                user_input = input("You: ").strip()

                if user_input.lower() == "quit":
                    print("Ending conversation and cleaning up...")
                    break

                if user_input.lower() == "clear":
                    self.end_session()
                    self.session_id = str(uuid.uuid4())
                    print(f"Started new conversation session: {self.session_id}")
                    continue

                if not user_input:
                    continue

                response = self.chat(user_input)
                print(f"Assistant: {response}")
                print("-" * 50)

        except KeyboardInterrupt:
            print("\nInterrupted by user")
        finally:
            try:
                self.end_session()
            except Exception as exc:
                logging.warning(f"Failed to clean up session on exit: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG Pipeline with Hugging Face Models")
    parser.add_argument("--mock", action="store_true", help="Use mock mode (no real LLM calls)")
    parser.add_argument(
        "--model",
        type=str,
        default="LiquidAI/LFM2-1.2B",
        help="Hugging Face model name",
    )
    parser.add_argument(
        "--embedding_model",
        type=str,
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="SentenceTransformer model for embeddings",
    )
    parser.add_argument("--query", type=str, help="Query to process")
    parser.add_argument("--interactive", action="store_true", help="Start interactive chat session")
    parser.add_argument(
        "--trust_remote_code",
        action="store_true",
        help="Trust remote code for model loading",
    )

    args = parser.parse_args()

    if args.interactive or not args.query:
        chat_system = EnhancedRAGChat(
            model_name=args.model,
            embedding_model=args.embedding_model,
            mock=args.mock,
            trust_remote_code=args.trust_remote_code,
        )
        chat_system.multi_turn_chat()
    else:
        pipeline = RAGInferencePipeline(
            mock=args.mock,
            model_name=args.model,
            embedding_model=args.embedding_model,
            trust_remote_code=args.trust_remote_code,
        )

        print(f"Query: {args.query}")
        response = pipeline.generate_response(args.query)
        print(f"Response: {response}")


if __name__ == "__main__":
    main()
