import os
from typing import Iterator, List, Optional, Tuple
from llm.rag.retriever import ContextRetriever
from llm.llm_api.client import LLMClient


class RAGInferencePipeline:
    def __init__(
        self,
        mock: bool = False,
        model_name: str = "LiquidAI/LFM2-1.2B",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        trust_remote_code: bool = False,
        expand_to_n_queries: Optional[int] = None,
        max_new_tokens: Optional[int] = None,
    ):
        self.mock = mock
        self.expand_to_n_queries = (
            expand_to_n_queries
            if expand_to_n_queries is not None
            else int(os.getenv("RAG_EXPAND_QUERIES", "3"))
        )
        self.max_new_tokens = (
            max_new_tokens
            if max_new_tokens is not None
            else int(os.getenv("RAG_MAX_NEW_TOKENS", "512"))
        )
        self.llm_client: Optional[LLMClient] = (
            None
            if mock
            else LLMClient(model_name=model_name, trust_remote_code=trust_remote_code)
        )
        self.retriever = ContextRetriever(
            mock=mock,
            embedding_model=embedding_model,
            llm_client=self.llm_client,
        )

    def _prepare_prompt_and_sources(
        self,
        query: str,
        conversation_context: str = "",
        query_embedding: Optional[List[float]] = None,
    ) -> Tuple[str, List[dict]]:
        context_chunks = self.retriever.search(
            query,
            k=3,
            expand_to_n_queries=self.expand_to_n_queries,
            query_embedding=query_embedding,
        )
        prompt = self._build_prompt(
            query, context_chunks, conversation_context=conversation_context
        )
        return prompt, context_chunks

    def generate_response_with_context(
        self,
        query: str,
        conversation_context: str = "",
        query_embedding: Optional[List[float]] = None,
    ) -> Tuple[str, List[dict]]:
        """Generate a response along with the retrieved PubMed context chunks."""
        prompt, context_chunks = self._prepare_prompt_and_sources(
            query,
            conversation_context=conversation_context,
            query_embedding=query_embedding,
        )

        if self.mock:
            response = (
                "Based on the provided PubMed context, I can provide information about this topic. "
                "The research indicates that this is an important area of study with several recent developments."
            )
            return response, context_chunks

        response = self.llm_client.generate_completion(
            prompt,
            max_new_tokens=self.max_new_tokens,
            temperature=0.3,
        )
        return response, context_chunks

    def stream_response_with_context(
        self,
        query: str,
        conversation_context: str = "",
        query_embedding: Optional[List[float]] = None,
    ) -> Tuple[Iterator[str], List[dict]]:
        """Stream response tokens incrementally along with retrieved PubMed context chunks."""
        prompt, context_chunks = self._prepare_prompt_and_sources(
            query,
            conversation_context=conversation_context,
            query_embedding=query_embedding,
        )

        if self.mock:
            def _mock_stream() -> Iterator[str]:
                mock_text = (
                    "Based on the provided PubMed context, I can provide information about this topic. "
                    "The research indicates that this is an important area of study with several recent developments."
                )
                for word in mock_text.split(" "):
                    yield word + " "

            return _mock_stream(), context_chunks

        token_stream = self.llm_client.stream_completion(
            prompt,
            max_new_tokens=self.max_new_tokens,
            temperature=0.3,
        )
        return token_stream, context_chunks

    def generate_response(self, query: str) -> str:
        response, _ = self.generate_response_with_context(query)
        return response

    def _build_prompt(
        self,
        query: str,
        context_chunks: List[dict],
        conversation_context: str = "",
    ) -> str:
        history_block = f"{conversation_context.strip()}\n\n" if conversation_context.strip() else ""

        if not context_chunks:
            return f"{history_block}Question: {query}\nAnswer:"

        context_str = "\n".join(
            [
                f"Source: {chunk.get('title', 'Unknown')} - PMID: {chunk.get('pmid', 'Unknown')}\n"
                f"Content: {chunk.get('chunk_content', '')}\n"
                for chunk in context_chunks
            ]
        )

        return (
            f"Based on the following context information from PubMed articles, answer the user's question.\n\n"
            f"{history_block}"
            f"Context:\n{context_str}\n"
            f"Question: {query}\n\n"
            f"Answer:"
        )
