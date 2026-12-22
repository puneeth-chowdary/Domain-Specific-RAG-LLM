import concurrent.futures
from typing import List, Optional
from llm.domain.query import Query
from llm.rag.query_expansion import QueryExpansion
from llm.rag.self_query import SelfQuery
from llm.rag.reranking import Reranker
from llm.embedding.service import EmbeddingService
from llm.llm_api.client import LLMClient
from llm.vector_store.qdrant_client import QdrantVectorStore


class ContextRetriever:
    def __init__(
        self,
        mock: bool = False,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        llm_client: Optional[LLMClient] = None,
        embedding_service: Optional[EmbeddingService] = None,
        vector_store: Optional[QdrantVectorStore] = None,
    ) -> None:
        self._query_expander = QueryExpansion(mock=mock, llm_client=llm_client)
        self._metadata_extractor = SelfQuery(mock=mock)
        self._reranker = Reranker(mock=mock)
        self._embedding_service = embedding_service or EmbeddingService(model_name=embedding_model)
        self._vector_store = vector_store or QdrantVectorStore()

    def search(
        self,
        query: str,
        k: int = 3,
        expand_to_n_queries: int = 3,
        query_embedding: Optional[List[float]] = None,
    ) -> List[dict]:
        query_model = Query.from_str(query)
        query_model = self._metadata_extractor.generate(query_model)

        expanded_queries = self._query_expander.generate(query_model, expand_to_n_queries)

        # Compute embeddings in one batch while reusing the already-computed query_embedding when available.
        query_vectors = self._embed_queries(
            expanded_queries,
            original_query=query_model.content,
            original_embedding=query_embedding,
        )

        with concurrent.futures.ThreadPoolExecutor() as executor:
            search_tasks = [
                executor.submit(self._search_with_vector, q, vec, k)
                for q, vec in zip(expanded_queries, query_vectors)
            ]

            all_chunks = []
            for future in concurrent.futures.as_completed(search_tasks):
                try:
                    all_chunks.extend(future.result())
                except Exception:
                    pass

        unique_chunks = self._deduplicate_chunks(all_chunks)

        if unique_chunks:
            return self._reranker.generate(query_model, unique_chunks, k)
        return []

    def _embed_queries(
        self,
        queries: List[Query],
        original_query: str,
        original_embedding: Optional[List[float]],
    ) -> List[List[float]]:
        vectors: List[Optional[List[float]]] = [None] * len(queries)
        to_embed_indices: List[int] = []
        to_embed_texts: List[str] = []

        for idx, q in enumerate(queries):
            if original_embedding is not None and q.content == original_query:
                vectors[idx] = original_embedding
            else:
                to_embed_indices.append(idx)
                to_embed_texts.append(q.content)

        if to_embed_texts:
            batch_embeddings = self._embedding_service.embed_batch(to_embed_texts)
            for idx, emb in zip(to_embed_indices, batch_embeddings):
                vectors[idx] = emb

        return [v for v in vectors if v is not None]

    def _search_with_vector(
        self, query: Query, query_embedding: List[float], k: int
    ) -> List[dict]:
        return self._vector_store.search_similar(
            collection_name="article_chunks",
            query_vector=query_embedding,
            limit=k * 3,
            pmid_filter=query.pmid,
        )

    def _deduplicate_chunks(self, chunks: List[dict]) -> List[dict]:
        seen = set()
        unique_chunks = []

        for chunk in chunks:
            content = chunk.get("chunk_content", "")
            if content not in seen:
                seen.add(content)
                unique_chunks.append(chunk)

        return unique_chunks
