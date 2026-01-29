"""RAG Pipeline: Document indexing and retrieval using sentence transformers."""

import hashlib
import logging
import pickle
from pathlib import Path
from typing import Dict, List

import numpy as np
from langchain_core.documents import Document
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)


class EmbeddingModel:
    """Stateful embedding model for semantic search."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """Initialize embedding model."""
        logger.info(f"Loading embedding model: {model_name}")
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        logger.info(
            f"Model loaded: {model_name} "
            f"(dimension: {self.model.get_sentence_embedding_dimension()})"
        )

    def encode(
        self,
        texts: List[str],
        batch_size: int = 32,
        show_progress: bool = False,
    ) -> np.ndarray:
        """Encode texts to embeddings."""
        return self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
        )

    def encode_cached(
        self,
        texts: List[str],
        cache_dir: str = "outputs/cache",
        batch_size: int = 32,
        show_progress: bool = False,
    ) -> np.ndarray:
        """Encode texts with caching to avoid recomputation."""

        cache_path = Path(cache_dir)
        cache_path.mkdir(parents=True, exist_ok=True)

        # Create unique cache key based on texts and model name
        content_hash = hashlib.md5((str(texts) + self.model_name).encode()).hexdigest()[:16]

        cache_file = cache_path / f"embeddings_{content_hash}.pkl"

        if cache_file.exists():
            logger.info(f"Loading cached embeddings from {cache_file}")
            with open(cache_file, "rb") as f:
                embeddings = pickle.load(f)
        else:
            logger.info(f"Creating embeddings for {len(texts)} chunks.")
            embeddings = self.encode(texts, batch_size, show_progress)
            with open(cache_file, "wb") as f:
                pickle.dump(embeddings, f)
            logger.info(f"Embeddings cached to {cache_file}")

        return embeddings

    def get_dimension(self) -> int:
        """Get embedding dimension."""
        return self.model.get_sentence_embedding_dimension()


def create_index(
    documents: List[Document],
    embedder: EmbeddingModel,
    batch_size: int = 32,
    show_progress: bool = True,
) -> Dict:
    """Create document index with embeddings."""
    logger.info(f"Creating index for {len(documents)} document chunks.")

    # Extract text and metadata from LangChain Documents
    chunks = []
    metadata = []

    for doc in documents:
        chunks.append(doc.page_content)
        metadata.append(
            {
                "chunk_id": doc.metadata.get("chunk_id", ""),
                "source": doc.metadata.get("source", ""),
                "page": doc.metadata.get("page", 0),
                "doc_id": doc.metadata.get("doc_id"),
                "title": doc.metadata.get("title", ""),
                "url": doc.metadata.get("url", ""),
            }
        )

    # Generate embeddings
    logger.info("Encoding chunks.")
    embeddings = embedder.encode(chunks, batch_size=batch_size, show_progress=show_progress)

    logger.info(f"Index created: {len(chunks)} chunks, {embeddings.shape[1]} dimensions")

    return {
        "model_name": embedder.model_name,
        "chunks": chunks,
        "embeddings": embeddings,
        "metadata": metadata,
    }


def save_index(index_data: Dict, path: str | Path) -> None:
    """Save index to disk for caching."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "wb") as f:
        pickle.dump(index_data, f)

    logger.info(f"Index saved to {path} ({path.stat().st_size / 1024 / 1024:.2f} MB)")


def load_index(path: str | Path) -> Dict:
    """Load index from disk."""
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Index file not found: {path}")

    logger.info(f"Loading index from {path}.")

    with open(path, "rb") as f:
        index_data = pickle.load(f)

    logger.info(f"Index loaded: {len(index_data['chunks'])} chunks")

    return index_data


def retrieve_passages(
    query: str,
    index_data: Dict,
    embedder: EmbeddingModel,
    top_k: int = 2,
    min_similarity: float = 0.0,
    return_scores: bool = True,
) -> List[Dict]:
    """Retrieve most relevant chunks for query using semantic search."""
    # Encode query
    query_embedding = embedder.encode([query], show_progress=False)[0]

    # Compute cosine similarity with all chunks
    similarities = cosine_similarity(query_embedding.reshape(1, -1), index_data["embeddings"])[0]

    # Get top-k indices (sorted descending)
    top_indices = np.argsort(similarities)[::-1][:top_k]

    # Build results
    results = []
    for idx in top_indices:
        similarity = float(similarities[idx])

        # Apply minimum similarity threshold
        if similarity < min_similarity:
            continue

        result = {
            "chunk": index_data["chunks"][idx],
            "metadata": index_data["metadata"][idx].copy(),
        }

        if return_scores:
            result["similarity"] = similarity

        results.append(result)

    logger.info(f"Retrieved {len(results)} chunks (top-{top_k}, min_sim={min_similarity:.2f})")

    return results


def retrieve_with_diversity(
    query: str,
    index_data: Dict,
    embedder: EmbeddingModel,
    top_k: int = 2,
    min_similarity: float = 0.0,
    enforce_unique_sources: bool = True,
) -> List[Dict]:
    """Retrieve chunks with source diversity constraint."""
    # Get more candidates than needed
    candidates = retrieve_passages(
        query, index_data, embedder, top_k=top_k * 3, min_similarity=min_similarity
    )

    if not enforce_unique_sources:
        return candidates[:top_k]

    # Select diverse sources
    selected = []
    seen_sources = set()

    for candidate in candidates:
        source = candidate["metadata"]["source"]

        if source not in seen_sources or len(selected) < top_k:
            selected.append(candidate)
            seen_sources.add(source)

            if len(selected) >= top_k:
                break

    logger.info(f"Selected {len(selected)} chunks from {len(seen_sources)} unique sources")

    return selected


def format_passages(passages: List[Dict]) -> str:
    """Format retrieved passages for prompt injection."""
    if not passages:
        return "[No relevant guidelines retrieved]"

    formatted_parts = []

    for i, passage in enumerate(passages, 1):
        source = passage["metadata"]["source"]
        page = passage["metadata"]["page"]
        title = passage["metadata"].get("title", "Unknown")
        similarity = passage.get("similarity", 0.0)

        header = f"[Passage {i}] Source: {source}, Page {page}, Similarity: {similarity:.2f}"
        if title != "Unknown":
            header += f"\nTitle: {title}"

        formatted_parts.append(f"{header}\n{passage['chunk']}")

    return "\n\n".join(formatted_parts)


def get_index_statistics(index_data: Dict) -> Dict:
    """Get statistics about an index."""
    unique_sources = len(set(m["source"] for m in index_data["metadata"]))
    unique_docs = len(set(m.get("doc_id") for m in index_data["metadata"] if m.get("doc_id")))

    return {
        "total_chunks": len(index_data["chunks"]),
        "embedding_dimensions": index_data["embeddings"].shape[1],
        "unique_sources": unique_sources,
        "unique_documents": unique_docs,
        "model": index_data["model_name"],
        "avg_chunk_length": np.mean([len(c) for c in index_data["chunks"]]),
    }
