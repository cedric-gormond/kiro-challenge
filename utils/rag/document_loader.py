"""Simplified document loader for local PDFs only."""

import logging
from pathlib import Path
from typing import List

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)


def load_local_pdfs(pdf_dir: Path) -> List[Document]:
    """Load all PDF files from a local directory."""
    pdf_dir = Path(pdf_dir)

    if not pdf_dir.exists():
        raise FileNotFoundError(f"PDF directory not found: {pdf_dir}")

    # Find all PDF files
    pdf_files = sorted(pdf_dir.glob("*.pdf"))

    if not pdf_files:
        raise ValueError(f"No PDF files found in {pdf_dir}")

    logger.info(f"Found {len(pdf_files)} PDF files in {pdf_dir}")

    all_documents: List[Document] = []

    for pdf_path in pdf_files:
        try:
            logger.info(f"Loading: {pdf_path.name}")

            # Load PDF
            loader = PyPDFLoader(str(pdf_path))
            documents = loader.load()

            # Add metadata
            for doc in documents:
                if len(doc.page_content.strip()) > 100:  # Filter very short pages
                    doc.metadata.update(
                        {
                            "source": pdf_path.stem,  # Filename without extension
                            "filename": pdf_path.name,
                            "filepath": str(pdf_path),
                            "title": pdf_path.stem.replace("_", " "),
                        }
                    )
                    all_documents.append(doc)

            logger.info(f"  Loaded {len(documents)} pages")

        except Exception as e:
            logger.warning(f"  Failed to load {pdf_path.name}: {e}")
            continue

    logger.info(f"\nTotal: {len(all_documents)} pages from {len(pdf_files)} PDFs")
    return all_documents


def chunk_documents(
    documents: List[Document],
    chunk_size: int,
    chunk_overlap: int | float,
) -> List[Document]:
    """Split documents into smaller chunks for embedding."""
    overlap = int(chunk_size * chunk_overlap) if isinstance(chunk_overlap, float) else chunk_overlap
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
    )

    chunks: List[Document] = []

    for doc in documents:
        splits = text_splitter.split_text(doc.page_content)

        for i, text in enumerate(splits):
            # Skip very short chunks
            if len(text.strip()) < 50:
                continue

            chunks.append(
                Document(
                    page_content=text,
                    metadata={
                        **doc.metadata,
                        "chunk_id": f"{doc.metadata['source']}_chunk_{i}",
                    },
                )
            )

    logger.info(f"Created {len(chunks)} chunks from {len(documents)} pages")
    return chunks


def load_and_chunk_local_pdfs(
    pdf_dir: str | Path,
    chunk_size: int,
    chunk_overlap: int | float,
) -> List[Document]:
    """Load PDFs from directory and chunk in one step."""
    documents = load_local_pdfs(Path(pdf_dir))
    return chunk_documents(documents, chunk_size, chunk_overlap)


def documents_to_dicts(documents: List[Document]) -> List[dict]:
    """Convert LangChain Documents to simple dictionaries."""
    return [
        {
            "text": doc.page_content,
            "chunk_id": doc.metadata.get("chunk_id", ""),
            "source": doc.metadata.get("source", ""),
            "filename": doc.metadata.get("filename", ""),
            "page": doc.metadata.get("page", 0),
            "title": doc.metadata.get("title", ""),
        }
        for doc in documents
    ]
