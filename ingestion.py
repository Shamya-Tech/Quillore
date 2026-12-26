
import os
import hashlib
import ollama
import chromadb
import pymupdf

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(name="quillore_notes")


def get_file_hash(file_path):
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def ingest_pdf(pdf_path, source_name=None):
    if not os.path.isfile(pdf_path):
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    if source_name is None:
        source_name = os.path.basename(pdf_path)

    absolute_pdf_path = os.path.abspath(pdf_path)
    file_hash = get_file_hash(pdf_path)

    existing = collection.get(
        where={"document_id": file_hash},
        include=["metadatas"]
    )

    if existing["ids"]:
        # Update paths for existing chunks instead of adding duplicates.
        for start in range(0, len(existing["ids"]), 500):
            ids = existing["ids"][start:start + 500]
            metadatas = existing["metadatas"][start:start + 500]

            for metadata in metadatas:
                metadata = metadata or {}
                metadata["source"] = source_name
                metadata["document_id"] = file_hash
                metadata["pdf_path"] = absolute_pdf_path

            collection.update(ids=ids, metadatas=metadatas)

        return f"{source_name} is already indexed; PDF paths updated."

    documents = []
    metadatas = []
    ids = []

    with pymupdf.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            page_text = page.get_text("text").strip()

            if not page_text:
                continue

            chunk_size = 1000
            overlap = 150
            start = 0
            chunk_number = 0

            while start < len(page_text):
                chunk = page_text[start:start + chunk_size].strip()

                if chunk:
                    documents.append(chunk)
                    metadatas.append({
                        "source": source_name,
                        "page": page_number,
                        "document_id": file_hash,
                        "pdf_path": absolute_pdf_path
                    })
                    ids.append(
                        f"{file_hash}_{page_number}_{chunk_number}"
                    )
                    chunk_number += 1

                if start + chunk_size >= len(page_text):
                    break

                start += chunk_size - overlap

    if not documents:
        return f"No extractable text found in {source_name}."

    response = ollama.embed(
        model="nomic-embed-text",
        input=documents
    )

    collection.add(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=response["embeddings"]
    )

    return (
        f"Successfully indexed {source_name}: "
        f"{len(documents)} text chunks added."
    )


def get_indexed_documents():
    """Return indexed PDFs as a dictionary: document_id -> filename."""
    results = collection.get(include=["metadatas"])

    documents = {}

    for metadata in results["metadatas"]:
        metadata = metadata or {}
        document_id = metadata.get("document_id")
        source = metadata.get("source", "Unknown PDF")

        if document_id:
            documents[document_id] = source

    return documents

def remove_pdf(source_name):
    """Remove indexed chunks belonging to a PDF source name."""
    results = collection.get(
        where={"source": source_name},
        include=["metadatas"]
    )

    if not results["ids"]:
        return f"No indexed chunks found for {source_name}."

    collection.delete(ids=results["ids"])
    return f"Removed {len(results['ids'])} chunks for {source_name}."


if __name__ == "__main__":
    print("Quillore ingestion module loaded.")
    print(f"Collection: {collection.name}")
    print(f"Existing indexed chunks: {collection.count()}")