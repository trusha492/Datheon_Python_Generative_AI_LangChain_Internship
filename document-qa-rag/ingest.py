
from pathlib import Path

from src.document_loader import load_document
from src.text_splitter import split_documents
from src.vector_store import create_vector_store

DATA_PATH = "data/documents"

def ingest_documents():

    all_documents = []

    for file_path in Path(DATA_PATH).iterdir():

        if file_path.suffix.lower() in [".pdf", ".txt"]:

            print(f"Loading: {file_path.name}")

            documents = load_document(file_path)
            all_documents.extend(documents)

    if not all_documents:
        print("No documents found.")
        return

    print("Splitting documents...")

    chunks = split_documents(all_documents)

    print(f"Total chunks: {len(chunks)}")

    print("Creating vector embeddings...")

    create_vector_store(chunks)

    print("Documents successfully stored in ChromaDB!")

if __name__ == "__main__":
    ingest_documents()