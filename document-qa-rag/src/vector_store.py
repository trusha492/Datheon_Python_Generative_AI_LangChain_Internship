
import os
import hashlib

from langchain_chroma import Chroma
from src.embeddings import get_embeddings

DB_PATH = "data/chroma_db"
COLLECTION_NAME = "document_collection"


def get_vector_store():

    os.makedirs(DB_PATH, exist_ok=True)

    return Chroma(
        persist_directory=DB_PATH,
        embedding_function=get_embeddings(),
        collection_name=COLLECTION_NAME
    )


def create_vector_store(chunks):

    vector_store = get_vector_store()

    ids = []

    for index, chunk in enumerate(chunks):

        source = chunk.metadata.get("source", "unknown")
        content = chunk.page_content

        unique_text = (
            source
            + str(chunk.metadata.get("page", 1))
            + str(index)
            + content
        )

        chunk_id = hashlib.sha256(
            unique_text.encode("utf-8")
        ).hexdigest()

        ids.append(chunk_id)

    vector_store.add_documents(
        documents=chunks,
        ids=ids
    )

    return vector_store


def load_vector_store():

    return get_vector_store()
