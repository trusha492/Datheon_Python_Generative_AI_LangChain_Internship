
import uuid
from pathlib import Path
from functools import lru_cache

from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from src.storage import DATA_DIR, save_snapshot, get_workspace
from src.llm import build_history, extract_text


MAX_FILE_SIZE = 10 * 1024 * 1024

ALLOWED_TYPES = {
    ".pdf", ".txt", ".csv", ".json", ".md"
}


@lru_cache(maxsize=1)
def get_embeddings():

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )


def load_document(file_path):

    documents = []

    path = Path(file_path)

    if path.suffix.lower() == ".pdf":

        reader = PdfReader(path)

        for page_number, page in enumerate(reader.pages, start=1):

            text = page.extract_text() or ""

            if text.strip():

                documents.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": path.name,
                            "page": page_number
                        }
                    )
                )

    else:

        text = path.read_text(
            encoding="utf-8-sig",
            errors="replace"
        )

        if text.strip():

            documents.append(
                Document(
                    page_content=text,
                    metadata={"source": path.name}
                )
            )

    if not documents:
        raise ValueError(f"No readable text in {path.name}")

    return documents


def process_documents(chat_id, uploaded_files):

    snapshot = uuid.uuid4().hex

    base_path = (
        DATA_DIR / "workspaces"
        / chat_id / snapshot
    )

    files_path = base_path / "files"

    files_path.mkdir(parents=True, exist_ok=True)

    all_documents = []
    filenames = []

    for uploaded_file in uploaded_files:

        filename = Path(uploaded_file.name).name

        content = uploaded_file.getvalue()

        if Path(filename).suffix.lower() not in ALLOWED_TYPES:
            raise ValueError("Unsupported file type.")

        if filename in filenames:
            raise ValueError(f"Duplicate filename: {filename}")

        if not content or len(content) > MAX_FILE_SIZE:
            raise ValueError(f"Empty or oversized file: {filename}")

        file_path = files_path / filename

        file_path.write_bytes(content)

        all_documents.extend(
            load_document(file_path)
        )

        filenames.append(filename)

        if sum(len(d.page_content) for d in all_documents) > 2000000:
            raise ValueError("Document text limit exceeded.")

    if not all_documents:
        raise ValueError("No readable documents uploaded.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=120
    )

    chunks = splitter.split_documents(all_documents)

    Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        persist_directory=str(base_path / "chroma"),
        collection_name="documents"
    )

    save_snapshot(chat_id, snapshot, filenames)

    return len(chunks)


def retrieve_context(llm, chat, history, question):

    if not chat["snapshot"]:
        raise ValueError("Please process documents first.")

    search_question = question

    # Rewrite follow-up questions for better retrieval.

    if history:

        response = llm.invoke([
            SystemMessage(
                content=(
                    "Rewrite the latest question as a standalone "
                    "search query using the conversation history. "
                    "Do not answer it. Return only the rewritten query."
                )
            ),
            *build_history(history),
            HumanMessage(content=question)
        ])

        search_question = (
            extract_text(response).strip() or question
        )

    db_path = get_workspace(chat).parent / "chroma"

    vector_store = Chroma(
        persist_directory=str(db_path),
        embedding_function=get_embeddings(),
        collection_name="documents"
    )

    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 5}
    )

    documents = retriever.invoke(search_question)

    context_parts = []
    sources = []

    for index, doc in enumerate(documents, start=1):

        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page")

        context_parts.append(
            f"[Source {index}]\n"
            f"File: {source}\n"
            f"Page: {page or 'N/A'}\n"
            f"Content: {doc.page_content}"
        )

        sources.append({
            "id": index,
            "source": source,
            "page": page,
            "content": doc.page_content
        })

    context = "\n\n".join(context_parts)

    return context, sources
