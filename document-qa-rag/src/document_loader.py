
from pathlib import Path
from pypdf import PdfReader
from langchain_core.documents import Document

def load_document(file_path):
    path = Path(file_path)
    documents = []

    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))

        for page_number, page in enumerate(reader.pages):
            text = page.extract_text() or ""

            if text.strip():
                documents.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": str(path),
                            "page": page_number + 1
                        }
                    )
                )

    elif path.suffix.lower() == ".txt":
        text = path.read_text(encoding="utf-8")

        documents.append(
            Document(
                page_content=text,
                metadata={"source": str(path)}
            )
        )

    else:
        raise ValueError("Unsupported file format")

    return documents