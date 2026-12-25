
from pathlib import Path

from pypdf import PdfReader
from langchain_core.tools import tool


DATA_DIR = (
    Path(__file__).resolve().parents[2] / "data"
).resolve()

MAX_FILE_SIZE = 10 * 1024 * 1024
MAX_CHARACTERS = 15000


@tool
def file_reader(filename: str) -> str:
    """Read a local PDF, TXT, CSV, JSON or Markdown
    file from the project's data directory.
    Provide the filename, for example sample.txt."""

    try:

        file_path = (DATA_DIR / filename).resolve()

        if not file_path.is_relative_to(DATA_DIR):
            return "Access denied. Use files inside data/ only."

        if not file_path.is_file():
            return f"File not found: {filename}"

        if file_path.stat().st_size > MAX_FILE_SIZE:
            return "File is too large. Maximum size is 10 MB."

        extension = file_path.suffix.lower()

        if extension == ".pdf":

            reader = PdfReader(file_path)

            pages = []

            for index, page in enumerate(
                reader.pages, start=1
            ):

                text = page.extract_text() or ""

                pages.append(
                    f"Page {index}:\n{text}"
                )

                if sum(len(p) for p in pages) >= MAX_CHARACTERS:
                    break

            content = "\n\n".join(pages)

        elif extension in [
            ".txt", ".csv", ".json", ".md"
        ]:

            with open(
                file_path,
                "r",
                encoding="utf-8",
                errors="replace"
            ) as file:

                content = file.read(MAX_CHARACTERS + 1)

        else:
            return f"Unsupported file type: {extension}"

        if not content.strip():
            return "No readable text found in the file."

        truncated = len(content) > MAX_CHARACTERS

        content = content[:MAX_CHARACTERS]

        if truncated:
            content += "\n[Content truncated]"

        return (
            f"Filename: {file_path.name}\n\n"
            f"Content:\n{content}"
        )

    except Exception as e:
        return f"File reading error: {str(e)}"