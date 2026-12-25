
import os
import streamlit as st

from dotenv import load_dotenv

from src.document_loader import load_document
from src.text_splitter import split_documents
from src.vector_store import create_vector_store
from src.qa_chain import answer_question

load_dotenv(override=True)

os.makedirs("data/documents", exist_ok=True)

st.set_page_config(
    page_title="Document AI Assistant",
    page_icon="📚",
    layout="wide"
)

# ---------------- SESSION STATE ----------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "processed_files" not in st.session_state:
    st.session_state.processed_files = set()


# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

/* Sidebar background */
[data-testid="stSidebar"] {
    background-color: #f1f5f9;
}

/* Sidebar normal text */
[data-testid="stSidebar"] {
    color: #1e293b;
}

/* File uploader container */
[data-testid="stSidebar"] [data-testid="stFileUploader"] section {
    background-color: #ffffff !important;
    border: 2px dashed #94a3b8 !important;
    border-radius: 12px;
}

/* Upload button */
[data-testid="stSidebar"] [data-testid="stFileUploader"] button {
    background-color: #2563eb !important;
    color: #ffffff !important;
    border: none !important;
}

/* Upload button text and icon */
[data-testid="stSidebar"] [data-testid="stFileUploader"] button * {
    color: #ffffff !important;
    fill: #ffffff !important;
}

/* File uploader instructions */
[data-testid="stSidebar"] [data-testid="stFileUploader"] small {
    color: #475569 !important;
}

/* Sidebar buttons */
[data-testid="stSidebar"] .stButton button {
    background-color: #292524 !important;
    color: #ffffff !important;
}

[data-testid="stSidebar"] .stButton button p {
    color: #ffffff !important;
}

</style>
""", unsafe_allow_html=True)


# ---------------- HEADER ----------------

st.title("📚 Document AI Assistant")

st.caption(
    "Upload your documents and ask questions using Gemini AI."
)

st.divider()


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.header("📂 Document Manager")

    uploaded_files = st.file_uploader(
        "Upload PDF or TXT files",
        type=["pdf", "txt"],
        accept_multiple_files=True
    )

    if st.button(
        "⚙️ Process Documents",
        use_container_width=True
    ):

        if not uploaded_files:

            st.warning("Please upload at least one document.")

        else:

            all_chunks = []
            new_files = []

            progress = st.progress(0)

            try:

                for index, uploaded_file in enumerate(uploaded_files):

                    filename = uploaded_file.name

                    if filename in st.session_state.processed_files:
                        continue

                    file_path = os.path.join(
                        "data/documents",
                        filename
                    )

                    with open(file_path, "wb") as file:
                        file.write(uploaded_file.getbuffer())

                    documents = load_document(file_path)

                    if documents:

                        chunks = split_documents(documents)

                        all_chunks.extend(chunks)
                        new_files.append(filename)

                    else:
                        st.warning(
                            f"No readable text found in {filename}"
                        )

                    progress.progress(
                        (index + 1) / len(uploaded_files)
                    )

                if all_chunks:

                    create_vector_store(all_chunks)

                    st.session_state.processed_files.update(
                        new_files
                    )

                    st.success(
                        f"Successfully processed {len(new_files)} document(s) "
                        f"and {len(all_chunks)} chunks!"
                    )

                elif not new_files:
                    st.info("These documents have already been processed.")

                else:
                    st.warning("No text chunks were created.")

            except Exception as error:
                st.error(f"Processing failed: {error}")

    st.divider()

    st.subheader("📄 Uploaded Documents")

    if st.session_state.processed_files:

        for filename in sorted(st.session_state.processed_files):
            st.write(f"📄 {filename}")

    else:
        st.caption("No documents processed yet.")

    st.divider()

    if st.button(
        "🗑️ Clear Chat History",
        use_container_width=True
    ):

        st.session_state.messages = []
        st.rerun()

    st.caption("Your documents remain stored in ChromaDB.")


# ---------------- CHAT HISTORY ----------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            sources = message.get("sources", [])

            if sources:

                with st.expander("📚 View Sources"):

                    for source in sources:

                        st.markdown(
                            f"**Source:** {source['source']}"
                        )

                        st.markdown(
                            f"**Page:** {source['page']}"
                        )

                        st.caption(
                            source["content"][:400] + "..."
                            if len(source["content"]) > 400
                            else source["content"]
                        )

                        st.divider()


# ---------------- CHAT INPUT ----------------

question = st.chat_input(
    "Ask a question about your documents..."
)

if question:

    # Show user question

    with st.chat_message("user"):
        st.markdown(question)

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    # Get previous conversation history

    history = st.session_state.messages[:-1]

    try:

        with st.chat_message("assistant"):

            with st.spinner("Searching documents and generating answer..."):

                answer, sources = answer_question(
                    question,
                    history
                )

            st.markdown(answer)

            if sources:

                with st.expander("📚 View Sources"):

                    for source in sources:

                        st.markdown(
                            f"**Source:** {source['source']}"
                        )

                        st.markdown(
                            f"**Page:** {source['page']}"
                        )

                        st.caption(
                            source["content"][:400] + "..."
                            if len(source["content"]) > 400
                            else source["content"]
                        )

                        st.divider()

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": sources
            })

    except Exception as error:

        st.error(f"Error: {error}")

        # Remove the unanswered question from chat history
        st.session_state.messages.pop()

