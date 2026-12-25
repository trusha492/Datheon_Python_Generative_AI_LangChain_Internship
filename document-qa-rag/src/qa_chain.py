
import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

from src.retriever import get_retriever

load_dotenv(override=True)


def answer_question(question, chat_history=None):

    chat_history = chat_history or []

    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise ValueError("GOOGLE_API_KEY not found in .env")

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0,
        google_api_key=api_key
    )

    # Step 1: Understand follow-up questions

    history_text = ""

    for message in chat_history[-10:]:
        role = message.get("role", "user")
        content = message.get("content", "")

        history_text += f"{role}: {content}\n"

    if history_text.strip():

        rewrite_prompt = ChatPromptTemplate.from_template("""
        Rewrite the latest question as a standalone question.

        Use the conversation history to understand references
        such as "it", "that document", "they", or "what about this?"

        Do not answer the question.

        Conversation history:
        {history}

        Latest question:
        {question}

        Standalone question:
        """)

        rewrite_chain = rewrite_prompt | llm

        rewritten = rewrite_chain.invoke({
            "history": history_text,
            "question": question
        })

        search_question = rewritten.content

        if not isinstance(search_question, str):
            search_question = question

    else:
        search_question = question

    # Step 2: Retrieve relevant documents

    retriever = get_retriever()

    relevant_docs = retriever.invoke(search_question)

    # Step 3: Build context with source labels

    context_parts = []
    sources = []

    for index, doc in enumerate(relevant_docs, start=1):

        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "Unknown")

        context_parts.append(
            f"""
            [Source {index}]
            Filename: {source}
            Page: {page}

            Content:
            {doc.page_content}
            """
        )

        sources.append({
            "source_id": index,
            "source": source,
            "page": page,
            "content": doc.page_content
        })

    context = "\n\n".join(context_parts)

    # Step 4: Generate answer

    answer_prompt = ChatPromptTemplate.from_template("""
    You are a document question-answering assistant.

    Answer using ONLY the supplied document context.

    Rules:
    1. Do not invent information.
    2. If the answer is not in the context, say:
       "The answer is not available in the uploaded documents."
    3. Use the conversation history to understand follow-up questions.
    4. Do not use conversation history as factual evidence.
    5. Cite sources using [Source 1], [Source 2], etc.
    6. Only cite sources that support your answer.

    Conversation history:
    {history}

    Document context:
    {context}

    Current question:
    {question}

    Answer:
    """)

    chain = answer_prompt | llm

    response = chain.invoke({
        "history": history_text,
        "context": context,
        "question": question
    })

    return response.content, sources
