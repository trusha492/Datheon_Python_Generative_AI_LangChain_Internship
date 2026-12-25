
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    SystemMessage
)

ROOT = Path(__file__).resolve().parents[1]

load_dotenv(ROOT / ".env", override=True)


def get_llm():

    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise ValueError("GOOGLE_API_KEY not found in .env")

    return ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        google_api_key=api_key,
        temperature=0.2,
        max_retries=1
    )


def extract_text(message):

    content = message.content

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        return "".join(
            block if isinstance(block, str)
            else block.get("text", "")
            if isinstance(block, dict)
            and block.get("type") == "text"
            and not block.get("thought")
            else ""
            for block in content
        )

    return ""


def build_history(history):

    messages = []

    for message in history[-12:]:

        if message["role"] == "user":
            messages.append(
                HumanMessage(content=message["content"])
            )

        else:
            messages.append(
                AIMessage(content=message["content"])
            )

    return messages


def stream_answer(llm, system_prompt, history, question):

    messages = [
        SystemMessage(content=system_prompt),
        *build_history(history),
        HumanMessage(content=question)
    ]

    for chunk in llm.stream(messages):

        text = extract_text(chunk)

        if text:
            yield text