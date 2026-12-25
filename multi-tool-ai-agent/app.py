
import time
import re
from pathlib import Path

import streamlit as st
from langchain_core.messages import AIMessage, ToolMessage

from src.agent import build_agent


# ----------------------------------------
# PAGE CONFIGURATION
# ----------------------------------------

st.set_page_config(
    page_title="Agent Studio",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ----------------------------------------
# CUSTOM CSS
# ----------------------------------------

st.markdown("""
<style>

.block-container {
    max-width: 1150px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.hero {
    background: linear-gradient(
        135deg, #172135, #312E81
    );
    padding: 32px;
    border-radius: 20px;
    border: 1px solid #4338CA;
    margin-bottom: 25px;
}

.hero h1 {
    color: #FFFFFF;
    font-size: 42px;
    margin: 0;
}

.hero p {
    color: #CBD5E1;
    font-size: 16px;
    margin-top: 10px;
}

.hero-label {
    color: #A5B4FC;
    font-size: 12px;
    letter-spacing: 3px;
    font-weight: bold;
}

.tool-card {
    background: #172135;
    border: 1px solid #334155;
    border-radius: 16px;
    padding: 20px;
    min-height: 150px;
    margin-bottom: 15px;
}

.tool-card h3 {
    color: #E2E8F0;
    font-size: 18px;
    margin-bottom: 8px;
}

.tool-card p {
    color: #94A3B8;
    font-size: 13px;
}

[data-testid="stMetric"] {
    background: #172135;
    border: 1px solid #334155;
    border-radius: 14px;
    padding: 16px;
}

[data-testid="stChatMessage"] {
    border: 1px solid #25334A;
    border-radius: 14px;
    padding: 12px;
    margin-bottom: 10px;
}

.stButton > button {
    border-radius: 10px;
    min-height: 44px;
}

</style>
""", unsafe_allow_html=True)


# ----------------------------------------
# DATA DIRECTORY
# ----------------------------------------

DATA_DIR = Path(__file__).resolve().parent / "data"

DATA_DIR.mkdir(parents=True, exist_ok=True)


# ----------------------------------------
# SESSION STATE
# ----------------------------------------

defaults = {
    "messages": [],
    "agent_history": [],
    "total_tool_calls": 0,
    "total_queries": 0,
    "last_execution_time": 0.0,
    "pending_prompt": None,
    "tool_counts": {
        "web_search": 0,
        "calculator": 0,
        "file_reader": 0
    }
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


# ----------------------------------------
# INITIALIZE AGENT
# ----------------------------------------

@st.cache_resource
def initialize_agent():

    return build_agent()


try:

    agent = initialize_agent()

except Exception as e:

    st.error(f"Agent initialization failed: {e}")
    st.stop()


# ----------------------------------------
# HELPER FUNCTIONS
# ----------------------------------------

TOOL_NAMES = {
    "web_search": "🌐 Web Search",
    "calculator": "🧮 Calculator",
    "file_reader": "📄 File Reader"
}


def extract_text(content):

    if isinstance(content, str):
        return content

    if isinstance(content, list):

        parts = []

        for block in content:

            if isinstance(block, str):
                parts.append(block)

            elif isinstance(block, dict):

                if block.get("type") == "text":
                    parts.append(block.get("text", ""))

        return "\n".join(parts)

    return str(content)


def extract_urls(text):

    urls = re.findall(
        r'https?://[^\s<>"\]]+',
        text
    )

    cleaned = [
        url.rstrip(".,);")
        for url in urls
    ]

    return list(dict.fromkeys(cleaned))


def clear_chat():

    st.session_state.messages = []
    st.session_state.agent_history = []
    st.session_state.total_queries = 0
    st.session_state.total_tool_calls = 0
    st.session_state.last_execution_time = 0.0
    st.session_state.pending_prompt = None

    st.session_state.tool_counts = {
        "web_search": 0,
        "calculator": 0,
        "file_reader": 0
    }


def set_prompt(prompt):

    st.session_state.pending_prompt = prompt


def generate_report():

    report = [
        "# Agent Studio - Research Report",
        "",
        "Generated using LangChain and Google Gemini.",
        ""
    ]

    for message in st.session_state.messages:

        role = message["role"].capitalize()

        report.append(f"## {role}")
        report.append(message["content"])
        report.append("")

        if message.get("steps"):

            report.append("### Tool Execution")

            for step in message["steps"]:

                report.append(
                    f"- Tool: {step['tool']}"
                )

                report.append(
                    f"  - Input: {step['input']}"
                )

                report.append(
                    f"  - Observation: "
                    f"{step['observation']}"
                )

            report.append("")

        if message.get("sources"):

            report.append("### Web Sources")

            for source in message["sources"]:
                report.append(f"- {source}")

            report.append("")

    return "\n".join(report)


def display_details(message):

    steps = message.get("steps", [])

    if steps:

        with st.expander(
            f"⚡ Tool execution details ({len(steps)})"
        ):

            for index, step in enumerate(
                steps, start=1
            ):

                tool_name = TOOL_NAMES.get(
                    step["tool"],
                    step["tool"]
                )

                st.markdown(
                    f"**Step {index}: {tool_name}**"
                )

                st.caption("Tool input")

                st.json(step["input"])

                st.caption("Tool observation")

                st.code(
                    step["observation"],
                    language="text"
                )

                st.divider()

    sources = message.get("sources", [])

    if sources:

        with st.expander(
            f"🔗 Web sources ({len(sources)})"
        ):

            for index, source in enumerate(
                sources, start=1
            ):

                st.link_button(
                    f"Open source {index}",
                    source
                )

    if "execution_time" in message:

        st.caption(
            f"⏱️ Execution time: "
            f"{message['execution_time']:.2f}s"
        )


# ----------------------------------------
# SIDEBAR
# ----------------------------------------

with st.sidebar:

    st.title("🤖 Agent Studio")

    st.caption("Autonomous Multi-Tool AI Assistant")

    st.success("Agent initialized")

    st.divider()

    st.subheader("⚙️ Agent Configuration")

    st.write("**Model:** Gemini 2.5 Flash")
    st.write("**Framework:** LangChain")
    st.write("**Mode:** Autonomous Tool Calling")

    st.divider()

    st.subheader("📁 File Workspace")

    uploaded_files = st.file_uploader(
        "Upload files for analysis",
        type=["pdf", "txt", "csv", "json", "md"],
        accept_multiple_files=True
    )

    if uploaded_files:

        for uploaded_file in uploaded_files:

            filename = Path(uploaded_file.name).name

            destination = DATA_DIR / filename

            file_bytes = uploaded_file.getbuffer()

            if len(file_bytes) > 10 * 1024 * 1024:

                st.warning(
                    f"{filename} exceeds 10 MB."
                )

                continue

            if (
                not destination.exists()
                or destination.read_bytes() != file_bytes
            ):

                destination.write_bytes(file_bytes)

        st.caption("Uploaded files are available to the agent.")

    local_files = sorted([
        file.name
        for file in DATA_DIR.iterdir()
        if file.is_file()
        and file.suffix.lower() in {
            ".pdf", ".txt", ".csv", ".json", ".md"
        }
    ])

    if local_files:

        st.markdown("**Available files**")

        for filename in local_files:
            st.caption(f"📄 {filename}")

    else:

        st.info("No files available.")

    st.divider()

    st.subheader("🛠️ Tool Usage")

    for tool_name, count in (
        st.session_state.tool_counts.items()
    ):

        col1, col2 = st.columns([4, 1])

        with col1:
            st.write(TOOL_NAMES[tool_name])

        with col2:
            st.write(count)

    st.divider()

    st.button(
        "🗑️ Clear Conversation",
        use_container_width=True,
        on_click=clear_chat
    )

    st.download_button(
        label="📥 Download Research Report",
        data=generate_report(),
        file_name="agent_studio_report.md",
        mime="text/markdown",
        use_container_width=True,
        disabled=not st.session_state.messages
    )

    st.divider()

    st.caption(
        "Powered by Gemini, LangChain and Python"
    )


# ----------------------------------------
# HERO SECTION
# ----------------------------------------

st.markdown("""
<div class="hero">
    <div class="hero-label">
        AUTONOMOUS INTELLIGENCE
    </div>
    <h1>🤖 Agent Studio</h1>
    <p>
        Search the web, analyze documents,
        perform calculations and solve complex
        problems with an autonomous AI agent.
    </p>
</div>
""", unsafe_allow_html=True)


# ----------------------------------------
# PERFORMANCE METRICS
# ----------------------------------------

metric1, metric2, metric3, metric4 = st.columns(4)

metric1.metric(
    "Available Tools",
    "3"
)

metric2.metric(
    "Queries",
    st.session_state.total_queries
)

metric3.metric(
    "Tool Calls",
    st.session_state.total_tool_calls
)

metric4.metric(
    "Last Response",
    f"{st.session_state.last_execution_time:.2f}s"
)


# ----------------------------------------
# TOOL CARDS
# ----------------------------------------

st.subheader("Agent Capabilities")

tool1, tool2, tool3 = st.columns(3)

with tool1:

    st.markdown("""
    <div class="tool-card">
        <h3>🌐 Web Intelligence</h3>
        <p>
            Search the internet for current
            information, news and research.
        </p>
    </div>
    """, unsafe_allow_html=True)

with tool2:

    st.markdown("""
    <div class="tool-card">
        <h3>🧮 Smart Calculator</h3>
        <p>
            Perform accurate mathematical
            calculations using Python.
        </p>
    </div>
    """, unsafe_allow_html=True)

with tool3:

    st.markdown("""
    <div class="tool-card">
        <h3>📄 Document Analyzer</h3>
        <p>
            Read and analyze PDF, TXT,
            CSV, JSON and Markdown files.
        </p>
    </div>
    """, unsafe_allow_html=True)


# ----------------------------------------
# SUGGESTED PROMPTS
# ----------------------------------------

if not st.session_state.messages:

    st.subheader("✨ Try an example")

    prompt1, prompt2 = st.columns(2)

    with prompt1:

        st.button(
            "🌐 Research recent AI trends",
            use_container_width=True,
            on_click=set_prompt,
            args=(
                "Search the web for recent developments "
                "in generative AI with source links.",
            )
        )

        st.button(
            "📄 Analyze sample document",
            use_container_width=True,
            on_click=set_prompt,
            args=(
                "Read sample.txt and summarize "
                "the company information.",
            )
        )

    with prompt2:

        st.button(
            "🧮 Calculate GST",
            use_container_width=True,
            on_click=set_prompt,
            args=(
                "Calculate 18% GST on 45000 "
                "and give the total amount.",
            )
        )

        st.button(
            "⚡ Run multi-tool research",
            use_container_width=True,
            on_click=set_prompt,
            args=(
                "Read sample.txt, calculate total "
                "and average monthly sales, and search "
                "the web for current AI automation trends.",
            )
        )


st.divider()

st.subheader("💬 Research Workspace")


# ----------------------------------------
# DISPLAY CHAT HISTORY
# ----------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            display_details(message)


# ----------------------------------------
# USER INPUT
# ----------------------------------------

question = st.chat_input(
    "Ask your autonomous AI agent anything..."
)

if st.session_state.pending_prompt:

    question = st.session_state.pending_prompt

    st.session_state.pending_prompt = None


# ----------------------------------------
# AGENT EXECUTION
# ----------------------------------------

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):

        st.markdown(question)

    with st.chat_message("assistant"):

        start_time = time.perf_counter()

        steps = []
        sources = []
        pending_calls = {}
        final_state = None
        final_answer = ""

        messages = (
            st.session_state.agent_history
            + [{
                "role": "user",
                "content": question
            }]
        )

        processed = len(messages)

        status = st.status(
            "🤖 Agent is processing your request...",
            expanded=True
        )

        try:

            for state in agent.stream(
                {"messages": messages},
                config={"recursion_limit": 25},
                stream_mode="values"
            ):

                final_state = state

                new_messages = (
                    state["messages"][processed:]
                )

                for message in new_messages:

                    # AI SELECTS A TOOL

                    if isinstance(message, AIMessage):

                        if message.tool_calls:

                            for call in message.tool_calls:

                                tool_name = call["name"]

                                display_name = TOOL_NAMES.get(
                                    tool_name,
                                    tool_name
                                )

                                step = {
                                    "tool": tool_name,
                                    "input": call["args"],
                                    "observation": ""
                                }

                                steps.append(step)

                                pending_calls[
                                    call["id"]
                                ] = step

                                status.write(
                                    f"⚡ Invoking {display_name}"
                                )

                                status.json(call["args"])

                        else:

                            final_answer = extract_text(
                                message.content
                            )

                    # TOOL RETURNS A RESULT

                    elif isinstance(message, ToolMessage):

                        observation = extract_text(
                            message.content
                        )

                        step = pending_calls.get(
                            message.tool_call_id
                        )

                        if step is not None:

                            step["observation"] = observation

                        tool_name = message.name or (
                            step["tool"] if step else "unknown"
                        )

                        if tool_name == "web_search":

                            sources.extend(
                                extract_urls(observation)
                            )

                        status.write(
                            f"📥 Result received: "
                            f"{TOOL_NAMES.get(tool_name, tool_name)}"
                        )

                        status.code(
                            observation[:500],
                            language="text"
                        )

                processed = len(state["messages"])

            if not final_answer:

                final_answer = (
                    "The agent did not return a final answer. "
                    "Please try again."
                )

            execution_time = (
                time.perf_counter() - start_time
            )

            status.update(
                label=(
                    f"Completed in {execution_time:.2f}s "
                    f"· {len(steps)} tool calls"
                ),
                state="complete",
                expanded=False
            )

            if final_state is not None:

                st.session_state.agent_history = (
                    final_state["messages"]
                )

            st.session_state.total_queries += 1

            st.session_state.total_tool_calls += len(steps)

            st.session_state.last_execution_time = (
                execution_time
            )

            for step in steps:

                tool_name = step["tool"]

                if tool_name in st.session_state.tool_counts:

                    st.session_state.tool_counts[
                        tool_name
                    ] += 1

            assistant_message = {
                "role": "assistant",
                "content": final_answer,
                "steps": steps,
                "sources": list(dict.fromkeys(sources)),
                "execution_time": execution_time
            }

            st.session_state.messages.append(
                assistant_message
            )

            st.rerun()

        except Exception as e:

            status.update(
                label="Agent execution failed",
                state="error",
                expanded=True
            )

            st.error(f"Error: {str(e)}")

            st.session_state.messages.pop()


# ----------------------------------------
# FOOTER
# ----------------------------------------

st.divider()

st.caption(
    "Agent Studio | Autonomous Multi-Tool AI Agent "
    "| Built with Python, LangChain, Gemini and Streamlit"
)