
from langchain_core.messages import AIMessage, ToolMessage

from src.agent import build_agent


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


def main():

    print("=" * 60)
    print("       MULTI-TOOL AUTONOMOUS AI AGENT")
    print("=" * 60)

    print("\nAvailable tools:")
    print("1. Web Search")
    print("2. Math Calculator")
    print("3. Local File Reader")

    print("\nType 'exit' to close the application.")
    print("Type 'clear' to reset conversation history.")

    try:
        agent = build_agent()

    except Exception as e:
        print(f"Initialization error: {e}")
        return

    history = []

    while True:

        try:

            question = input("\nYou: ").strip()

            if question.lower() in ["exit", "quit"]:
                print("\nGoodbye!")
                break

            if question.lower() == "clear":
                history = []
                print("\nConversation history cleared.")
                continue

            if not question:
                continue

            messages = history + [
                {
                    "role": "user",
                    "content": question
                }
            ]

            print("\nAgent is processing your request...\n")

            final_state = None
            processed = len(messages)

            for state in agent.stream(
                {"messages": messages},
                config={"recursion_limit": 25},
                stream_mode="values"
            ):

                final_state = state

                new_messages = state["messages"][processed:]

                for message in new_messages:

                    if isinstance(message, AIMessage):

                        if message.tool_calls:

                            for call in message.tool_calls:

                                print(
                                    f"[Action] Tool: {call['name']}"
                                )

                                print(
                                    f"[Input] {call['args']}"
                                )

                        else:

                            answer = extract_text(
                                message.content
                            )

                            if answer:
                                print("\n" + "=" * 60)
                                print("FINAL ANSWER")
                                print("=" * 60)
                                print(answer)

                    elif isinstance(message, ToolMessage):

                        observation = extract_text(
                            message.content
                        )

                        print(
                            f"\n[Observation] {message.name}"
                        )

                        print(observation[:800])

                        if len(observation) > 800:
                            print("...")

                        print("-" * 60)

                processed = len(state["messages"])

            if final_state is not None:
                history = final_state["messages"]

        except KeyboardInterrupt:
            print("\nApplication closed.")
            break

        except Exception as e:
            print(f"\nError: {str(e)}")


if __name__ == "__main__":
    main()