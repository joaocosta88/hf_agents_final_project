"""Talk with the agent in the terminal. app.py is the entry point for the course certification."""
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, MessagesState, StateGraph

import agent
from prompts import CHAT_PROMPT


def assistant(state):
    return {"messages": [agent.chat_with_tools.invoke([SystemMessage(CHAT_PROMPT)] + state["messages"])]}


def after_assistant(state):
    last = state["messages"][-1]
    # pause_turn: anthropic paused a long search/fetch, send it back and it carries on
    if last.response_metadata.get("finish_reason") == "pause_turn":
        return "assistant"
    return "tools" if last.tool_calls else END


g = StateGraph(MessagesState)
g.add_node("assistant", assistant)
g.add_node("tools", agent.tool_node)
g.add_edge(START, "assistant")
g.add_conditional_edges("assistant", after_assistant, ["tools", "assistant", END])
g.add_edge("tools", "assistant")
graph = g.compile()


def reply(history, text):
    """Runs one turn, printing as it goes, and returns the history including that turn."""
    messages = history + [HumanMessage(text)]
    state = {"messages": messages}
    config = {"recursion_limit": 2 * agent.MAX_STEPS}
    for mode, data in graph.stream(state, config, stream_mode=["updates", "values"]):
        if mode == "values":
            messages = data["messages"]
        elif "assistant" in data:
            msg = data["assistant"]["messages"][-1]
            if msg.text:
                print(f"\nagent> {msg.text}", flush=True)
            for c in msg.tool_calls:
                agent.log(f"  tool: {c['name']} {c['args']}", 150)
    return messages


def main():
    print("Ask anything. Type 'exit' or press Ctrl-D to quit.")
    history = []
    while True:
        try:
            text = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if text in ("exit", "quit"):
            break
        if not text:
            continue
        try:
            history = reply(history, text)
        except KeyboardInterrupt:
            print("\nInterrupted.")
        except Exception as e:
            # history is left as it was, so a half finished turn can't break the next one
            print(f"\nError: {e}")


if __name__ == "__main__":
    main()
