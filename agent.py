import re
import time
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from attachments import attachment_content
from prompts import REVIEW_PROMPT, SYSTEM_PROMPT
from tools.chess_move import chess_best_move
from tools.python_runner import run_python
from tools.web.fetch import web_fetch
from tools.web.search import web_search
from tools.wikipedia.page import wikipedia_page
from tools.wikipedia.search import wikipedia_search
from tools.youtube import youtube_transcript

load_dotenv()

MAX_STEPS = 25

local_tools = [chess_best_move, run_python, wikipedia_page, wikipedia_search, youtube_transcript]
server_tools = [web_search, web_fetch]  # run on Anthropic's side, so not part of the ToolNode
opts = dict(model="claude-sonnet-5-5", timeout=180, max_retries=2,
            betas=["server-side-fallback-2026-07-01"], model_kwargs={"fallbacks": "default"})

# chat agent
chat = ChatAnthropic(max_tokens=16000, reuse_last_container=True, **opts)  # container reuse is for paused web_fetch
chat_with_tools = chat.bind_tools(server_tools + local_tools)

# reviewer agent 
reviewer = ChatAnthropic(max_tokens=8000, **opts)

# tools
tool_node = ToolNode(local_tools, handle_tool_errors=True)


# cap logs
def log(s, n=400):
    s = " ".join(str(s).split())
    print(s[:n] + "(...)" if len(s) > n else s, flush=True)


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    task_id: str
    file_name: str
    steps: int
    reminded: bool
    reviewed: bool
    final_answer: str


def load_file(state):
    if not state["file_name"]:
        return {}
    q = state["messages"][0]
    content = [{"type": "text", "text": q.content}] + attachment_content(state["task_id"], state["file_name"])
    return {"messages": [HumanMessage(content=content, id=q.id)]}  # same id so it replaces the question


def assistant(state):
    step = state["steps"] + 1
    t = time.time()
    resp = chat_with_tools.invoke([SystemMessage(SYSTEM_PROMPT)] + state["messages"])

    # logging only
    log(f"  [{step}/{MAX_STEPS}] {time.time() - t:.0f}s  {resp.text}")
    for c in resp.tool_calls:
        log(f"    tool: {c['name']} {c['args']}")
    # server tools do not appear inside resp.tool_calls
    for b in resp.content if isinstance(resp.content, list) else []:
        if b.get("type") == "server_tool_use":
            log(f"    server tool: {b['name']} {b['input']}")
            
    return {"messages": [resp], "steps": step}


def after_assistant(state):
    last = state["messages"][-1]
    done = state["steps"] >= MAX_STEPS
    # pause_turn: anthropic paused a long search/fetch, just send it back and it carries on
    if last.response_metadata.get("finish_reason") == "pause_turn":
        return "finalize" if done else "assistant"
    if last.tool_calls:
        return "force_answer" if done else "tools"
    return "finalize"


def tools(state):
    out = tool_node.invoke(state)
    for m in out["messages"]:
        log(f"    -> {m.name}: {m.content}", 300)
    return out


def force_answer(state):
    msgs = state["messages"]
    # every tool_use needs a tool_result or the API complains
    new = [ToolMessage("Not run: out of steps.", tool_call_id=c["id"]) for c in msgs[-1].tool_calls]
    new.append(HumanMessage("You are out of steps. Do not call any more tools. "
                            "Give your best answer now, ending with FINAL ANSWER: <answer>"))
    resp = chat_with_tools.invoke([SystemMessage(SYSTEM_PROMPT)] + msgs + new)
    return {"messages": new + [resp]}


def clean_answer(text):
    lines = text.strip().splitlines()
    if not lines:
        return ""
    ans = lines[0].strip(" *`\"'").rstrip(".").strip(" *`\"'")  # **42**. -> 42
    if re.fullmatch(r"\d{1,3}(,\d{3})+", ans):
        ans = ans.replace(",", "")
    return ans


def finalize(state):
    text = state["messages"][-1].text
    if "FINAL ANSWER:" in text:
        ans = clean_answer(text.split("FINAL ANSWER:")[-1])
        log(f"  answer: {ans!r}")
        return {"final_answer": ans}
    if not state["reminded"] and state["steps"] < MAX_STEPS:
        return {"reminded": True, "messages": [HumanMessage(
            "Your reply has no final answer line. Finish with exactly: FINAL ANSWER: <answer>")]}
    # still nothing, take the last line and hope
    return {"final_answer": clean_answer(text.strip().splitlines()[-1] if text.strip() else "")}


def after_finalize(state):
    if not state["final_answer"]:
        return "assistant"
    if state["reviewed"] or state["steps"] >= MAX_STEPS:
        return END
    return "review"


def run_log(messages):
    out = []
    for m in messages[1:]:
        if isinstance(m, ToolMessage):
            out.append(f"Tool result: {m.content}")
        elif isinstance(m, HumanMessage):
            out.append(f"Note to assistant: {m.content}")
        elif isinstance(m, AIMessage):
            if m.text:
                out.append(f"Assistant: {m.text}")
            for b in m.content if isinstance(m.content, list) else []:
                if b["type"] in ("tool_use", "server_tool_use"):
                    out.append(f"Tool call: {b['name']} {str(b['input'])[:500]}")
                elif b["type"] == "web_search_tool_result" and isinstance(b["content"], list):
                    out.append("Search results: " + ", ".join(r["url"] for r in b["content"]))
    return "\n".join(out)


def review(state):
    q = state["messages"][0].content
    if isinstance(q, str):
        q = [{"type": "text", "text": q}]
    q = q + [{"type": "text", "text": f"How the answer was found:\n{run_log(state['messages'])}\n\n"
                                      f"Proposed answer: {state['final_answer']}"}]
    verdict = reviewer.invoke([SystemMessage(REVIEW_PROMPT), HumanMessage(content=q)]).text
    log(f"  review: {verdict}", 2000)
    if "VERDICT: REVISE" not in verdict:
        return {"reviewed": True}
    feedback = verdict.split("FEEDBACK:")[-1].strip()
    return {"reviewed": True, "final_answer": "", "messages": [HumanMessage(
        f"A reviewer checked your answer and found a problem:\n{feedback}\n\n"
        "Check this, using tools if needed, then give the FINAL ANSWER again: "
        "a corrected one, or the same one if the evidence supports it.")]}


def after_review(state):
    return END if state["final_answer"] else "assistant"


g = StateGraph(AgentState)
for fn in (load_file, assistant, tools, force_answer, finalize, review):
    g.add_node(fn)
g.add_edge(START, "load_file")
g.add_edge("load_file", "assistant")
g.add_conditional_edges("assistant", after_assistant, ["tools", "assistant", "force_answer", "finalize"])
g.add_edge("tools", "assistant")
g.add_edge("force_answer", "finalize")
g.add_conditional_edges("finalize", after_finalize, ["assistant", "review", END])
g.add_conditional_edges("review", after_review, ["assistant", END])
alfred = g.compile()


class StateGraphAgent:
    def __call__(self, question, task_id="", file_name=""):
        log(f"Q {task_id[:8]}: {question[:200]} {file_name or ''}")
        state = {"messages": [HumanMessage(question)], "task_id": task_id, "file_name": file_name or "",
                 "steps": 0, "reminded": False, "reviewed": False, "final_answer": ""}
        return alfred.invoke(state, {"recursion_limit": 150})["final_answer"]
