import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import agent


def state(**kw):
    base = {"messages": [HumanMessage("Q?")], "task_id": "", "file_name": "", "steps": 0,
            "reminded": False, "reviewed": False, "final_answer": ""}
    return {**base, **kw}


@pytest.mark.parametrize("raw,expected", [
    ("  **42**.  \nbecause...", "42"),
    ('"Paris"', "Paris"),
    ("1,234,567", "1234567"),
    ("1,23", "1,23"),            # not a thousands separator pattern
    ("3.14", "3.14"),            # inner period kept
    ("**42.**", "42"),
    ("", ""),
])
def test_clean_answer(raw, expected):
    assert agent.clean_answer(raw) == expected


def test_finalize_takes_text_after_last_marker():
    s = state(messages=[AIMessage("FINAL ANSWER: wrong\nthen FINAL ANSWER: **right**.")])
    assert agent.finalize(s) == {"final_answer": "right"}


def test_finalize_reminds_once_then_uses_last_line():
    s = state(messages=[AIMessage("thinking\nlast line.")])
    out = agent.finalize(s)
    assert out["reminded"] and "FINAL ANSWER" in out["messages"][0].content and "final_answer" not in out
    assert agent.finalize({**s, "reminded": True}) == {"final_answer": "last line"}


def test_finalize_does_not_remind_when_out_of_steps():
    s = state(messages=[AIMessage("x")], steps=agent.MAX_STEPS)
    assert agent.finalize(s) == {"final_answer": "x"}


def test_after_assistant():
    tool_call = [{"name": "run_python", "args": {}, "id": "1"}]
    assert agent.after_assistant(state(messages=[AIMessage("", tool_calls=tool_call)])) == "tools"
    assert agent.after_assistant(state(messages=[AIMessage("", tool_calls=tool_call)], steps=agent.MAX_STEPS)) == "force_answer"
    assert agent.after_assistant(state(messages=[AIMessage("done")])) == "finalize"
    paused = AIMessage("", response_metadata={"finish_reason": "pause_turn"})
    assert agent.after_assistant(state(messages=[paused])) == "assistant"
    assert agent.after_assistant(state(messages=[paused], steps=agent.MAX_STEPS)) == "finalize"


def test_after_finalize_and_review():
    assert agent.after_finalize(state()) == "assistant"
    assert agent.after_finalize(state(final_answer="a")) == "review"
    assert agent.after_finalize(state(final_answer="a", reviewed=True)) == agent.END
    assert agent.after_finalize(state(final_answer="a", steps=agent.MAX_STEPS)) == agent.END
    assert agent.after_review(state()) == "assistant"
    assert agent.after_review(state(final_answer="a")) == agent.END


def test_run_log_covers_each_message_kind():
    msgs = [
        HumanMessage("question"),
        AIMessage([{"type": "text", "text": "let me look"},
                   {"type": "tool_use", "id": "1", "name": "run_python", "input": {"code": "x" * 900}},
                   {"type": "web_search_tool_result", "content": [{"url": "http://a"}, {"url": "http://b"}]}]),
        ToolMessage("42", tool_call_id="1"),
        HumanMessage("nudge"),
    ]
    log = agent.run_log(msgs)
    assert "question" not in log.split("\n")[0]
    assert "Assistant: let me look" in log
    assert "Tool call: run_python" in log and "x" * 501 not in log
    assert "Search results: http://a, http://b" in log
    assert "Tool result: 42" in log and "Note to assistant: nudge" in log


class FakeChat:
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def invoke(self, messages):
        self.calls.append(messages)
        return self.replies.pop(0)


def test_load_file_replaces_question_in_place(monkeypatch):
    monkeypatch.setattr(agent, "attachment_content", lambda tid, fn: [{"type": "text", "text": "FILE"}])
    q = HumanMessage("Q?", id="m1")
    out = agent.load_file(state(messages=[q], task_id="t", file_name="f.csv"))
    new = out["messages"][0]
    assert new.id == "m1" and [b["text"] for b in new.content] == ["Q?", "FILE"]
    assert agent.load_file(state()) == {}


def test_assistant_counts_steps(monkeypatch):
    fake = FakeChat(AIMessage("hi"))
    monkeypatch.setattr(agent, "chat_with_tools", fake)
    out = agent.assistant(state(steps=3))
    assert out["steps"] == 4 and out["messages"][0].content == "hi"
    assert fake.calls[0][0].content == agent.SYSTEM_PROMPT


def test_force_answer_answers_every_pending_tool_call(monkeypatch):
    fake = FakeChat(AIMessage("FINAL ANSWER: 1"))
    monkeypatch.setattr(agent, "chat_with_tools", fake)
    calls = [{"name": "t", "args": {}, "id": "a"}, {"name": "t", "args": {}, "id": "b"}]
    out = agent.force_answer(state(messages=[HumanMessage("Q"), AIMessage("", tool_calls=calls)]))
    results = [m for m in out["messages"] if isinstance(m, ToolMessage)]
    assert {m.tool_call_id for m in results} == {"a", "b"}
    assert isinstance(out["messages"][-2], HumanMessage) and out["messages"][-1].content == "FINAL ANSWER: 1"


def test_review_accepts(monkeypatch):
    monkeypatch.setattr(agent, "reviewer", FakeChat(AIMessage("VERDICT: OK")))
    assert agent.review(state(final_answer="7")) == {"reviewed": True}


def test_review_revise_clears_answer_and_sends_feedback(monkeypatch):
    monkeypatch.setattr(agent, "reviewer", FakeChat(AIMessage("VERDICT: REVISE\nFEEDBACK: units are wrong")))
    out = agent.review(state(final_answer="7"))
    assert out["reviewed"] and out["final_answer"] == ""
    assert "units are wrong" in out["messages"][0].content


def test_graph_end_to_end_with_review_revision(monkeypatch):
    tool_call = [{"name": "run_python", "args": {"code": "print(6*7)"}, "id": "c1"}]
    assistant = FakeChat(
        AIMessage("", tool_calls=tool_call),
        AIMessage("FINAL ANSWER: 41"),
        AIMessage("FINAL ANSWER: 42"),
    )
    reviewer = FakeChat(AIMessage("VERDICT: REVISE\nFEEDBACK: recheck"))
    monkeypatch.setattr(agent, "chat_with_tools", assistant)
    monkeypatch.setattr(agent, "reviewer", reviewer)

    assert agent.StateGraphAgent()("What is 6*7?") == "42"
    assert len(assistant.calls) == 3 and len(reviewer.calls) == 1  # reviewed only once
    tool_msgs = [m for m in assistant.calls[1] if isinstance(m, ToolMessage)]
    assert tool_msgs and "42" in str(tool_msgs[0].content)  # the real run_python tool ran


def test_graph_forces_an_answer_when_out_of_steps(monkeypatch):
    monkeypatch.setattr(agent, "MAX_STEPS", 2)
    call = lambda i: AIMessage("", tool_calls=[{"name": "run_python", "args": {"code": "pass"}, "id": f"c{i}"}])
    assistant = FakeChat(call(1), call(2), AIMessage("FINAL ANSWER: best guess"))
    monkeypatch.setattr(agent, "chat_with_tools", assistant)
    monkeypatch.setattr(agent, "reviewer", FakeChat())  # must not be called
    assert agent.StateGraphAgent()("Q") == "best guess"
