from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

import agent
import chat


class FakeChat:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.seen = []

    def invoke(self, messages):
        self.seen.append(list(messages))
        return self.replies.pop(0)


def test_reply_keeps_history_between_turns(monkeypatch):
    fake = FakeChat(AIMessage("hello"), AIMessage("again"))
    monkeypatch.setattr(agent, "chat_with_tools", fake)

    history = chat.reply([], "hi")
    history = chat.reply(history, "and?")

    assert [m.content for m in history] == ["hi", "hello", "and?", "again"]
    assert isinstance(fake.seen[1][0], SystemMessage)
    assert [m.content for m in fake.seen[1][1:]] == ["hi", "hello", "and?"]


def test_reply_runs_tools_and_resumes_paused_turns(monkeypatch, capsys):
    call = {"name": "run_python", "args": {"code": "print(6*7)"}, "id": "1"}
    paused = AIMessage("searching", response_metadata={"finish_reason": "pause_turn"})
    monkeypatch.setattr(agent, "chat_with_tools",
                        FakeChat(AIMessage("", tool_calls=[call]), paused, AIMessage("42")))

    history = chat.reply([], "6*7?")

    assert history[2].type == "tool" and "42" in history[2].content
    assert history[-1].content == "42"
    out = capsys.readouterr().out
    assert "run_python" in out and "searching" in out and "42" in out
