import pytest
import requests

import app


class Profile:
    username = " joe "


class Resp:
    def __init__(self, data=None, status=200):
        self._data, self.status_code, self.text = data, status, "body"

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(response=self)

    def json(self):
        if self._data is None:
            raise requests.exceptions.JSONDecodeError("bad", "", 0)
        return self._data


class FakeAgent:
    def __call__(self, question, task_id="", file_name=""):
        if question == "explode":
            raise RuntimeError("bad question")
        return f"A:{question}"


@pytest.fixture
def net(monkeypatch):
    monkeypatch.setattr(app, "StateGraphAgent", FakeAgent)
    state = {"questions": Resp([{"task_id": "1", "question": "q1", "file_name": "f"}]),
             "submit": Resp({"username": "joe", "score": 50, "correct_count": 1, "total_attempted": 2, "message": "ok"}),
             "posted": None}
    monkeypatch.setattr(app.requests, "get", lambda url, timeout: state["questions"])

    def post(url, json, timeout):
        state["posted"] = json
        return state["submit"]

    monkeypatch.setattr(app.requests, "post", post)
    return state


def test_requires_login():
    status, df = app.run_and_submit_all(None)
    assert "Login" in status and df is None


def test_happy_path_submits_stripped_username_and_answers(net):
    status, df = app.run_and_submit_all(Profile())
    assert "Overall Score: 50%" in status and "(1/2 correct)" in status
    assert net["posted"]["username"] == "joe"
    assert net["posted"]["answers"] == [{"task_id": "1", "submitted_answer": "A:q1"}]
    assert df.loc[0, "Submitted Answer"] == "A:q1"


def test_items_without_id_or_question_are_skipped_and_agent_errors_logged(net):
    net["questions"] = Resp([{"question": "no id"}, {"task_id": "2"}, {"task_id": "3", "question": "explode"},
                             {"task_id": "4", "question": "fine"}])
    status, df = app.run_and_submit_all(Profile())
    assert [a["task_id"] for a in net["posted"]["answers"]] == ["4"]
    assert df["Submitted Answer"].tolist() == ["AGENT ERROR: bad question", "A:fine"]


def test_no_answers_means_no_submission(net):
    net["questions"] = Resp([{"task_id": "3", "question": "explode"}])
    status, df = app.run_and_submit_all(Profile())
    assert "did not produce any answers" in status and net["posted"] is None


def test_empty_question_list_and_fetch_errors(net, monkeypatch):
    net["questions"] = Resp([])
    assert "empty" in app.run_and_submit_all(Profile())[0]
    net["questions"] = Resp(None)
    # requests' JSONDecodeError is a RequestException, so the generic fetch branch handles it
    assert "Error fetching questions" in app.run_and_submit_all(Profile())[0]

    def fail(url, timeout):
        raise requests.exceptions.ConnectionError("down")

    monkeypatch.setattr(app.requests, "get", fail)
    assert "Error fetching questions" in app.run_and_submit_all(Profile())[0]


def test_submission_http_error_includes_server_detail(net):
    net["submit"] = Resp({"detail": "bad user"}, status=422)
    status, df = app.run_and_submit_all(Profile())
    assert "Submission Failed" in status and "422" in status and "bad user" in status and len(df) == 1


def test_submission_timeout_and_agent_init_failure(net, monkeypatch):
    def timeout(url, json, timeout):
        raise requests.exceptions.Timeout()

    monkeypatch.setattr(app.requests, "post", timeout)
    assert "timed out" in app.run_and_submit_all(Profile())[0]

    def broken():
        raise RuntimeError("no key")

    monkeypatch.setattr(app, "StateGraphAgent", broken)
    assert "Error initializing agent: no key" in app.run_and_submit_all(Profile())[0]
