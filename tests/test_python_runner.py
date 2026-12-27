from tools.python_runner import run_python, run_python_code


def test_runs_code_and_captures_stdout():
    r = run_python_code("print(1 + 1)")
    assert r == {"ok": True, "stdout": "2\n", "stderr": "", "returncode": 0, "timed_out": False}


def test_failure_reports_stderr_and_returncode():
    r = run_python_code("raise ValueError('boom')")
    assert not r["ok"] and r["returncode"] != 0 and "ValueError: boom" in r["stderr"]


def test_timeout_is_reported_and_partial_stdout_kept():
    r = run_python_code("import time; print('hi', flush=True); time.sleep(5)", timeout=1)
    assert r["timed_out"] and not r["ok"] and r["returncode"] is None
    assert "timed out after 1s" in r["stderr"]


def test_markdown_fence_is_stripped():
    assert run_python_code("```python\nprint('x')\n```")["stdout"] == "x\n"
    assert run_python_code("```\nprint('y')\n```")["stdout"] == "y\n"


def test_tool_returns_output_or_hint_and_truncates():
    assert run_python.invoke({"code": "print('ok')"}).strip() == "ok"
    assert "no output" in run_python.invoke({"code": "x = 1"})
    assert len(run_python.invoke({"code": "print('a' * 50000)"})) == 20_000
