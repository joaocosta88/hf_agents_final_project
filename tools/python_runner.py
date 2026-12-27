# run_python_code is copied from module_4/code_runner.py.
# separate process so a crash/infinite loop doesn't kill the agent. NOT a sandbox!
import re
import subprocess
import sys

from langchain_core.tools import tool


def run_python_code(code: str, timeout: int = 30) -> dict:
    fenced = re.search(r"```(?:python|py)?\s*\n(.*?)```", code, re.DOTALL | re.IGNORECASE)
    if fenced:
        code = fenced.group(1)
    try:
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        stdout = e.stdout.decode() if isinstance(e.stdout, bytes) else e.stdout
        return {"ok": False, "stdout": stdout or "", "stderr": f"Execution timed out after {timeout}s",
                "returncode": None, "timed_out": True}
    return {"ok": proc.returncode == 0, "stdout": proc.stdout, "stderr": proc.stderr,
            "returncode": proc.returncode, "timed_out": False}


@tool
def run_python(code: str) -> str:
    """Run Python code and return what it prints.

    Use it for arithmetic, counting, table logic, string manipulation, and for
    reading or running an attached file (pandas and openpyxl are installed).
    Only printed output comes back, so print() the values you need.
    """
    result = run_python_code(code, timeout=60)
    output = result["stdout"] + result["stderr"]
    return output[:20_000] or "(no output: use print() to see values)"
