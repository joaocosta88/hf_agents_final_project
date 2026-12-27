# GAIA agent

Final project for the HF agents course, using LangGraph + Claude.

Flow: `load_file -> assistant <-> tools -> finalize -> review -> END`. If it runs out of steps (25) it gets forced to answer. If there's no `FINAL ANSWER:` line it gets reminded once, and a second Claude call reviews the answer and can send it back once for a fix.

Tools are in `tools/`: web search/fetch (Anthropic server tools), wikipedia (incl. old revisions), youtube transcripts, a python runner and a small chess engine. 

## Requirements

- Python 3.12 or later..
- The packages in `requirements.txt`, installed in a virtual environment.

On macOS with Homebrew:

```bash
brew install python@3.12
```

## Running

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Run `source .venv/bin/activate` again in each new terminal. Tests need pytest:

```bash
pip install pytest
pytest tests
```

Needs a `.env` with `ANTHROPIC_API_KEY` and `HF_TOKEN`. The token is used to grab attachments from the gated GAIA dataset when the course server doesn't have them, so the account needs to have accepted the dataset terms. On the Space, set both as secrets.
