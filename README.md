# GAIA agent

Final project for the HF agents course, using LangGraph + Claude.

Flow: `load_file -> assistant <-> tools -> finalize -> review -> END`. If it runs out of steps (25) it gets forced to answer. If there's no `FINAL ANSWER:` line it gets reminded once, and a second Claude call reviews the answer and can send it back once for a fix.

Tools are in `tools/`: web search/fetch (Anthropic server tools), wikipedia (incl. old revisions), youtube transcripts, a python runner and a small chess engine. 

## Running locally

You need:

- Python 3.12 or later (on macOS with Homebrew: `brew install python@3.12`).
- An [Anthropic API key](https://console.anthropic.com/).
- A [Hugging Face access token](https://huggingface.co/settings/tokens) from a personal account that has accepted the terms of the [GAIA dataset](https://huggingface.co/datasets/gaia-benchmark/GAIA). The token is used to download attachments when the course server doesn't have them, and to log you in to the app.

### 1. Install

From the project folder:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Add your keys

Create a `.env` file in the project folder:

```
ANTHROPIC_API_KEY=your-anthropic-key
HF_TOKEN=your-hugging-face-token
```

### 3. Run one of the two entry points

#### Certification: `app.py`

The web app that runs the course evaluation. It is also what the Space runs.

```bash
python app.py
```

Open http://127.0.0.1:7860, click the login button, then "Run Evaluation & Submit All Answers". Locally the login is mocked with the account that owns your `HF_TOKEN`.

The button runs every question, which takes a while and costs API credits, then **submits the answers to the course scoreboard** under your username. The code link sent with a local submission doesn't point to a real Space, so submit from the Space if the link matters.

The first audio attachment also downloads the Whisper speech-to-text model.

#### Chat: `chat.py`

To talk with the agent in the terminal, without submitting anything:

```bash
python chat.py
```

It uses the same model and tools, and remembers the conversation until you quit (`exit` or Ctrl-D). It doesn't use the `FINAL ANSWER:` format or the review step. Each message calls the Anthropic API.

### Tests

```bash
pip install pytest
pytest tests
```

Run `source .venv/bin/activate` again in each new terminal.

## Deploying to a Space

Set `ANTHROPIC_API_KEY` and `HF_TOKEN` as Space secrets.
