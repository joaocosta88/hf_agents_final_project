import os
import sys
from pathlib import Path

os.environ.setdefault("ANTHROPIC_API_KEY", "test-key")  # agent.py needs it at import

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
