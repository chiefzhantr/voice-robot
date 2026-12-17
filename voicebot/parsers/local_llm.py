"""Method 3 (local variant): an open LLM (Qwen 2.5) running on the laptop with Ollama.

Free, offline, no API key. Setup once:
    brew install ollama        # or the installer from ollama.com
    ollama serve               # leave it running (the macOS app does this for you)
    ollama pull qwen2.5:3b     # ~1.9 GB; qwen2.5:7b (~4.7 GB) is more accurate

Ollama's `format` field takes a JSON schema, so the answer is always valid JSON.
Uses only the standard library (no extra pip package).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import urllib.error
from pathlib import Path
import urllib.request

from voicebot.goal import Goal
from voicebot.parsers.prompt import SCHEMA, SYSTEM

OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")


class LocalLLMParser:
    name = "qwen"

    def __init__(self, model: str = "qwen2.5:3b", url: str = OLLAMA_URL, timeout: float = 60):
        self.model = model
        self.url = url
        self.timeout = timeout
        names = self._models() if self._models() is not None else self._start_ollama()
        if names is None:
            raise RuntimeError(f"Ollama is not running at {url}. Start it with `ollama serve`.")
        if not any(n == model or n.split(":")[0] == model for n in names):
            raise RuntimeError(f"Model {model!r} not found. Run: ollama pull {model}  (installed: {names})")
        self.parse("go to the red ball")  # load the model into memory now, not on the first command

    def _models(self) -> list[str] | None:
        try:
            with urllib.request.urlopen(f"{self.url}/api/tags", timeout=5) as r:
                return [m["name"] for m in json.load(r)["models"]]
        except (urllib.error.URLError, OSError):
            return None

    def _start_ollama(self) -> list[str] | None:
        """Start `ollama serve` in the background if it is installed but not running."""
        exe = shutil.which("ollama") or next(
            (p for p in [Path.home() / ".local/ollama/ollama", Path("/usr/local/bin/ollama")] if p.exists()), None)
        if exe is None:
            return None
        print("Starting Ollama...")
        subprocess.Popen([str(exe), "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True)
        for _ in range(30):
            time.sleep(0.5)
            if (names := self._models()) is not None:
                return names
        return None

    def parse(self, text: str) -> Goal:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
            "format": SCHEMA,
            "stream": False,
            "keep_alive": "30m",  # keep the model in memory between commands
            "options": {"temperature": 0},
        }
        req = urllib.request.Request(f"{self.url}/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            content = json.load(r)["message"]["content"]
        try:
            return Goal.from_dict(json.loads(content))
        except json.JSONDecodeError:
            return Goal(None, None)
