"""Measures how often the model selects the correct tool and arguments.

    pocket-moe serve model.pmoe --port 8770 &
    python3 bot/eval/run.py http://127.0.0.1:8770
"""

import json
import sys
import urllib.request
from pathlib import Path

BOT = Path(__file__).parent.parent
SYSTEM = (BOT / "prompt/system.txt").read_text()
TOOLS = json.loads((BOT / "prompt/tools.json").read_text())
CASES = json.loads((BOT / "eval/cases.json").read_text())


def ask(url, text):
    body = {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"[Tuesday 2026-12-22 16:20] {text}"},
        ],
        "tools": TOOLS,
        "temperature": 0,
        "max_tokens": 120,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    headers = {"Content-Type": "application/json"}
    request = urllib.request.Request(f"{url}/v1/chat/completions", json.dumps(body).encode(), headers)
    with urllib.request.urlopen(request, timeout=600) as reply:
        return json.load(reply)["choices"][0]["message"]


correct = 0
for text, tool, arguments in CASES:
    message = ask(sys.argv[1], text)
    calls = [call["function"] for call in message.get("tool_calls") or []]
    got = json.loads(calls[0]["arguments"]) if calls else {}
    good = [c["name"] for c in calls] == ([tool] if tool else []) and arguments.items() <= got.items()
    correct += good
    if not good:
        print(f"WRONG {text}\n  expected {tool} {arguments}\n  got {calls or message['content']}", flush=True)
print(f"{correct} of {len(CASES)} correct")
