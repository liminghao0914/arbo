"""A scripted OpenAI-compatible endpoint that stands in for the backbone.

Every attempt it plays the same agent: look around, branch as the search mode says, write two
candidates and the notes, commit, stop. Every request body is kept in ``requests``.
"""

from __future__ import annotations

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PACKAGE = "shared/input_assets/code_package"
REWARD = '''def compute_reward(x, y, next_x, next_y, at_goal, blocked, step):
    distance = abs(next_x - 8) + abs(next_y)
    return (1.0 if at_goal else 0.0) - {scale} * distance, {{"distance": -{scale} * distance}}
'''


def reward(k: int, i: int) -> str:
    """Candidate ``i`` of attempt ``k``. The second candidate of attempt 3 repeats an earlier
    one, and the second candidate of attempt 4 does not compile."""
    if (k, i) == (3, 2):
        k, i = 2, 1
    if (k, i) == (4, 2):
        return "def compute_reward(:\n"
    return REWARD.format(scale=f"0.{k}{i}")


def _script(prompt: str) -> list[tuple[str, dict]]:
    """The tool calls of one attempt, read off the first user message."""
    folder = re.search(r"candidate folder is `([^`]+)`", prompt).group(1)
    k = int(folder[-3:])
    if "search_mode: explore" in prompt:
        git = f"git checkout -q -b explore/mock-{k:03d} $(git rev-list --max-parents=0 HEAD)"
    else:
        git = "git branch --show-current"

    def write(name: str, content: str) -> tuple[str, dict]:
        return "file_operations", {"operation": "write", "path": f"{PACKAGE}/{name}", "content": content}

    return [
        ("file_operations", {"operation": "list", "path": PACKAGE}),
        ("search", {"query": "compute_reward", "search_mode": "exact", "file_type": "python"}),
        ("bash", {"command": f"cd {PACKAGE} && {git}"}),
        write(f"{folder}/reward1.py", reward(k, 1)),
        write(f"{folder}/reward2.py", reward(k, 2)),
        write("analysis.md", f"# Analysis log\n\nattempt {k}\n"),
        ("bash", {"command": f"cd {PACKAGE} && git add -A && git commit -q -m 'attempt {k}'"}),
    ]


def _reply(messages: list[dict]) -> dict:
    script = _script(next(m["content"] for m in messages if m["role"] == "user"))
    done = sum(m["role"] == "tool" for m in messages)
    if done < len(script):
        name, args = script[done]
        call = {"id": f"call_{done}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
        message, finish = {"role": "assistant", "content": "", "tool_calls": [call]}, "tool_calls"
    else:
        message, finish = {"role": "assistant", "content": "Committed this attempt's candidates."}, "stop"
    return {"id": "mock", "object": "chat.completion", "created": 0, "model": "mock",
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}


class MockLLM:
    """The endpoint, served from a thread on a free local port until :meth:`close`."""

    def __init__(self) -> None:
        self.requests: list[dict] = []
        requests = self.requests

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:
                pass

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append(body)
                data = json.dumps(_reply(body["messages"])).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}/v1"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
