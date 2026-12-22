"""The tool-calling loop keeps a weak backbone on track. Its replies to the model are pinned here."""

import json

from arbo.agent.llm import Reply
from arbo.agent.runner import MODEL_STOP, AgentRunner
from arbo.agent.tools import build_tools

FOLDER = "candidates/iteration_002"


def call(**args) -> dict:
    return {"id": "", "type": "function", "function": {"name": "file_operations", "arguments": json.dumps(args)}}


class Scripted:
    """Replays ``replies`` and keeps the last message of every request."""

    def __init__(self, replies: list[Reply]) -> None:
        self.replies = iter(replies)
        self.last: list[dict] = []

    def complete(self, messages, tools) -> Reply:
        self.last.append(dict(messages[-1]))
        return next(self.replies)


def test_guards(tmp_path):
    prose_call = 'functions.file_operations({"operation": "write", "path": "%s/reward1.py", "content": "x = 1\n"})'
    adapter = Scripted([
        Reply(tool_calls=[call(operation="metadata", path=".")], finish_reason="tool_calls"),      # no work yet
        Reply(content="I will write the reward."),                                                 # no tool call
        Reply(tool_calls=[call(operation="write", path="candidates/iteration_001/reward1.py", content="x = 0\n")],
              finish_reason="tool_calls"),                                                         # an earlier folder
        Reply(tool_calls=[call(operation="write")], finish_reason="tool_calls"),                   # no path
        Reply(content=prose_call % FOLDER),                                                        # a call as prose
        Reply(tool_calls=[call(operation="write", path=f"{FOLDER}/reward2.py", content="x = 2\n")],
              finish_reason="stop"),                                                               # a call that says stop
        Reply(content="Done."),
    ])
    events = []
    runner = AgentRunner(adapter, system_prompt="system", initial_message="task", max_turns=10,
                         tools=build_tools(tmp_path, session_dir=tmp_path), candidate_folder=FOLDER,
                         on_progress=lambda phase, detail: events.append(phase))

    assert runner.run() == MODEL_STOP
    assert (tmp_path / FOLDER / "reward1.py").read_text() == "x = 1\n"
    assert (tmp_path / FOLDER / "reward2.py").read_text() == "x = 2\n"
    assert not (tmp_path / "candidates/iteration_001").exists()

    task, inspected, nudge, wrong_folder, missing, executed, written = adapter.last
    assert task == {"role": "user", "content": "task"}
    assert json.loads(inspected["content"])["success"] and json.loads(written["content"])["success"]
    assert nudge["role"] == "user" and "contained no tool call" in nudge["content"]
    assert json.loads(wrong_folder["content"])["error"] == "wrong_candidate_folder"
    assert json.loads(missing["content"])["missing_required"] == ["path"]
    assert executed["role"] == "user" and executed["content"].startswith("I EXECUTED the tool calls")
    assert {"agent:nudge", "agent:textcall", "agent:done"} <= set(events)
