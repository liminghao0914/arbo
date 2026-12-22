"""The tool-calling loop of one attempt.

The loop sends the conversation to the LLM, executes the tool calls it returns, and repeats
until the LLM stops or the turn budget is spent. Around that it keeps a weak backbone on
track: a reply without tool calls before anything was written is answered with a nudge, tool
calls written as prose are parsed and executed, a call with missing arguments or a write
outside this attempt's candidate folder is rejected with a message that says how to fix it,
and an oversized tool result is compacted.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Callable
from typing import Any

from .llm import OpenAICompatAdapter
from .tools import Parameter, Tool

logger = logging.getLogger(__name__)

#: How a run ends: the LLM stopped calling tools, or the turn budget ran out.
MODEL_STOP = "model_stop"
TURN_LIMIT = "max_turns"

# A tool result longer than this is compacted before it goes back to the LLM.
_TOOL_RESULT_MAX_CHARS = 24000
_TOOL_RESULT_STRING_PREVIEW_CHARS = 12000
_TOOL_RESULT_LIST_PREVIEW_ITEMS = 40
_NO_TOOL_NUDGES_MAX = 3
_NO_TOOL_NUDGE = (
    "Your reply contained no tool call, and so far you have not made any tool call "
    "that WRITES anything (reading/listing files does not produce work). Nothing you "
    "wrote has been executed or saved: markdown code blocks in your message are NOT "
    "run — a `mkdir` or file content shown in prose has NO effect. The ONLY way to "
    "do the work is to CALL the provided tools: file_operations to create/edit the "
    "required files, bash to run commands (validation, git commit). Make those tool "
    "calls now. Do not answer in prose again."
)
# The file_operations operations that write. A run whose tool calls are all of the others
# has produced nothing yet, so a reply without tool calls still gets a nudge.
_FILE_WRITE_OPS = {"write", "edit", "convert"}
# A shell command counts as work only when it can change something. A redirect to /dev/null
# is not a write.
_BASH_WRITE_RE = re.compile(
    r"(?:^|[;&|]\s*)(?:cp|mv|mkdir|touch|rm|tee|chmod|chown|ln|patch|pip[0-9.]*|"
    r"git\s+(?:add|commit|checkout|apply|mv|rm|stash|merge|rebase|reset))\b"
    r"|>{1,2}\s*(?!/dev/null)[^\s|&;]"
    r"|\bsed\s+-i\b"
)
# `python -c` reads as often as it writes, so it is judged by what the snippet does.
_PY_CALL_RE = re.compile(r"\bpython[0-9.]*\b")
_PY_WRITE_RE = re.compile(
    r"open\s*\([^)]*['\"][wax]"          # open(path, 'w'/'a'/'x')
    r"|\.write(?:_text|_bytes)?\s*\("
    r"|json\.dump\s*\("
    r"|\bshutil\.|\bos\.(?:makedirs|mkdir|remove|rename|replace)\b"
)


def _bash_command_writes(cmd: str) -> bool:
    """True when the command can change state. An unrecognised command counts as read-only:
    a wrong "read-only" costs one more nudge, a wrong "wrote something" accepts an attempt
    that produced nothing."""
    if _BASH_WRITE_RE.search(cmd):
        return True
    return bool(_PY_CALL_RE.search(cmd) and _PY_WRITE_RE.search(cmd))


def _has_mutating_tool_call(tool_history: list[dict[str, Any]]) -> bool:
    for entry in tool_history:
        tool = str(entry.get("tool") or "")
        args = entry.get("args") or {}
        if tool == "file_operations" and str(args.get("operation")) not in _FILE_WRITE_OPS:
            continue
        if tool == "bash" and not _bash_command_writes(str(args.get("command") or "")):
            continue
        return True
    return False


# Some backbones write their tool calls as prose, `functions.file_operations({...})`, instead
# of native tool calls. Those are parsed out of a reply that has no native call and executed.
_TEXT_TOOL_CALL_RE = re.compile(r"functions\.(\w+)\s*\(")
# Some providers parse that pattern in replayed messages back into tool calls and reject the
# request on their count, so replayed prose has it neutralized. An assistant message with
# more native tool calls than this cap is replayed as text for the same reason.
_NATIVE_TOOLCALL_REPLAY_CAP = 8


def _neutralize_pseudo_calls(text: str) -> str:
    return _TEXT_TOOL_CALL_RE.sub(lambda m: f"functions_{m.group(1)}(", text or "")


def _extract_balanced_parens(text: str, open_idx: int) -> str | None:
    """The substring inside the ( at open_idx, honoring JSON string quoting."""
    depth = 0
    in_string = False
    escape = False
    for i in range(open_idx, len(text)):
        ch = text[i]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return text[open_idx + 1 : i]
    return None


def _lenient_json_loads(raw: str) -> Any:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    # Models paste file bodies with literal newlines and tabs inside JSON strings. Escape the
    # bare control characters inside string literals and retry.
    out: list[str] = []
    in_string = False
    escape = False
    for ch in raw:
        if in_string:
            if escape:
                escape = False
                out.append(ch)
                continue
            if ch == "\\":
                escape = True
                out.append(ch)
                continue
            if ch == '"':
                in_string = False
                out.append(ch)
                continue
            if ch == "\n":
                out.append("\\n")
                continue
            if ch == "\t":
                out.append("\\t")
                continue
            if ch == "\r":
                out.append("\\r")
                continue
            out.append(ch)
            continue
        if ch == '"':
            in_string = True
        out.append(ch)
    try:
        return json.loads("".join(out))
    except json.JSONDecodeError:
        return None


def _parse_text_tool_calls(content: str, allowed: set[str]) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    if not content:
        return calls
    for m in _TEXT_TOOL_CALL_RE.finditer(content):
        name = m.group(1)
        if name not in allowed:
            continue
        inner = _extract_balanced_parens(content, m.end() - 1)
        if inner is None:
            continue
        inner = inner.strip()
        if not (inner.startswith("{") and inner.endswith("}")):
            continue
        args = _lenient_json_loads(inner)
        if not isinstance(args, dict):
            continue
        calls.append(
            {
                "id": f"textcall_{len(calls)}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
            }
        )
    return calls


def _truncate_text(text: str, max_chars: int) -> tuple[str, bool]:
    raw = str(text or "")
    if len(raw) <= max_chars:
        return raw, False
    marker = "\n... [truncated] ...\n"
    head = max(1, (max_chars - len(marker)) // 2)
    tail = max(1, max_chars - len(marker) - head)
    return raw[:head] + marker + raw[-tail:], True


class AgentRunner:
    """Runs the agent of one attempt. ``candidate_folder`` is the only ``candidates/iteration_<k>``
    folder it may write to. ``on_progress`` receives ``(phase, detail)`` for every step."""

    def __init__(
        self,
        adapter: OpenAICompatAdapter,
        *,
        system_prompt: str,
        initial_message: str,
        max_turns: int,
        tools: list[Tool],
        candidate_folder: str,
        on_progress: Callable[[str, str], None],
    ) -> None:
        self._adapter = adapter
        self._system_prompt = system_prompt
        self._initial_message = initial_message
        self.max_turns = max_turns
        self._emit = on_progress
        self._candidate_folder = candidate_folder
        self._invalid_arg_counts: dict[Any, int] = {}
        self._tools: dict[str, Tool] = {tool.name: tool for tool in tools}

    def _emit_content(self, content: str) -> None:
        if content:
            self._emit("agent:content", content)

    def run(self) -> str:
        """Run the loop and return how it ended, :data:`MODEL_STOP` or :data:`TURN_LIMIT`."""
        messages: list[dict[str, Any]] = [{"role": "system", "content": self._system_prompt},
                                          {"role": "user", "content": self._initial_message}]
        tools = [tool.schema() for tool in self._tools.values()]
        tool_history: list[dict[str, Any]] = []
        iteration = 0
        stop_reason = TURN_LIMIT
        no_tool_nudges = 0

        for iteration in range(1, self.max_turns + 1):
            self._emit("agent:turn", f"turn {iteration}/{self.max_turns}")

            result = self._adapter.complete(messages, tools)
            if result.finish_reason == "error" and result.error is not None:
                raise result.error

            content = result.content
            tool_calls = result.tool_calls
            synthetic_calls = False

            if not tool_calls and content:
                parsed_calls = _parse_text_tool_calls(content, allowed=set(self._tools))
                if parsed_calls:
                    tool_calls = parsed_calls
                    synthetic_calls = True
                    self._emit(
                        "agent:textcall",
                        f"parsed {len(parsed_calls)} pseudo tool call(s) from text reply",
                    )

            for tool_call in tool_calls:
                name = tool_call.get("function", {}).get("name", "")
                if name:
                    self._emit("agent:tool:generating", name)

            for index, tool_call in enumerate(tool_calls):
                if not tool_call.get("id"):
                    tool_call["id"] = f"call_{iteration}_{index}"

            # Calls parsed from text are not replayed as structured tool calls, since providers
            # validate replayed history and reject them, and neither is an oversized native
            # batch. Both are replayed as text, with the pseudo-call pattern neutralized.
            use_text_replay = synthetic_calls or len(tool_calls) > _NATIVE_TOOLCALL_REPLAY_CAP
            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": _neutralize_pseudo_calls(content) if use_text_replay else content,
            }
            if tool_calls and not use_text_replay:
                assistant_msg["tool_calls"] = tool_calls
            messages.append(assistant_msg)

            if content and tool_calls:
                self._emit_content(content)

            # A reply without tool calls ends the run once real work was done. Before that it
            # means nothing was executed or saved, so the agent is nudged instead.
            if not tool_calls and not _has_mutating_tool_call(tool_history) and no_tool_nudges < _NO_TOOL_NUDGES_MAX:
                no_tool_nudges += 1
                self._emit_content(content)
                self._emit(
                    "agent:nudge",
                    f"text-only reply before any tool use; nudge {no_tool_nudges}/{_NO_TOOL_NUDGES_MAX}",
                )
                messages.append({"role": "user", "content": _NO_TOOL_NUDGE})
                continue

            # Tool calls are executed whatever finish reason comes with them: some endpoints
            # report "stop" for a reply that calls tools.
            if not tool_calls:
                stop_reason = MODEL_STOP
                break

            results: list[tuple[str, str, str]] = []  # (tool call id, tool name, result)
            for tool_call in tool_calls:
                tool_name = tool_call["function"]["name"]
                raw_args = tool_call["function"].get("arguments", "") or "{}"
                try:
                    args = json.loads(raw_args)
                    if not isinstance(args, dict):
                        raise ValueError("arguments must be a JSON object")
                except (json.JSONDecodeError, ValueError) as exc:
                    logger.warning("Tool %s: failed to parse arguments %r -- %s", tool_name, raw_args[:200], exc)
                    results.append((tool_call["id"], tool_name, json.dumps({
                        "error": f"Could not parse tool arguments: {exc}",
                        "raw_arguments_received": raw_args[:500],
                        "hint": f"Ensure the arguments for '{tool_name}' are valid JSON.",
                    })))
                    continue

                args_summary = {key: value for key, value in args.items() if key not in ("content", "code", "script")}
                self._emit(f"agent:tool:{tool_name}", json.dumps(args_summary) if args_summary else "")

                start_time = time.time()
                result_str = self._dispatch_tool(tool_name, args)
                done: dict[str, Any] = {"elapsed": round(time.time() - start_time, 1),
                                        "result": result_str.replace("\n", " ")}
                if done["result"]:
                    done["preview"] = done["result"][:500]
                self._emit(f"agent:tool:{tool_name}:done", json.dumps(done, ensure_ascii=False))

                tool_history.append({"tool": tool_name, "args": args})
                results.append((tool_call["id"], tool_name, result_str))

            if not use_text_replay:
                messages.extend({"role": "tool", "tool_call_id": call_id, "content": payload}
                                for call_id, _, payload in results)
            elif results:
                joined = "\n\n".join(
                    f"[{i + 1}] {name} result:\n{payload}" for i, (_, name, payload) in enumerate(results)
                )
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "I EXECUTED the tool calls from your previous message. "
                            "Results:\n\n" + joined +
                            "\n\nContinue the task. Further tool calls will also be "
                            "executed."
                        ),
                    }
                )

        self._emit("agent:done", f"success={stop_reason == MODEL_STOP} turns={iteration}")
        return stop_reason

    # An attempt writes into one candidates/iteration_<k>/ folder, the one the host names. Only
    # that folder is trained, so a candidate written anywhere else is lost, which is why the
    # rule is enforced here and not only stated in the prompt.
    _CANDIDATE_DIR_RE = re.compile(r"(?:^|/)(candidates/iteration_\d+)(?:/|$)")
    # The one file an attempt may write outside its candidate folder.
    _WRITABLE_OUTSIDE_CANDIDATES = ("analysis.md",)

    def _wrong_candidate_folder(self, tool_name: str, args: dict[str, Any]) -> str | None:
        """The folder a file write should have targeted, when it targets anything else."""
        if tool_name != "file_operations":
            return None
        if str(args.get("operation")) not in _FILE_WRITE_OPS:
            return None
        designated = self._candidate_folder
        raw = str(args.get("path") or "").replace("\\", "/")
        if not raw:
            return None
        match = self._CANDIDATE_DIR_RE.search(raw)
        folder = match.group(1) if match else None
        if folder == designated:
            return None
        # Outside this attempt's folder only the notes may be written.
        if folder is None and raw.rsplit("/", 1)[-1] in self._WRITABLE_OUTSIDE_CANDIDATES:
            return None
        return designated

    def _wrong_folder_result(self, folder: str) -> dict[str, Any]:
        return {
            "error": "wrong_candidate_folder",
            "candidate_folder": folder,
            "executed": False,
            "message": (
                f"NOT executed. This attempt may write ONLY inside `{folder}` (plus "
                f"analysis.md). Earlier iteration_* folders and every other file under "
                f"code_package/ are READ-ONLY history and inputs. The host trains only that "
                f"folder, so writing anywhere else either DISCARDS your work or corrupts the "
                f"record. Re-issue this write with the path `{folder}/reward<i>.py` (next "
                f"unused i), or `analysis.md` at the top of code_package/."
            ),
        }

    def _compact_tool_payload(self, payload: Any) -> Any:
        if isinstance(payload, str):
            compact, truncated = _truncate_text(payload, _TOOL_RESULT_STRING_PREVIEW_CHARS)
            return compact if truncated else payload
        if isinstance(payload, list):
            if len(payload) <= _TOOL_RESULT_LIST_PREVIEW_ITEMS:
                return [self._compact_tool_payload(item) for item in payload]
            return [
                *(self._compact_tool_payload(item) for item in payload[:_TOOL_RESULT_LIST_PREVIEW_ITEMS]),
                {
                    "truncated": True,
                    "original_count": len(payload),
                },
            ]
        if isinstance(payload, dict):
            compact: dict[str, Any] = {}
            truncated = False
            for key, value in payload.items():
                compact_value = self._compact_tool_payload(value)
                if compact_value is not value:
                    truncated = True
                compact[key] = compact_value
            if truncated:
                compact.setdefault("truncated", True)
            return compact
        return payload

    def _compact_tool_result(self, tool_name: str, result_str: str) -> str:
        if len(result_str) <= _TOOL_RESULT_MAX_CHARS:
            return result_str
        try:
            payload = json.loads(result_str)
        except json.JSONDecodeError:
            preview, _ = _truncate_text(result_str, _TOOL_RESULT_MAX_CHARS)
            return json.dumps(
                {
                    "tool": tool_name,
                    "truncated": True,
                    "original_length": len(result_str),
                    "preview": preview,
                },
                ensure_ascii=False,
            )

        compact_payload = self._compact_tool_payload(payload)
        if isinstance(compact_payload, dict):
            compact_payload.setdefault("tool", tool_name)
            compact_payload.setdefault("original_length", len(result_str))
            compact_payload.setdefault("truncated", True)
        compact_str = json.dumps(compact_payload, ensure_ascii=False)
        if len(compact_str) <= _TOOL_RESULT_MAX_CHARS:
            return compact_str
        preview, _ = _truncate_text(compact_str, _TOOL_RESULT_MAX_CHARS)
        return json.dumps(
            {
                "tool": tool_name,
                "truncated": True,
                "original_length": len(result_str),
                "preview": preview,
            },
            ensure_ascii=False,
        )

    def _invalid_args_result(self, tool_name: str, missing: list[Parameter]) -> dict[str, Any]:
        """The reply to a call that leaves out required arguments.

        A bare ``TypeError`` from ``_execute`` names neither the argument nor its legal
        values, and a model retries the same call until the turn budget is gone. This names
        them.
        """
        key = (tool_name, tuple(sorted(p.name for p in missing)))
        repeats = self._invalid_arg_counts.get(key, 0) + 1
        self._invalid_arg_counts[key] = repeats

        expected: dict[str, Any] = {}
        for param in missing:
            spec: dict[str, Any] = {"type": param.type}
            if param.enum:
                spec["one_of"] = list(param.enum)
            if param.description:
                spec["description"] = param.description
            expected[param.name] = spec

        names = ", ".join(sorted(expected))
        message = (
            f"Tool '{tool_name}' was NOT executed: required argument(s) missing: {names}. "
            "Nothing happened — no file was read, written or changed. Re-issue the same "
            "tool call with those argument(s) filled in."
        )
        if repeats > 1:
            message += (
                f" You have now sent this same incomplete call {repeats} times; do not "
                "repeat it again — every argument listed under 'required_arguments' must "
                "be present in the JSON arguments object."
            )
        return {
            "error": "invalid_tool_arguments",
            "tool": tool_name,
            "missing_required": sorted(expected),
            "required_arguments": expected,
            "message": message,
            "executed": False,
        }

    def _dispatch_tool(self, tool_name: str, args: dict[str, Any]) -> str:
        tool = self._tools.get(tool_name)
        if tool is None:
            return json.dumps({"error": f"Unknown tool: {tool_name}"})
        missing = [p for p in tool.parameters if p.required and args.get(p.name) is None]
        if missing:
            logger.warning(
                "Tool %s rejected before execution: missing required %s",
                tool_name,
                [p.name for p in missing],
            )
            result: Any = self._invalid_args_result(tool_name, missing)
            return self._compact_tool_result(tool_name, json.dumps(result, ensure_ascii=False))
        wrong_folder = self._wrong_candidate_folder(tool_name, args)
        if wrong_folder is not None:
            logger.warning("Tool %s rejected: write outside the candidate folder %s", tool_name, wrong_folder)
            return self._compact_tool_result(
                tool_name, json.dumps(self._wrong_folder_result(wrong_folder), ensure_ascii=False)
            )
        try:
            result = tool._execute(**args)
        except Exception as exc:
            logger.exception("Tool %s failed: %s", tool_name, exc)
            result = {"error": f"{type(exc).__name__}: {exc}"}
        return self._compact_tool_result(tool_name, json.dumps(result, ensure_ascii=False))
