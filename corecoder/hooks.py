"""User shell hooks around tool calls, distilled from Claude Code's hooks.

Definitions live in ~/.corecoder/hooks.json:

    {"PreToolUse":  [{"matcher": "bash", "command": "..."}],
     "PostToolUse": [{"matcher": "*",    "command": "..."}]}

Each hook is a shell command fed the tool call as JSON on stdin. A pre hook
vetoes the call with exit code 2; its stderr goes back to the model as the
reason. Post hooks only observe. A hook that errors or hangs is skipped with
a warning: hooks assist the loop, they never get to kill it.
"""

import json
import subprocess
import sys
from pathlib import Path

from .shell import run_shell

HOOKS_FILE = Path.home() / ".corecoder" / "hooks.json"
TIMEOUT = 10  # seconds; a hung hook must not hang the agent


def _log(*parts):
    """hooks 模块统一出口: 级别 + 消息, 直接打到 stderr, 不受 logging 配置影响."""
    print("[hooks]", *parts, file=sys.stderr, flush=True)


class Hooks:
    """Pre/post shell commands matched against tool names."""

    def __init__(self, pre: list[dict], post: list[dict]):
        self.pre = pre
        self.post = post

    def __bool__(self):
        return len(self.pre) > 0 or len(self.post) > 0

    def run_pre(self, tool_name: str, tool_input: dict):
        """Fire matching PreToolUse hooks. A string return blocks the call and
        is what the model gets as the tool result; None means carry on."""
        payload = {"tool_name": tool_name, "tool_input": tool_input}
        _log("run_pre:", len(self.pre), "pre hooks for tool=" + tool_name)
        for idx, hook in enumerate(self.pre):
            out = _fire(hook, payload)
            if out is None:
                continue
            if out.returncode == 2:
                reason = out.stderr.strip()
                if not reason:
                    reason = "no reason given"
                _log(f"pre hook #{idx} VETOED tool={tool_name}: {reason}")
                return "Blocked by hook: " + reason
            _log(f"pre hook #{idx} allowed tool={tool_name} (exit {out.returncode})")
        _log("run_pre: no pre hook vetoed tool=" + tool_name + ", call allowed")
        return None

    def run_post(self, tool_name: str, tool_input: dict, result: str):
        """PostToolUse hooks observe a finished call; they can never block."""
        payload = {"tool_name": tool_name, "tool_input": tool_input, "tool_response": result}
        _log("run_post:", len(self.post), "post hooks for tool=" + tool_name)
        for idx, hook in enumerate(self.post):
            _fire(hook, payload)
            _log(f"post hook #{idx} observed tool={tool_name}")
        _log(f"run_post: all {len(self.post)} post hooks done for tool={tool_name}")


def _valid_hooks(entries: object) -> list[dict]:
    if not isinstance(entries, list):
        _log("_valid_hooks: entries is not a list, got", type(entries).__name__)
        return []
    valid = []
    for h in entries:
        if not isinstance(h, dict):
            _log("_valid_hooks: entry is not a dict, skipped:", repr(h))
            continue
        command = h.get("command")
        if not isinstance(command, str) or command == "":
            _log("_valid_hooks: command missing or not a non-empty string, skipped:", repr(h))
            continue
        if not isinstance(h.get("matcher", ""), str):
            _log("_valid_hooks: matcher is not a string, skipped:", repr(h))
            continue
        valid.append(h)
    return valid


def load_hooks(path: Path = HOOKS_FILE) -> Hooks:
    """Read hooks.json. A missing file means no hooks; a broken one gets one
    clear warning and is otherwise ignored."""
    _log("load_hooks: reading", path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        _log("load_hooks: file not found, no hooks:", path)
        return Hooks([], [])
    except (json.JSONDecodeError, OSError) as e:
        _log("ignoring", path, ":", e)
        return Hooks([], [])
    if not isinstance(data, dict):
        _log("ignoring", path, ": expected a JSON object, got", type(data).__name__)
        return Hooks([], [])
    pre = _valid_hooks(data.get("PreToolUse"))
    post = _valid_hooks(data.get("PostToolUse"))
    _log(f"load_hooks: {len(pre)} pre, {len(post)} post hooks loaded from {path}")
    return Hooks(pre, post)


def _fire(hook: dict, payload: dict):
    """Run one hook if its matcher applies (exact tool name or "*"), payload
    as JSON on stdin. None means it didn't match or failed and was skipped."""
    if not isinstance(hook, dict):
        _log("_fire: hook is not a dict, skipped")
        return None
    matcher = hook.get("matcher", "")
    command = hook.get("command")
    if not isinstance(matcher, str) or not isinstance(command, str) or command == "":
        _log("_fire: malformed hook shape, skipped: matcher=%r command=%r" % (matcher, command))
        return None
    if matcher != "" and matcher != "*" and matcher != payload["tool_name"]:
        _log(f"_fire: matcher {matcher!r} does not match tool={payload['tool_name']}, skipped")
        return None
    _log(f"_fire: running hook cmd={command!r} for tool={payload['tool_name']}")
    try:
        proc = run_shell(
            command, check=False, input=json.dumps(payload),
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        _log(f"hook skipped (TimeoutExpired after {TIMEOUT}s): {command}")
        return None
    except OSError as e:
        _log(f"hook skipped (OSError: {e}): {command}")
        return None
    if proc.returncode != 0 and proc.returncode != 2:
        _log(f"hook exited {proc.returncode}, skipped: {command}")
        return None
    _log(f"_fire: hook exit={proc.returncode} for tool={payload['tool_name']}")
    return proc
