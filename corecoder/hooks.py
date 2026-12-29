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
import logging
import subprocess
from pathlib import Path

from .shell import run_shell

log = logging.getLogger(__name__)

HOOKS_FILE = Path.home() / ".corecoder" / "hooks.json"
TIMEOUT = 10  # seconds; a hung hook must not hang the agent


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
        log.debug("run_pre: %d pre hooks for tool=%s", len(self.pre), tool_name)
        for idx, hook in enumerate(self.pre):
            out = _fire(hook, payload)
            if out is None:
                continue
            if out.returncode == 2:
                reason = out.stderr.strip()
                if not reason:
                    reason = "no reason given"
                log.info("pre hook #%d vetoed tool=%s: %s", idx, tool_name, reason)
                return "Blocked by hook: " + reason
            log.debug("pre hook #%d allowed tool=%s (exit %d)", idx, tool_name, out.returncode)
        log.debug("run_pre: no pre hook vetoed tool=%s, call allowed", tool_name)
        return None

    def run_post(self, tool_name: str, tool_input: dict, result: str):
        """PostToolUse hooks observe a finished call; they can never block."""
        payload = {"tool_name": tool_name, "tool_input": tool_input, "tool_response": result}
        log.debug("run_post: %d post hooks for tool=%s", len(self.post), tool_name)
        for idx, hook in enumerate(self.post):
            _fire(hook, payload)
            log.debug("post hook #%d observed tool=%s", idx, tool_name)
        log.debug("run_post: all %d post hooks done for tool=%s", len(self.post), tool_name)


def _valid_hooks(entries: object) -> list[dict]:
    if not isinstance(entries, list):
        log.debug("_valid_hooks: entries is not a list, got %s", type(entries).__name__)
        return []
    valid = []
    for h in entries:
        if not isinstance(h, dict):
            log.debug("_valid_hooks: entry is not a dict, skipped: %r", h)
            continue
        command = h.get("command")
        if not isinstance(command, str) or command == "":
            log.debug("_valid_hooks: command missing or not a non-empty string, skipped: %r", h)
            continue
        if not isinstance(h.get("matcher", ""), str):
            log.debug("_valid_hooks: matcher is not a string, skipped: %r", h)
            continue
        valid.append(h)
    return valid


def load_hooks(path: Path = HOOKS_FILE) -> Hooks:
    """Read hooks.json. A missing file means no hooks; a broken one gets one
    clear warning and is otherwise ignored."""
    log.debug("load_hooks: reading %s", path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        log.debug("load_hooks: file not found, no hooks: %s", path)
        return Hooks([], [])
    except (json.JSONDecodeError, OSError) as e:
        log.warning("ignoring %s: %s", path, e)
        return Hooks([], [])
    if not isinstance(data, dict):
        log.warning("ignoring %s: expected a JSON object, got %s", path, type(data).__name__)
        return Hooks([], [])
    pre = _valid_hooks(data.get("PreToolUse"))
    post = _valid_hooks(data.get("PostToolUse"))
    log.info("load_hooks: %d pre, %d post hooks loaded from %s", len(pre), len(post), path)
    return Hooks(pre, post)


def _fire(hook: dict, payload: dict):
    """Run one hook if its matcher applies (exact tool name or "*"), payload
    as JSON on stdin. None means it didn't match or failed and was skipped."""
    if not isinstance(hook, dict):
        log.debug("_fire: hook is not a dict, skipped")
        return None
    matcher = hook.get("matcher", "")
    command = hook.get("command")
    if not isinstance(matcher, str) or not isinstance(command, str) or command == "":
        log.debug("_fire: malformed hook shape, skipped: matcher=%r command=%r", matcher, command)
        return None
    if matcher != "" and matcher != "*" and matcher != payload["tool_name"]:
        log.debug("_fire: matcher %r does not match tool=%s, skipped", matcher, payload["tool_name"])
        return None
    log.debug("_fire: running hook cmd=%r for tool=%s", command, payload["tool_name"])
    try:
        proc = run_shell(
            command, check=False, input=json.dumps(payload),
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        log.warning("hook skipped (TimeoutExpired after %ds): %s", TIMEOUT, command)
        return None
    except OSError as e:
        log.warning("hook skipped (OSError: %s): %s", e, command)
        return None
    if proc.returncode != 0 and proc.returncode != 2:
        log.warning("hook exited %d, skipped: %s", proc.returncode, command)
        return None
    log.debug("_fire: hook exit=%d for tool=%s", proc.returncode, payload["tool_name"])
    return proc
