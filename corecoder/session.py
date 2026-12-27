"""Session persistence - save and resume conversations.

Claude Code maintains session state via QueryEngine (1295 lines).
CoreCoder distills this to: JSON dump of messages + model config.
"""

import json
import logging
import os
import re
import shutil
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile, mkdtemp

from .context import ContextManager

log = logging.getLogger(__name__)

SESSIONS_DIR = Path.home() / ".corecoder" / "sessions"
_SAFE_SESSION_RE = re.compile(r"[^A-Za-z0-9._-]+")
_MAX_SESSION_ID_LEN = 100  # keep filenames comfortably under the OS limit
_MAX_SESSION_TITLE_LEN = 120
""" session的作用：
  你聊天时                          你想存档时                        你想续聊时
┌──────────┐   /save        ┌──────────────────┐   corecoder -r <id>   ┌──────────┐
│ Agent    │ ────────────→  │ ~/.corecoder/    │ ──────────────────→ │ Agent    │
│ .messages│  save_session │ sessions/*.json  │  load_session        │ .messages│
│ (内存)    │               │ (磁盘快照)        │  (messages, model)   │ (内存)   │
└──────────┘                └──────────────────┘                      └──────────┘
   实时记忆                      持久存档                                 恢复现场

1. 其中恢复（回到某具体Session）Session时，会加载所有之前历史的对话（不限制role=user/assistant),会全部的加载到context中。
1.1: summary + ACK 完整保留给 LLM 看；丢弃旧 ACK 发生在下一次压缩时，跳过 summary/ACK 的是 retained_dialogue() 和 retained_turn_starts() 这两个方法： 仅使用在list_session上
2. session只承担文件夹作用： 存储 -> 加载 -> 恢复特定session
3. 恢复特定session时： 若上下文爆了，llm.chat继续执行时，会让context判断是否超过阀值，进行压缩。压缩统一在context执行
   
session概括：session 是"磁盘 IO + 元数据 + 只读分析"层，agent loop 的压缩/决策完全不在这里
┌─────────────────────────────────────────────────────┐
│ 块0: 模块头 + 常量               (L1-L35)            │
├─────────────────────────────────────────────────────┤
│ 块1: 路径安全（两道防线）          (L38-L87)          │
├─────────────────────────────────────────────────────┤
│ 块2: Usage 数据记账                (L90-L198)         │
├─────────────────────────────────────────────────────┤
│ 块3: 写入路径（save / 原子落盘）   (L201-L294)        │
├─────────────────────────────────────────────────────┤
│ 块4: 读取/元数据操作（SavedSession）(L297-L635)       │
├─────────────────────────────────────────────────────┤
│ 块5: 活动统计（file/tool/failure）(L367-L546)        │
├─────────────────────────────────────────────────────┤
│ 块6: 目录浏览 list_sessions        (L638-L708)       │
├─────────────────────────────────────────────────────┤
│ 块7: 聚合报告 + 导出               (L712-L796)        │
└─────────────────────────────────────────────────────┘
"""


def _validate_session_title(title: str) -> str | None:
    title = title.strip()
    if not title:
        return None
    if len(title) > _MAX_SESSION_TITLE_LEN or not title.isprintable():
        raise ValueError("Invalid session title: use at most 120 printable characters on one line.")
    return title


def _normalize_session_id(session_id: str | None) -> str:
    if not session_id:
        new_id = _new_session_id()
        log.debug("[normalize] 空输入 → 自动生成: %s", new_id)
        return new_id

    normalized = session_id.strip()
    unified = normalized.replace("\\", "/")
    last_segment = unified.split("/")[-1]
    cleaned = _SAFE_SESSION_RE.sub("-", last_segment).strip(".-_")
    if len(cleaned) > _MAX_SESSION_ID_LEN:
        trimmed = cleaned[:_MAX_SESSION_ID_LEN]
        cleaned = trimmed.strip(".-_")
    if cleaned:
        log.debug(
            "[normalize] 输入=%r → strip=%r → 反斜杠归一=%r → 取末段=%r → 正则清洗=%r → 最终=%r",
            session_id, normalized, unified, last_segment, cleaned, cleaned,
        )
        return cleaned
    fallback = _new_session_id()
    log.debug("[normalize] 清洗后为空 %r → 回退自动生成: %s", cleaned, fallback)
    return fallback


def _new_session_id() -> str:
    #格式化SessionId： YY-MM-DD-HH-MM-SS
    return f"session_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"


def _session_path(session_id: str) -> Path:
    normalized = _normalize_session_id(session_id)
    path = (SESSIONS_DIR / f"{normalized}.json").resolve()
    root = SESSIONS_DIR.resolve()
    if root != path.parent:
        log.warning(
            "[session_path] 路径穿越拦截: 输入=%r → 规范化=%r → 落点=%r → root=%r",
            session_id, normalized, path, root,
        )
        raise ValueError("Invalid session id")
    log.debug("[session_path] %r → %r", session_id, path)
    return path


@dataclass(frozen=True)
class SessionUsage:
    """Recorded provider token usage for one saved session."""

    prompt_tokens: int
    completion_tokens: int
    models: dict[str, tuple[int, int]] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


def _nonneg_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _parse_usage(value: object) -> SessionUsage | None:
    if not isinstance(value, dict):
        return None
    prompt = value.get("prompt_tokens")
    completion = value.get("completion_tokens")
    if not _nonneg_int(prompt) or not _nonneg_int(completion):
        return None
    models: dict[str, tuple[int, int]] = {}
    raw_models = value.get("models")
    if isinstance(raw_models, dict):
        for name, counts in raw_models.items():
            if not isinstance(name, str) or not name:
                continue
            if isinstance(counts, dict):
                p_tokens = counts.get("prompt_tokens")
                c_tokens = counts.get("completion_tokens")
            elif isinstance(counts, (list, tuple)) and len(counts) == 2:
                p_tokens, c_tokens = counts
            else:
                continue
            if _nonneg_int(p_tokens) and _nonneg_int(c_tokens):
                models[name] = (int(p_tokens), int(c_tokens))
    # ── 去糖：把生成器 sum(p for p, _ in ...) 拆成显式累加 ──
    prompt_from_models = 0
    completion_from_models = 0
    for prompt_val, completion_val in models.values():
        prompt_from_models += prompt_val
        completion_from_models += completion_val
    prompt_total = max(prompt, prompt_from_models)
    completion_total = max(completion, completion_from_models)
    return SessionUsage(prompt_total, completion_total, models)

def _serialize_usage(usage: SessionUsage) -> dict:
    # ── 去糖：把字典推导式 {name: {...} for name, ... in sorted(...)} 拆成显式循环 ──
    models_out = {}
    for name in sorted(usage.models):
        prompt, completion = usage.models[name]
        models_out[name] = {"prompt_tokens": prompt, "completion_tokens": completion}
    return {
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "models": models_out,
    }


def usage_snapshot(llm) -> SessionUsage:
    """Capture an LLM object's accumulated usage into a serializable value."""
    prompt = getattr(llm, "total_prompt_tokens", 0)
    completion = getattr(llm, "total_completion_tokens", 0)
    prompt = int(prompt) if _nonneg_int(prompt) else 0
    completion = int(completion) if _nonneg_int(completion) else 0
    models: dict[str, tuple[int, int]] = {}
    raw_models = getattr(llm, "_usage_by_model", None)
    if isinstance(raw_models, dict):
        for name, counts in raw_models.items():
            if not isinstance(name, str) or not name:
                continue
            if isinstance(counts, (list, tuple)) and len(counts) >= 2:
                # ── 去糖：把 counts[0], counts[1] 显式取值，不依赖隐式切片 ──
                p_tokens = counts[0]
                c_tokens = counts[1]
                if _nonneg_int(p_tokens) and _nonneg_int(c_tokens):
                    models[name] = (int(p_tokens), int(c_tokens))
    # ── 去糖：把隐式真值判断 (if not models and (prompt or completion)) 拆成显式分支 ──
    if len(models) == 0:
        if prompt or completion:
            model_name = getattr(llm, "model", None)
            if isinstance(model_name, str) and model_name:
                models[model_name] = (prompt, completion)
    return SessionUsage(prompt, completion, models)


def apply_usage(llm, usage: SessionUsage | None) -> None:
    """Restore saved usage counters onto an LLM-like object."""
    if usage is None:
        return
    # ── 去糖：把 for name, value in (...) 的元组解包拆成显式三次 setattr ──
    usage_items = (
        ("total_prompt_tokens", usage.prompt_tokens),
        ("total_completion_tokens", usage.completion_tokens),
        ("_usage_by_model", {model: [p, c] for model, (p, c) in usage.models.items()}),
    )
    for attr_name, attr_value in usage_items:
        try:
            setattr(llm, attr_name, attr_value)
        except (AttributeError, TypeError):
            pass


def reset_usage(llm) -> None:
    """Clear accumulated provider usage after a conversation reset."""
    apply_usage(llm, SessionUsage(0, 0, {}))


def save_session(
    messages: list[dict], model: str, session_id: str | None = None, *,
    cwd: str | None = None, usage: SessionUsage | None = None,
) -> str:
    """Save conversation to disk. Returns the session ID."""
    #序列化sessionId
    sid = _normalize_session_id(session_id)
    log.info(
        "[save] 开始: id=%r model=%r 消息数=%d cwd=%r usage=%s",
        sid, model, len(messages), cwd,
        f"prompt={usage.prompt_tokens} completion={usage.completion_tokens}" if usage else None,
    )
    #写入回话Session原子性操作
    result = _write_session(
        messages, model, sid, create_only=False,
        cwd=cwd, usage=usage,
    )
    log.info("[save] 完成: id=%r", result)
    return result


def _write_session(
    messages: list[dict], model: str, session_id: str, *, create_only: bool, cwd: str | None,
    pinned_at: str | None = None, preserve_pinned: bool = True,
    title: str | None = None, preserve_title: bool = True,
    usage: SessionUsage | None = None, preserve_usage: bool = True,
) -> str:
    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    path = SESSIONS_DIR.resolve() / f"{session_id}.json" if create_only else _session_path(session_id)
    existing: dict = {}
    if not create_only and (preserve_pinned or preserve_title or (preserve_usage and usage is None)):
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            loaded = {}
        if isinstance(loaded, dict):
            existing = loaded
    if existing:
        if preserve_pinned and isinstance(existing.get("pinned_at"), str):
            pinned_at = existing["pinned_at"]
        if preserve_title and isinstance(existing.get("title"), str):
            try:
                title = _validate_session_title(existing["title"])
            except ValueError:
                title = None
        if preserve_usage and usage is None:
            usage = _parse_usage(existing.get("usage"))
    data = {
        "id": session_id,
        "model": model,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "messages": messages,
    }
    if cwd:
        data["cwd"] = cwd
    if pinned_at:
        data["pinned_at"] = pinned_at
    if title:
        data["title"] = title
    if usage is not None:
        data["usage"] = _serialize_usage(usage)

    payload = json.dumps(data, ensure_ascii=False, indent=2)
    log.debug(
        "[_write_session] 序列化完成: id=%r payload大小=%d字节 create_only=%s",
        session_id, len(payload), create_only,
    )
    staged = None
    #原子性写入： 先写入临时文件，然后临时文件直接替代
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=".session-", suffix=".tmp", delete=False,
        ) as handle:
            staged = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        log.debug("[_write_session] 临时文件已落盘并fsync: %s", staged)
        if create_only:
            os.link(staged, path)  # publish the complete file without replacing an existing name
            log.debug("[_write_session] create_only: 硬链接 %s → %s", staged, path)
        else:
            staged.replace(path)
            staged = None
            log.info("[_write_session] 原子替换完成: %s", path)
    finally:
        if staged is not None:
            try:
                staged.unlink(missing_ok=True)
                log.debug("[_write_session] 清理临时文件: %s", staged)
            except OSError:
                log.warning("Could not remove temporary session file")
    return session_id


@dataclass(frozen=True)
class SavedSession:
    session_id: str
    model: str
    saved_at: str
    messages: list[dict]
    cwd: str | None = None
    pinned_at: str | None = None
    title: str | None = None
    usage: SessionUsage | None = None

    def retained_turn_starts(self) -> list[int]:
        # ── 去糖：把列表推导式 [i for i in range(...) if ...] 拆成显式 append ──
        has_summary = ContextManager.has_summary_prefix(self.messages)
        start = 2 if has_summary else 0
        turn_starts = []
        for i in range(start, len(self.messages)):
            if self.messages[i]["role"] == "user":
                turn_starts.append(i)
        return turn_starts

    def retained_dialogue(self) -> Iterator[tuple[str, str]]:
        has_summary = ContextManager.has_summary_prefix(self.messages)
        start = 2 if has_summary else 0
        for i in range(start, len(self.messages)):
            message = self.messages[i]
            role = message["role"]
            content = message.get("content")
            # ── 去糖：把隐式 isinstance(content, str) and content.strip() 拆成显式判断 ──
            if role not in ("user", "assistant"):
                continue
            if not isinstance(content, str):
                continue
            if not content.strip():
                continue
            yield role, content

    def to_markdown(self) -> str:
        """Export retained dialogue without including structured tool data."""
        sections = [f"# Session {self.session_id}"]
        for role, content in self.retained_dialogue():
            sections.append(f"## {role.capitalize()}\n\n{content}")
        if len(sections) == 1:
            sections.append("No retained dialogue.")
        return "\n\n".join(sections) + "\n"


def fork_session(saved: SavedSession, before_turn: int) -> str:
    starts = saved.retained_turn_starts()
    log.info("[fork] 开始: 父=%r 轮次数=%d 请求before_turn=%d", saved.session_id, len(starts), before_turn)
    if not 1 <= before_turn <= len(starts):
        log.warning("[fork] 越界: before_turn=%d 不在[1,%d]", before_turn, len(starts))
        raise ValueError(f"Turn {before_turn} is out of range. Retained turns: {len(starts)}.")
    prefix = saved.messages[:starts[before_turn - 1]]
    child_id = _write_session(prefix, saved.model, _new_session_id(), create_only=True, cwd=saved.cwd)
    log.info("[fork] 完成: 父=%r → 子=%r 前缀消息数=%d", saved.session_id, child_id, len(prefix))
    return child_id


def common_message_prefix(left: list[dict], right: list[dict]) -> int:
    # ── 去糖：把 for index, (l, r) in enumerate(zip(...)) 拆成显式索引循环 ──
    limit = min(len(left), len(right))
    for index in range(limit):
        left_json = json.dumps(left[index], sort_keys=True)
        right_json = json.dumps(right[index], sort_keys=True)
        if left_json != right_json:
            return index
    return limit


_FILE_TOOLS = frozenset({"read_file", "write_file", "edit_file"})


@dataclass(frozen=True)
class FileActivity:
    """One stored file-tool request target and how many replies were saved."""

    file_path: str
    tool: str
    requests: int
    recorded_replies: int


@dataclass(frozen=True)
class ToolActivity:
    """One stored tool and how many replies were saved for its requests."""

    tool: str
    requests: int
    recorded_replies: int


def _tool_call_batches(
    messages: list[dict],
) -> Iterator[tuple[list[tuple[str, dict | None, str | None]], set[str], list[dict]]]:
    """Yield (calls, reply_ids) for each stored assistant tool-call message.

    calls holds the top-level tool calls whose function name is a non-empty
    string, as (name, arguments, call_id); arguments is the parsed JSON object
    or None. reply_ids holds the tool_call_id values from the contiguous
    role="tool" messages that directly follow the assistant message.
    """
    index = 0
    while index < len(messages):
        message = messages[index]
        calls = message.get("tool_calls") if message.get("role") == "assistant" else None
        if not isinstance(calls, list):
            index += 1
            continue
        parsed = []
        for call in calls:
            if not isinstance(call, dict):
                continue
            function = call.get("function")
            if not isinstance(function, dict):
                continue
            name = function.get("name")
            if not isinstance(name, str) or not name:
                continue
            raw = function.get("arguments")
            try:
                arguments = json.loads(raw) if isinstance(raw, str) else None
            except ValueError:
                arguments = None
            if not isinstance(arguments, dict):
                arguments = None
            call_id = call.get("id") if isinstance(call.get("id"), str) else None
            parsed.append((name, arguments, call_id))
        reply_ids = set()
        replies = []
        probe = index + 1
        while probe < len(messages) and messages[probe].get("role") == "tool":
            call_id = messages[probe].get("tool_call_id")
            if isinstance(call_id, str):
                reply_ids.add(call_id)
            replies.append(messages[probe])
            probe += 1
        yield parsed, reply_ids, replies
        index = probe


def file_activity(messages: list[dict]) -> list[FileActivity]:
    """Summarize stored file-tool requests without opening the paths or their replies.

    Only the top-level file_path of read_file, write_file and edit_file is used.
    A reply counts when a tool message with the same call ID follows the assistant
    message before another role; a saved reply can be a refusal or an error, so it
    never proves the file changed. Tool output, other arguments and mangled records
    are ignored.
    """
    counts: dict[tuple[str, str], list[int]] = {}
    for calls, reply_ids, _replies in _tool_call_batches(messages):
        valid = []
        for tool, arguments, call_id in calls:
            if tool not in _FILE_TOOLS or arguments is None:
                continue
            path = arguments.get("file_path")
            if not isinstance(path, str) or not path:
                continue
            counts.setdefault((path, tool), [0, 0])[0] += 1
            valid.append((path, tool, call_id))
        for path, tool, call_id in valid:
            if call_id is not None and call_id in reply_ids:
                counts[(path, tool)][1] += 1
    result = [
        FileActivity(path, tool, requests, replies)
        for (path, tool), (requests, replies) in sorted(counts.items())
    ]
    log.info("[file_activity] 消息数=%d → 文件工具条目=%d", len(messages), len(result))
    return result


def tool_activity(messages: list[dict]) -> list[ToolActivity]:
    """Summarize stored tool requests by name without reading arguments or replies.

    Counts every assistant tool call whose function name is a non-empty string,
    including built-in, MCP and agent tools. A reply counts when a tool message
    with the same call ID follows the assistant message before another role; a
    saved reply can be a refusal or an error, so it never proves the tool
    succeeded. Arguments, tool output and mangled records are ignored.
    """
    counts: dict[str, list[int]] = {}
    for calls, reply_ids, _replies in _tool_call_batches(messages):
        for tool, _arguments, call_id in calls:
            counts.setdefault(tool, [0, 0])[0] += 1
            if call_id is not None and call_id in reply_ids:
                counts[tool][1] += 1
    result = [
        ToolActivity(tool, requests, replies)
        for tool, (requests, replies) in sorted(counts.items())
    ]
    log.info("[tool_activity] 消息数=%d → 工具条目=%d", len(messages), len(result))
    return result


@dataclass(frozen=True)
class ToolFailure:
    """One tool and how many saved replies report failure."""

    tool: str
    failed_replies: int
    exit_codes: tuple[int, ...]


_FAILURE_PREFIXES = (
    "Error:",
    "Error running command:",
    "Error executing ",
    "Error running ",
    "Permission denied:",
    "Plan mode is on, so this call was refused:",
    "Sub-agent error:",
    "Sub-agent skipped:",
    "⚠ Blocked:",
)
_EXIT_CODE_RE = re.compile(r"\[exit code: (-?\d+)]")


def tool_failures(messages: list[dict]) -> list[ToolFailure]:
    """Summarize saved replies that report failure without exposing their content.

    Only replies to known tool calls are counted. Nonzero shell exit codes,
    explicit error/refusal prefixes, and blocked calls count as failures;
    arbitrary assistant text and successful command output containing the
    word "error" do not. Non-string and mangled records are ignored.
    """
    counts: dict[str, list] = {}
    for calls, reply_ids, replies in _tool_call_batches(messages):
        tools = {
            call_id: tool
            for tool, _arguments, call_id in calls
            if call_id is not None and call_id in reply_ids
        }
        for reply in replies:
            tool = tools.get(reply.get("tool_call_id"))
            content = reply.get("content")
            if tool is None or not isinstance(content, str):
                continue
            exit_codes = {
                int(raw) for raw in _EXIT_CODE_RE.findall(content) if int(raw) != 0
            }
            if not exit_codes and not content.startswith(_FAILURE_PREFIXES):
                continue
            count, codes = counts.setdefault(tool, [0, set()])
            counts[tool] = [count + 1, codes | exit_codes]
    result = [
        ToolFailure(tool, count, tuple(sorted(codes)))
        for tool, (count, codes) in sorted(counts.items())
    ]
    log.info("[tool_failures] 消息数=%d → 失败工具条目=%d", len(messages), len(result))
    return result


class SessionFormatError(ValueError):
    """A readable file does not contain a session."""


def read_session(session_id: str) -> SavedSession:
    """Read a session without changing it; raise OSError or ValueError on failure."""
    path = _session_path(session_id)
    log.debug("[read_session] 读取: %s", path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        log.warning("[read_session] 读取/解析失败: id=%r 错误=%s", session_id, e)
        raise
    if not isinstance(data, dict):
        log.warning("[read_session] 顶层不是dict: id=%r 实际类型=%s", session_id, type(data).__name__)
        raise SessionFormatError("Expected a session object")

    model = data.get("model")
    if not isinstance(model, str) or not model.strip():
        log.warning("[read_session] model字段非法: id=%r model=%r", session_id, model)
        raise SessionFormatError("Expected a model name")

    messages = data.get("messages")
    if not isinstance(messages, list) or any(
        not isinstance(message, dict) or not isinstance(message.get("role"), str) or not message["role"].strip()
        for message in messages
    ):
        log.warning("[read_session] messages字段非法: id=%r 消息数=%s", session_id, len(messages) if isinstance(messages, list) else type(messages).__name__)
        raise SessionFormatError("Expected messages with roles")

    saved_at = data.get("saved_at")
    cwd = data.get("cwd")
    pinned_at = data.get("pinned_at")
    raw_title = data.get("title")
    title = None
    if isinstance(raw_title, str):
        try:
            title = _validate_session_title(raw_title)
        except ValueError:
            pass
    usage = _parse_usage(data.get("usage"))
    if usage is not None and not usage.models and usage.total_tokens:
        usage = SessionUsage(usage.prompt_tokens, usage.completion_tokens, {model: (usage.prompt_tokens, usage.completion_tokens)})
    log.info(
        "[read_session] 成功: id=%r model=%r 消息数=%d title=%s pinned=%s",
        session_id, model, len(messages), title, pinned_at is not None,
    )
    return SavedSession(
        path.stem, model, saved_at if isinstance(saved_at, str) and saved_at else "?", messages,
        cwd if isinstance(cwd, str) else None,
        pinned_at if isinstance(pinned_at, str) and pinned_at else None,
        title,
        usage,
    )


def set_session_pinned(session_id: str, pinned: bool) -> SavedSession:
    saved = read_session(session_id)
    pinned_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) if pinned else None
    log.info("[pin] %s → pinned_at=%s", session_id, pinned_at)
    _write_session(
        saved.messages, saved.model, saved.session_id, create_only=False, cwd=saved.cwd,
        pinned_at=pinned_at, preserve_pinned=False,
    )
    return read_session(saved.session_id)


def set_session_title(session_id: str, title: str) -> SavedSession:
    title = _validate_session_title(title)
    saved = read_session(session_id)
    _write_session(
        saved.messages, saved.model, saved.session_id, create_only=False, cwd=saved.cwd,
        pinned_at=saved.pinned_at, preserve_pinned=False, title=title, preserve_title=False,
    )
    return read_session(saved.session_id)


def load_session(session_id: str) -> tuple[list[dict], str] | None:
    """Load a saved session. Returns (messages, model) or None."""
    try:
        saved = read_session(session_id)
    except (ValueError, OSError) as e:
        log.info("[load_session] 续聊失败，安静返回None: id=%r 错误=%s", session_id, e)
        return None
    log.info("[load_session] 续聊成功: id=%r model=%r 消息数=%d", session_id, saved.model, len(saved.messages))
    return saved.messages, saved.model


def list_sessions(
    query: str = "", *, cwd: Path | None = None, search_content: bool = False,
    pinned: bool = False, limit: int | None = 20,
) -> list[dict]:
    """List matching sessions, with pinned sessions ahead of recent filenames."""
    query = query.strip().casefold()
    if search_content and not query:
        return []
    log.info(
        "[list_sessions] 查询: query=%r cwd=%s search_content=%s pinned=%s limit=%s",
        query, cwd, search_content, pinned, limit,
    )
    sessions = []
    for f in sorted(SESSIONS_DIR.glob("*.json"), reverse=True):
        if f.stem != _normalize_session_id(f.stem):
            continue
        try:
            saved = read_session(f.stem)
        except (ValueError, OSError):
            continue
        if pinned and not saved.pinned_at:
            continue
        if cwd is not None and (not saved.cwd or Path(saved.cwd) != cwd):
            continue

        if search_content:
            # ── 去糖：把 any(query in content.casefold() for _, content in ...) 拆成显式循环 ──
            matched = False
            for role, content in saved.retained_dialogue():
                if query in content.casefold():
                    matched = True
                    break
            if not matched:
                continue
            # ── 去糖：把 next((content[:80] for role, content in ... if role == "user"), "") 拆成显式查找 ──
            preview = ""
            for role, content in saved.retained_dialogue():
                if role == "user":
                    preview = content[:80]
                    break
        else:
            preview = ""
            for message in saved.messages:
                content = message.get("content")
                if message["role"] == "user" and isinstance(content, str) and content:
                    preview = content[:80]
                    break
            if query:
                # ── 去糖：把 any(query in field.casefold() for field in (...)) 拆成显式循环 ──
                fields_to_check = (f.stem, saved.model, preview, saved.title or "")
                query_matched = False
                for field in fields_to_check:
                    if query in field.casefold():
                        query_matched = True
                        break
                if not query_matched:
                    continue
        record = {"id": f.stem}
        if saved.title is not None:
            record["title"] = saved.title
        record.update({
            "model": saved.model,
            "saved_at": saved.saved_at,
            "preview": preview,
        })
        sessions.append((saved.pinned_at is not None, f.stem, record))

    sessions.sort(key=lambda item: (item[0], item[1]), reverse=True)
    records = [record for _, _, record in sessions]
    result = records[:limit] if limit is not None and limit > 0 else records
    log.info("[list_sessions] 命中 %d 条 (过滤前已丢弃坏文件/越权条目)", len(result))
    return result


@dataclass(frozen=True)
class UsageReport:
    """Recorded token usage summed across saved sessions."""

    sessions: list[SavedSession]
    sessions_without_usage: int
    prompt_tokens: int
    completion_tokens: int
    models: dict[str, tuple[int, int]]

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


def session_usage_report(*, cwd: Path | None = None) -> UsageReport:
    """Collect saved sessions with recorded usage, newest first."""
    log.info("[usage_report] 开始汇总 cwd=%s", cwd)
    sessions: list[SavedSession] = []
    without_usage = 0
    prompt_tokens = 0
    completion_tokens = 0
    models: dict[str, tuple[int, int]] = {}
    for metadata in list_sessions(cwd=cwd, limit=None):
        try:
            saved = read_session(metadata["id"])
        except (ValueError, OSError):
            continue
        if saved.usage is None:
            without_usage += 1
            continue
        sessions.append(saved)
        prompt_tokens += saved.usage.prompt_tokens
        completion_tokens += saved.usage.completion_tokens
        for model, (prompt, completion) in saved.usage.models.items():
            old_prompt, old_completion = models.get(model, (0, 0))
            models[model] = (old_prompt + prompt, old_completion + completion)

    sessions.sort(key=lambda saved: (saved.saved_at, saved.session_id), reverse=True)
    return UsageReport(
        sessions=sessions,
        sessions_without_usage=without_usage,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        models=dict(sorted(models.items())),
    )


def export_all_sessions(destination: Path, *, cwd: Path | None = None) -> list[dict]:
    """Write every retained dialogue and an index into a new directory atomically."""
    destination = destination.resolve()
    if destination.exists() or destination.is_symlink():
        raise ValueError(f"Export destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(mkdtemp(prefix=f".{destination.name}.tmp-", dir=destination.parent))
    try:
        records = []
        for metadata in list_sessions(cwd=cwd, limit=None):
            saved = read_session(metadata["id"])
            filename = f"{saved.session_id}.md"
            (staging / filename).write_text(saved.to_markdown(), encoding="utf-8")
            records.append({
                "id": saved.session_id,
                "model": saved.model,
                "saved_at": saved.saved_at,
                "file": filename,
                "stored_messages": len(saved.messages),
                "retained_turns": len(saved.retained_turn_starts()),
            })
        (staging / "index.json").write_text(
            json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
        staging.replace(destination)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return records
