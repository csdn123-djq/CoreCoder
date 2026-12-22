"""Multi-layer context compression — 语法糖已展开版（功能与 context.py 完全一致）。

原版: context.py
去糖清单:
  1. 海象运算符 `content := m.get("content")`     → 拆成两行赋值 + if 判断
  2. `dict.fromkeys(..., 0)`                       → 手写循环初始化 counts dict
  3. `any(... for marker, ack in ...)` 列表推导   → for + return True
  4. `rest / (2.8 if dense else 3.4)` 嵌套三元    → if-else 显式分支
  5. 多行 f-string `"\n".join(...) + f"..."`      → 显式分步拼接
  6. `m.get("role", "?")` 默认值                   → if-else
  7. `sum(counts.values())`                        → for 累加
  8. `", ".join(sorted(...)[:20])`                 → sorted + slice + join
"""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .llm import LLM

_CJK_RE = re.compile(r"[一-鿿㐀-䶿豈-﫿　-〿＀-･]")
_SYMBOL_RE = re.compile(r"[^\w\s]")


def _approx_tokens(text: str) -> int:
    """Rough token count: CJK ~1.5 chars/token, symbol-dense code ~2.8,
    other prose ~3.4. Flat 3-chars counting reads a Chinese-heavy session at
    half its real size, so compression would trigger too late; round up."""
    cjk = len(_CJK_RE.findall(text))
    rest = len(text) - cjk

    # 原版: dense = rest > 0 and len(_SYMBOL_RE.findall(text)) / len(text) > 0.25
    # 去糖:
    if rest > 0:
        symbol_count = len(_SYMBOL_RE.findall(text))
        ratio = symbol_count / len(text)
        dense = ratio > 0.25
    else:
        dense = False

    # 原版: return math.ceil(cjk / 1.5) + int(rest / (2.8 if dense else 3.4))
    # 去糖:
    cjk_part = math.ceil(cjk / 1.5)

    if dense:
        rest_part = int(rest / 2.8)
    else:
        rest_part = int(rest / 3.4)

    return cjk_part + rest_part


def estimate_tokens(messages: list[dict]) -> int:
    total = 0
    for m in messages:
        # 原版: if isinstance(content := m.get("content"), str) and content:
        # 去糖: 先取 content, 再判类型 + 判非空
        content = m.get("content")
        if isinstance(content, str) and content:
            total += _approx_tokens(content)

        # 原版: if m.get("tool_calls"):
        if m.get("tool_calls"):
            total += _approx_tokens(str(m["tool_calls"]))

    return total


def context_usage(messages: list[dict]) -> dict:
    """Break down the message buffer using the compactor's token estimate."""

    # 原版: counts = dict.fromkeys(("dialogue", "summary", "tool_calls", "tool_results", "other"), 0)
    # 去糖: 手写循环初始化
    keys = ("dialogue", "summary", "tool_calls", "tool_results", "other")
    counts = {}
    for k in keys:
        counts[k] = 0

    by_role = {"user": "dialogue", "assistant": "dialogue", "tool": "tool_results"}

    # 原版: summary_end = 2 if ContextManager.has_summary_prefix(messages) else 0
    if ContextManager.has_summary_prefix(messages):
        summary_end = 2
    else:
        summary_end = 0

    unestimated = 0

    for index, message in enumerate(messages):
        content = message.get("content")

        if isinstance(content, str):
            # 原版: component = "summary" if index < summary_end else by_role.get(message.get("role"), "other")
            if index < summary_end:
                component = "summary"
            else:
                role = message.get("role")
                component = by_role.get(role, "other")

            counts[component] += _approx_tokens(content)

        elif content is not None:
            unestimated += 1

        # 原版: if calls := message.get("tool_calls"):
        calls = message.get("tool_calls")
        if calls:
            counts["tool_calls"] += _approx_tokens(str(calls))

    # 原版: return {"estimated_tokens": sum(counts.values()), ...}
    # 去糖:
    total_tokens = 0
    for v in counts.values():
        total_tokens += v

    return {
        "estimated_tokens": total_tokens,
        "by_component": counts,
        "unestimated_content_messages": unestimated,
    }


class ContextManager:
    def __init__(self, max_tokens: int = 128_000):
        self.max_tokens = max_tokens
        # layer thresholds (fraction of max_tokens)
        self._snip_at = int(max_tokens * 0.50)     # 50% -> snip tool outputs
        self._summarize_at = int(max_tokens * 0.70)  # 70% -> LLM summarize
        self._collapse_at = int(max_tokens * 0.90)   # 90% -> hard collapse

    @property
    def compaction_thresholds(self) -> tuple[int, int, int]:
        return self._snip_at, self._summarize_at, self._collapse_at

    def maybe_compress(self, messages: list[dict], llm: "LLM | None" = None, *, force: bool = False) -> bool:
        """Apply compression layers as needed. Returns True if any compression happened."""
        current = estimate_tokens(messages)
        compressed = False

        # Layer 1: snip verbose tool outputs
        if force or current > self._snip_at:
            if self._snip_tool_outputs(messages):
                compressed = True
                current = estimate_tokens(messages)

        # Layer 2: LLM-powered summarization of old turns
        layer2_trigger = current > self._summarize_at or (force and len(messages) > 10)
        if layer2_trigger and len(messages) > 10:
            if self._summarize_old(messages, llm, keep_recent=8):
                compressed = True
                current = estimate_tokens(messages)

        # Layer 3: hard collapse - last resort
        if current > self._collapse_at and len(messages) > 4:
            self._hard_collapse(messages, llm)
            compressed = True

        return compressed

    @staticmethod
    def _snip_tool_outputs(messages: list[dict]) -> bool:
        """Layer 1: Truncate tool results over 1500 chars to their first/last lines."""
        changed = False
        for m in messages:
            if m.get("role") != "tool":
                continue

            content = m.get("content")
            if not isinstance(content, str) or len(content) <= 1500:
                continue

            lines = content.splitlines()
            if len(lines) <= 6:
                continue

            # keep first 3 + last 3 lines
            # 原版:
            #     snipped = (
            #         "\n".join(lines[:3])
            #         + f"\n... ({len(lines)} lines, snipped to save context) ...\n"
            #         + "\n".join(lines[-3:])
            #     )
            # 去糖:
            head = "\n".join(lines[:3])
            tail = "\n".join(lines[-3:])
            total_lines = len(lines)
            middle = f"\n... ({total_lines} lines, snipped to save context) ...\n"
            snipped = head + middle + tail

            m["content"] = snipped
            changed = True

        return changed

    @staticmethod
    def _safe_split(messages: list[dict], keep_recent: int) -> int:
        """Index where the kept tail should start."""
        # 原版: split = max(0, len(messages) - keep_recent)
        candidate = len(messages) - keep_recent
        if candidate < 0:
            split = 0
        else:
            split = candidate

        while split > 0 and messages[split].get("role") == "tool":
            split -= 1

        return split

    _SUMMARY_MARKER = "[Context compressed - conversation summary]"
    _COLLAPSE_MARKER = "[Hard context reset]"
    _SUMMARY_ACK = "Got it, I have the context from our earlier conversation."
    _COLLAPSE_ACK = "Context restored. Continuing from where we left off."

    @classmethod
    def has_summary_prefix(cls, messages: list[dict]) -> bool:
        if len(messages) < 2:
            return False
        if messages[0].get("role") != "user":
            return False

        content = messages[0].get("content")
        if not isinstance(content, str):
            return False

        # 原版:
        #     return any(
        #         content.startswith(marker + "\n") and messages[1] == {"role": "assistant", "content": ack}
        #         for marker, ack in ((cls._SUMMARY_MARKER, cls._SUMMARY_ACK), (cls._COLLAPSE_MARKER, cls._COLLAPSE_ACK))
        #     )
        # 去糖:
        pairs = (
            (cls._SUMMARY_MARKER, cls._SUMMARY_ACK),
            (cls._COLLAPSE_MARKER, cls._COLLAPSE_ACK),
        )
        for marker, ack in pairs:
            if content.startswith(marker + "\n"):
                expected = {"role": "assistant", "content": ack}
                if messages[1] == expected:
                    return True

        return False

    @classmethod
    def _split_prior_summary(cls, messages: list[dict]) -> tuple[str, list[dict]]:
        """Separate a summary this manager wrote from the turns after it."""
        if len(messages) < 2:
            return "", messages

        if messages[0].get("role") != "user":
            return "", messages

        # 原版: head = raw if isinstance(raw := messages[0].get("content"), str) else ""
        raw = messages[0].get("content")
        if isinstance(raw, str):
            head = raw
        else:
            head = ""

        for marker in (cls._SUMMARY_MARKER, cls._COLLAPSE_MARKER):
            if head.startswith(marker):
                prior = head[len(marker):].lstrip("\n")
                rest = messages[1:]

                if rest and rest[0].get("role") == "assistant":
                    rest = rest[1:]

                return prior, rest

        return "", messages

    def _summarize_old(self, messages: list[dict], llm: "LLM | None",
                       keep_recent: int = 8) -> bool:
        """Layer 2: Summarize old conversation, keep recent messages intact."""
        if len(messages) <= keep_recent:
            return False

        split = self._safe_split(messages, keep_recent)
        old = messages[:split]
        tail = messages[split:]

        prior, fresh = self._split_prior_summary(old)

        if prior and not fresh:
            return False

        summary = self._get_summary(fresh, llm)

        if prior:
            # 原版: summary = f"{prior}\n{summary}"
            summary = prior + "\n" + summary

        messages.clear()
        messages.append({
            "role": "user",
            "content": self._SUMMARY_MARKER + "\n" + summary,
        })
        messages.append({
            "role": "assistant",
            "content": self._SUMMARY_ACK,
        })
        messages.extend(tail)
        return True

    def _hard_collapse(self, messages: list[dict], llm: "LLM | None"):
        """Layer 3: Emergency compression. Keep only last 4 messages + summary."""
        # 原版: split = self._safe_split(messages, 4 if len(messages) > 4 else 2)
        if len(messages) > 4:
            keep = 4
        else:
            keep = 2

        split = self._safe_split(messages, keep)
        tail = messages[split:]

        prior, fresh = self._split_prior_summary(messages[:split])

        # 原版: summary = self._get_summary(fresh, llm) if fresh else ""
        if fresh:
            summary = self._get_summary(fresh, llm)
        else:
            summary = ""

        if prior:
            # 原版: summary = f"{prior}\n{summary}" if summary else prior
            if summary:
                summary = prior + "\n" + summary
            else:
                summary = prior

        messages.clear()
        messages.append({
            "role": "user",
            "content": self._COLLAPSE_MARKER + "\n" + summary,
        })
        messages.append({
            "role": "assistant",
            "content": self._COLLAPSE_ACK,
        })
        messages.extend(tail)

    def _get_summary(self, messages: list[dict], llm: "LLM | None") -> str:
        """Generate summary via LLM or fallback to extraction."""
        flat = self._flatten(messages)

        if llm:
            try:
                system_prompt = (
                    "Compress this conversation into a brief summary. "
                    "Preserve: file paths edited, key decisions made, "
                    "errors encountered, current task state. "
                    "Drop: verbose command output, code listings, "
                    "redundant back-and-forth."
                )
                user_prompt = flat[:15000]

                resp = llm.chat(
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                )
                return resp.content
            except Exception:  # noqa: BLE001, S110
                # summarization is best-effort; fall back to extraction below
                pass

        # fallback: extract key lines
        return self._extract_key_info(messages)

    @staticmethod
    def _flatten(messages: list[dict]) -> str:
        parts = []
        for m in messages:
            # 原版: role = m.get("role", "?")
            if "role" in m:
                role = m["role"]
            else:
                role = "?"

            # 原版: if isinstance(text := m.get("content"), str) and text:
            text = m.get("content")
            if isinstance(text, str) and text:
                parts.append(f"[{role}] {text[:400]}")

        return "\n".join(parts)

    @staticmethod
    def _extract_key_info(messages: list[dict]) -> str:
        """Fallback: extract file paths, errors, and decisions without LLM."""
        files_seen = set()
        errors = []

        for m in messages:
            # 原版: if not isinstance(text := m.get("content"), str) or not text:
            text = m.get("content")
            if not isinstance(text, str):
                continue
            if not text:
                continue

            # extract file paths
            for match in re.finditer(r'[\w./\-]+\.\w{1,5}', text):
                files_seen.add(match.group())

            # extract error lines
            for line in text.splitlines():
                lower_line = line.lower()
                if "error" in lower_line:
                    errors.append(line.strip()[:150])

        parts = []

        # 原版: if files_seen: parts.append(f"Files touched: {', '.join(sorted(files_seen)[:20])}")
        if files_seen:
            sorted_files = sorted(files_seen)
            top20 = sorted_files[:20]
            files_str = ", ".join(top20)
            parts.append("Files touched: " + files_str)

        # 原版: if errors: parts.append(f"Errors seen: {'; '.join(errors[:5])}")
        if errors:
            top5 = errors[:5]
            errors_str = "; ".join(top5)
            parts.append("Errors seen: " + errors_str)

        # 原版: return "\n".join(parts) or "(no extractable context)"
        if parts:
            return "\n".join(parts)
        else:
            return "(no extractable context)"
