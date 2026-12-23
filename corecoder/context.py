"""Multi-layer context compression.

Claude Code uses a 4-layer strategy:
  1. HISTORY_SNIP   - trim old tool outputs to a one-line summary
  2. Microcompact   - LLM-powered summary of old turns (cached)
  3. CONTEXT_COLLAPSE - aggressive compression when nearing hard limit
  4. Autocompact    - periodic background compaction

CoreCoder implements the same idea in 3 layers:
  Layer 1 (tool_snip)   - replace verbose tool results with truncated versions
  Layer 2 (summarize)   - LLM-powered summary of old conversation
  Layer 3 (hard_collapse) - last resort: drop everything except summary + recent
"""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .llm import LLM

_CJK_RE = re.compile(r"[一-鿿㐀-䶿豈-﫿　-〿＀-･]")
_SYMBOL_RE = re.compile(r"[^\w\s]")


def _approx_tokens(text: str) -> int:
    """粗略估算 token 数。

    对齐文章观点：「它不准，真要准得上 tokenizer。但压缩判断要的不是
    精确值，是『现在大概到几成了』这个量级感」——在「够用就好」和
    「精确但重」之间，明确选了前者：零依赖、零开销。

    分桶系数（每多少字符约等于 1 个 token）：
      CJK 中文      ~1.5 字符/token   （中文一字一 token，最费）
      符号密集代码  ~2.8 字符/token   （代码里符号多，按代码估）
      其他英文散文  ~3.4 字符/token   （英文大约 3-4 字符一 token）

    为什么不平摊除以 3？因为「扁平按 3 算会把中文为主的会话读成一半
    大小，压缩触发得太晚」——所以按字符类型分桶，并向上取整。
    """
    #数出"看起来像中文"的字符个数
    cjk = len(_CJK_RE.findall(text))
    # 剩下的 = 总长 - 中文
    rest = len(text) - cjk

    # 判定是不是「符号密集」：符号占比 > 25% 就按代码的桶来估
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
    print(f"  [_approx_tokens] 符号占比 > 25% : {dense} ,中文Tokens :{cjk_part},剩下部分的Token: {rest_part}")
    return cjk_part + rest_part


def estimate_tokens(messages: list[dict]) -> int:
    total = 0
    print(f"  [estimate_tokens] 遍历 {len(messages)} 条消息")
    for i, m in enumerate(messages):
        if isinstance(content := m.get("content"), str) and content:
            t = _approx_tokens(content)
            total += t
            print(f"    [{i}] role={m.get('role')} content_str ->Token需要：{t}")
        elif m.get("content") is not None:
            print(f"    [{i}] role={m.get('role')} content={type(m.get('content')).__name__} (非字符串,不计入)")
        if m.get("tool_calls"):
            t = _approx_tokens(str(m["tool_calls"]))
            total += t
            print(f"    [{i}] role={m.get('role')} tool_calls ->Token需要：{t}")
    print(f"  [estimate_tokens] 合计 = {total}")
    return total


def context_usage(messages: list[dict]) -> dict:
    """Break down the message buffer using the compactor's token estimate."""
    counts = dict.fromkeys(("dialogue", "summary", "tool_calls", "tool_results", "other"), 0)
    by_role = {"user": "dialogue", "assistant": "dialogue", "tool": "tool_results"}
    summary_end = 2 if ContextManager.has_summary_prefix(messages) else 0
    unestimated = 0
    for index, message in enumerate(messages):
        content = message.get("content")
        if isinstance(content, str):
            component = "summary" if index < summary_end else by_role.get(message.get("role"), "other")
            counts[component] += _approx_tokens(content)
        elif content is not None:
            unestimated += 1
        if calls := message.get("tool_calls"):
            counts["tool_calls"] += _approx_tokens(str(calls))
    return {"estimated_tokens": sum(counts.values()), "by_component": counts,
            "unestimated_content_messages": unestimated}


class ContextManager:
    def __init__(self, max_tokens: int = 128_000):
        self.max_tokens = max_tokens
        # layer thresholds (fraction of max_tokens)
        self._snip_at = int(max_tokens * 0.50)    # 50% -> snip tool outputs
        self._summarize_at = int(max_tokens * 0.70)  # 70% -> LLM summarize
        self._collapse_at = int(max_tokens * 0.90)   # 90% -> hard collapse

    @property
    def compaction_thresholds(self) -> tuple[int, int, int]:
        return self._snip_at, self._summarize_at, self._collapse_at

    def maybe_compress(self, messages: list[dict], llm: LLM | None = None, *, force: bool = False) -> bool:
        """Apply compression layers as needed. Returns True if any compression happened."""
        current = estimate_tokens(messages)
        compressed = False
        print(f"\n[maybe_compress] 开始: max_tokens={self.max_tokens}  messages={len(messages)}  current={current}  force={force}")
        print(f"[maybe_compress] 阈值: _snip_at={self._snip_at}  _summarize_at={self._summarize_at}  _collapse_at={self._collapse_at}")

        # Layer 1: snip verbose tool outputs
        layer1_trigger = force or current > self._snip_at
        print(f"[maybe_compress] Layer 1 条件: force={force} or current({current}) > _snip_at({self._snip_at}) = {layer1_trigger}")
        if layer1_trigger:
            snipped = self._snip_tool_outputs(messages)
            print(f"[maybe_compress] Layer 1 _snip_tool_outputs 返回: {snipped}")
            if snipped:
                compressed = True
                current = estimate_tokens(messages)
                print(f"[maybe_compress] Layer 1 触发后: current={current}")

        # Layer 2: LLM-powered summarization of old turns
        layer2_trigger = current > self._summarize_at or (force and len(messages) > 10)
        layer2_count = len(messages) > 10
        print(f"[maybe_compress] Layer 2 条件: current({current}) > _summarize_at({self._summarize_at}) = {current > self._summarize_at}  (force & len>10) = {force and len(messages) > 10}  且 len(messages)={len(messages)} > 10 = {layer2_count}")
        if layer2_trigger and layer2_count:
            summarized = self._summarize_old(messages, llm, keep_recent=8)
            print(f"[maybe_compress] Layer 2 _summarize_old 返回: {summarized}")
            if summarized:
                compressed = True
                current = estimate_tokens(messages)
                print(f"[maybe_compress] Layer 2 触发后: current={current}  messages={len(messages)}")

        # Layer 3: hard collapse - last resort
        layer3_trigger = current > self._collapse_at and len(messages) > 4
        print(f"[maybe_compress] Layer 3 条件: current({current}) > _collapse_at({self._collapse_at}) = {current > self._collapse_at}  且 len(messages)={len(messages)} > 4 = {len(messages) > 4}")
        if layer3_trigger:
            self._hard_collapse(messages, llm)
            compressed = True
            current = estimate_tokens(messages)
            print(f"[maybe_compress] Layer 3 触发后: current={current}  messages={len(messages)}")

        print(f"[maybe_compress] 结束: compressed={compressed}  current={current}  messages={len(messages)}")
        return compressed

    @staticmethod
    def _snip_tool_outputs(messages: list[dict]) -> bool:
        """Layer 1: Truncate tool results over 1500 chars to their first/last lines.

        This mirrors Claude Code's HISTORY_SNIP which replaces old tool outputs
        with a one-line summary to reclaim context space.
        """
        print(f"  [_snip_tool_outputs] 进入: 遍历 {len(messages)} 条消息")
        changed = False
        for i, m in enumerate(messages):
            if m.get("role") != "tool":
                continue
            content = m.get("content")
            if not isinstance(content, str) or len(content) <= 1500:
                print(f"    [{i}] tool content len={len(content) if isinstance(content, str) else 'N/A'} <= 1500, 跳过")
                continue
            lines = content.splitlines()
            if len(lines) <= 6:
                print(f"    [{i}] tool 行数={len(lines)} <= 6, 跳过")
                continue
            # keep first 3 + last 3 lines
            snipped = (
                "\n".join(lines[:3])
                + f"\n... ({len(lines)} lines, snipped to save context) ...\n"
                + "\n".join(lines[-3:])
            )
            m["content"] = snipped
            changed = True
            print(f"    [{i}] tool 截断: {len(content)}字符/{len(lines)}行 -> {len(snipped)}字符/{len(snipped.splitlines())}行")
        print(f"  [_snip_tool_outputs] 返回 changed={changed}")
        return changed

    @staticmethod
    def _safe_split(messages: list[dict], keep_recent: int) -> int:
        """Index where the kept tail should start.

        Walk the boundary back so a 'tool' result is never separated from the
        assistant message whose tool_calls produced it - an orphaned tool
        message has no preceding tool_calls and OpenAI-compatible APIs reject it.
        """
        split = max(0, len(messages) - keep_recent)
        print(f"  [_safe_split] 进入: len(messages)={len(messages)}  keep_recent={keep_recent}  初始 split={split}")
        backtracked = 0
        while split > 0 and messages[split].get("role") == "tool":
            print(f"    split={split} role={messages[split].get('role')} (tool), 回退")
            split -= 1
            backtracked += 1
        final_role = messages[split].get("role") if split < len(messages) else "N/A"
        print(f"  [_safe_split] 回退 {backtracked} 次 -> split={split}  role={final_role}")
        return split

    _SUMMARY_MARKER = "[Context compressed - conversation summary]"
    _COLLAPSE_MARKER = "[Hard context reset]"
    _SUMMARY_ACK = "Got it, I have the context from our earlier conversation."
    _COLLAPSE_ACK = "Context restored. Continuing from where we left off."

    @classmethod
    def has_summary_prefix(cls, messages: list[dict]) -> bool:
        if len(messages) < 2 or messages[0].get("role") != "user":
            return False
        content = messages[0].get("content")
        if not isinstance(content, str):
            return False
        return any(
            content.startswith(marker + "\n") and messages[1] == {"role": "assistant", "content": ack}
            for marker, ack in ((cls._SUMMARY_MARKER, cls._SUMMARY_ACK), (cls._COLLAPSE_MARKER, cls._COLLAPSE_ACK))
        )

    @classmethod
    def _split_prior_summary(cls, messages: list[dict]) -> tuple[str, list[dict]]:
        """Separate a summary this manager wrote from the turns after it.

        Re-summarizing a summary loses detail a little at a time: after a few
        compressions an early fact is gone even though every step looked
        reasonable. Carry the earlier summary forward verbatim and summarize
        only the turns that arrived since.
        """
        print(f"    [_split_prior_summary] 进入: messages={len(messages)}")
        if len(messages) >= 2 and messages[0].get("role") == "user":
            head = raw if isinstance(raw := messages[0].get("content"), str) else ""
            print(f"      head 前80字符: {head!r:.80}")
            for marker in (cls._SUMMARY_MARKER, cls._COLLAPSE_MARKER):
                if head.startswith(marker):
                    prior = head[len(marker):].lstrip("\n")
                    rest = messages[1:]
                    print(f"      匹配 marker: {marker!r}")
                    if rest and rest[0].get("role") == "assistant":
                        rest = rest[1:]
                        print(f"      丢弃 ACK 消息, rest={len(rest)} 条")
                    print(f"      返回: prior={prior!r:.60}  rest={len(rest)} 条")
                    return prior, rest
        print(f"      无摘要前缀, 返回 prior='' rest={len(messages)} 条")
        return "", messages

    def _summarize_old(self, messages: list[dict], llm: LLM | None,
                       keep_recent: int = 8) -> bool:
        """Layer 2: Summarize old conversation, keep recent messages intact."""
        print(f"\n  [_summarize_old] 进入: messages={len(messages)}  keep_recent={keep_recent}")
        if len(messages) <= keep_recent:
            print(f"  [_summarize_old] 消息数 <= keep_recent, 直接返回 False")
            return False

        split = self._safe_split(messages, keep_recent)
        old = messages[:split]
        tail = messages[split:]
        print(f"  [_summarize_old] _safe_split 结果: split={split}  old={len(old)} 条  tail={len(tail)} 条")
        print(f"  [_summarize_old] tail 起始消息 role={tail[0].get('role') if tail else 'N/A'}")

        prior, fresh = self._split_prior_summary(old)
        print(f"  [_summarize_old] _split_prior_summary: prior={prior!r:.80}  fresh={len(fresh)} 条")
        if prior and not fresh:
            print(f"  [_summarize_old] 有旧摘要但无新消息, 返回 False (无需再摘要)")
            return False
        summary = self._get_summary(fresh, llm)
        print(f"  [_summarize_old] _get_summary 结果: {summary!r:.100}")
        if prior:
            summary = f"{prior}\n{summary}"
            print(f"  [_summarize_old] 拼接旧摘要后: {summary!r:.100}")

        messages.clear()
        messages.append({
            "role": "user",
            "content": f"{self._SUMMARY_MARKER}\n{summary}",
        })
        messages.append({
            "role": "assistant",
            "content": self._SUMMARY_ACK,
        })
        messages.extend(tail)
        print(f"  [_summarize_old] 重建后: messages={len(messages)} 条  (摘要+ACK + {len(tail)} 条 tail)")
        print(f"  [_summarize_old] 返回 True")
        return True

    def _hard_collapse(self, messages: list[dict], llm: LLM | None):
        """Layer 3: Emergency compression. Keep only last 4 messages + summary."""
        print(f"\n  [_hard_collapse] 进入: messages={len(messages)}")
        keep = 4 if len(messages) > 4 else 2
        print(f"  [_hard_collapse] keep_recent={keep}")
        split = self._safe_split(messages, keep)
        tail = messages[split:]
        print(f"  [_hard_collapse] split={split}  tail={len(tail)} 条")
        prior, fresh = self._split_prior_summary(messages[:split])
        print(f"  [_hard_collapse] prior={prior!r:.60}  fresh={len(fresh)} 条")
        summary = self._get_summary(fresh, llm) if fresh else ""
        print(f"  [_hard_collapse] summary={summary!r:.80}")
        if prior:
            summary = f"{prior}\n{summary}" if summary else prior
            print(f"  [_hard_collapse] 拼接旧摘要: {summary!r:.80}")

        messages.clear()
        messages.append({
            "role": "user",
            "content": f"{self._COLLAPSE_MARKER}\n{summary}",
        })
        messages.append({
            "role": "assistant",
            "content": self._COLLAPSE_ACK,
        })
        messages.extend(tail)
        print(f"  [_hard_collapse] 重建后: messages={len(messages)} 条  (摘要+ACK + {len(tail)} 条 tail)")

    def _get_summary(self, messages: list[dict], llm: LLM | None) -> str:
        """Generate summary via LLM or fallback to extraction."""
        print(f"    [_get_summary] 进入: messages={len(messages)}  llm={'有' if llm else 'None'}")
        flat = self._flatten(messages)
        print(f"    [_get_summary] flat 长度={len(flat)} 字符  前100字符: {flat!r:.100}")

        if llm:
            print(f"    [_get_summary] 走 LLM 摘要路径")
            try:
                resp = llm.chat(
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "Compress this conversation into a brief summary. "
                                "Preserve: file paths edited, key decisions made, "
                                "errors encountered, current task state. "
                                "Drop: verbose command output, code listings, "
                                "redundant back-and-forth."
                            ),
                        },
                        {"role": "user", "content": flat[:15000]},
                    ],
                )
                print(f"    [_get_summary] LLM 返回: {resp.content!r:.1000}")
                return resp.content
            except Exception as e:  # noqa: BLE001, S110
                print(f"    [_get_summary] LLM 失败: {type(e).__name__}: {e}, 走 fallback")
                pass

        # fallback: extract key lines
        print(f"    [_get_summary] 走 fallback _extract_key_info")
        result = self._extract_key_info(messages)
        print(f"    [_get_summary] fallback 结果: {result!r:.100}")
        return result

    @staticmethod
    def _flatten(messages: list[dict]) -> str:
        parts = []
        for m in messages:
            role = m.get("role", "?")
            if isinstance(text := m.get("content"), str) and text:
                parts.append(f"[{role}] {text[:400]}")
        return "\n".join(parts)

    @staticmethod
    def _extract_key_info(messages: list[dict]) -> str:
        """Fallback: extract file paths, errors, and decisions without LLM."""
        import re
        files_seen = set()
        errors = []

        for m in messages:
            if not isinstance(text := m.get("content"), str) or not text:
                continue
            # extract file paths
            for match in re.finditer(r'[\w./\-]+\.\w{1,5}', text):
                files_seen.add(match.group())
            # extract error lines
            for line in text.splitlines():
                if "error" in line.lower():
                    errors.append(line.strip()[:150])

        parts = []
        if files_seen:
            parts.append(f"Files touched: {', '.join(sorted(files_seen)[:20])}")
        if errors:
            parts.append(f"Errors seen: {'; '.join(errors[:5])}")
        result = "\n".join(parts) or "(no extractable context)"
        print(f"      [_extract_key_info] files={len(files_seen)} errors={len(errors)} -> {result!r:.80}")
        return result
