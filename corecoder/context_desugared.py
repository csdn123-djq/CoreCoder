"""Multi-layer context compression — 语法糖已展开版（功能与 context.py 完全一致）。

═══════════════════════════════════════════════════════════════════════
设计解读（对齐 article/04-context.md《用有限的窗口，扛住一个长任务》）
═══════════════════════════════════════════════════════════════════════

agent 有一个绕不过去的物理约束：上下文窗口就那么大。而编码任务极其能产
token —— 读一个一千行的文件、跑一次测试、grep 一下，全进了历史。窗口
塞满要么 API 报错，要么砍历史；砍不好 agent 就会「忘事」。

Claude Code 用四层策略，CoreCoder 蒸馏成三层，核心思路一致：
  1. 分层：从轻到重，能用便宜手段省出来的，绝不动用贵手段
  2. 惰性触发：只在真要撞墙时才花力气，绝大多数调用什么都不做
  3. 优先压陈旧信息：工具输出有保质期，二十轮前的 grep 结果是死重量

三层阈值（窗口使用率）：
  Layer 1 _snip_tool_outputs  50%  → 纯文本截断，不调模型，最便宜
  Layer 2 _summarize_old      70%  → LLM 给旧对话写摘要，较贵
  Layer 3 _hard_collapse      90%  → 硬折叠，最后手段，宁可丢也要活下去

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

# ── 字符分类的正则（用于 token 估算的粗略分桶）─────────────────────────
_CJK_RE = re.compile(r"[一-鿿㐀-䶿豈-﫿　-〿＀-･]")      # 中日韩字符
_SYMBOL_RE = re.compile(r"[^\w\s]")                       # 符号（代码里密集出现）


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

    return cjk_part + rest_part


def estimate_tokens(messages: list[dict]) -> int:
    """估算整个消息列表的 token 总量。

    遍历每条消息：纯文本 content 按字符估；tool_calls 也按字符串估进去
    （function calling 的 JSON 结构同样占窗口）。
一个完整轮次的 messages 如下展示： role - content 的格式
system：字符串	—	永远 1 条，排最前
user：字符串	—	每轮用户输入
assistant：	字符串 或 None	tool_calls（调工具时）/ reasoning_content（think 模型时）	LLM 的回答
tool： 	字符串	tool_call_id（必填，配对用）	每次工具执行完
    """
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
    """把消息缓冲区按组件拆开统计 token 用量（给 /context 之类的命令看的）。

    组件分类：
      dialogue     普通 user/assistant 对话
      summary      已被压缩成摘要的前 2 条（SUMMARY_MARKER + ACK）
      tool_calls   assistant 发起的工具调用本身
      tool_results tool 角色的执行输出
      other        兜底
    """

    # 原版: counts = dict.fromkeys(("dialogue", "summary", "tool_calls", "tool_results", "other"), 0)
    # 去糖: 手写循环初始化
    keys = ("dialogue", "summary", "tool_calls", "tool_results", "other")
    counts = {}
    for k in keys:
        counts[k] = 0

    by_role = {"user": "dialogue", "assistant": "dialogue", "tool": "tool_results"}

    # 如果开头是「摘要 + 确认」两条消息，前 2 条归为 summary 组件
    # 原版: summary_end = 2 if ContextManager.has_summary_prefix(messages) else 0
    if ContextManager.has_summary_prefix(messages):
        summary_end = 2
    else:
        summary_end = 0

    unestimated = 0

    for index, message in enumerate(messages):
        content = message.get("content")

        if isinstance(content, str):
            # 前 summary_end 条算摘要，其余按 role 归类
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
    """三层上下文压缩调度器。

    对齐文章：「maybe_compress 是调度者，它先估算当前用了多少 token，
    然后从轻到重地按需施加每一层，每施加一层就重新估一次，够了就停」。

    每次发请求前、每轮工具执行后都会喊一声，但绝大多数时候窗口没满，
    什么都不做就返回 —— 压缩是惰性的。
    """

    def __init__(self, max_tokens: int = 128_000):
        self.max_tokens = max_tokens
        # 三层触发阈值（占 max_tokens 的比例）
        self._snip_at = int(max_tokens * 0.50)      # 50% → 截断臃肿的工具输出（最便宜）
        self._summarize_at = int(max_tokens * 0.70)  # 70% → LLM 摘要旧对话（较贵）
        self._collapse_at = int(max_tokens * 0.90)   # 90% → 硬折叠（最后手段）

    @property
    def compaction_thresholds(self) -> tuple[int, int, int]:
        return self._snip_at, self._summarize_at, self._collapse_at

    def maybe_compress(self, messages: list[dict], llm: "LLM | None" = None, *, force: bool = False) -> bool:
        """按窗口使用率从轻到重施加压缩，返回是否发生了任何压缩。

        关键调度逻辑：每压完一层就重新估算 token
        —— 可能第一层截断完，就已经降到安全线以下，后面两层根本不必执行。
        """
        current = estimate_tokens(messages)
        compressed = False

        # Layer 1: snip verbose tool outputs（纯文本，不调模型，最便宜）
        if force or current > self._snip_at:
            if self._snip_tool_outputs(messages):
                compressed = True
                current = estimate_tokens(messages)

        # Layer 2: LLM-powered summarization of old turns（调模型，较贵）
        #or： 两者任意成立一种，即为true：  (force and len(messages) > 10) -> 用户强制压缩 + 消息条数超过 10 条 → 强制触发
        layer2_trigger = current > self._summarize_at or (force and len(messages) > 10)
        if layer2_trigger and len(messages) > 10:
            if self._summarize_old(messages, llm, keep_recent=8):
                compressed = True
                current = estimate_tokens(messages)

        # Layer 3: hard collapse - last resort（90% 才动，宁可丢也要活下去）
        if current > self._collapse_at and len(messages) > 4:
            self._hard_collapse(messages, llm)
            compressed = True

        return compressed

    @staticmethod
    def _snip_tool_outputs(messages: list[dict]) -> bool:
        """Layer 1：把超过 1500 字符的 tool 输出截成「头 3 行 + 尾 3 行」。

        为什么留头尾而不是只截开头？因为命令输出最有用的信息常在两端：
        开头说明：在干什么，，动作的背景是啥
        结尾说明： 结果和报错，中间的过程可以丢。
        """
        changed = False
        for m in messages:
            # massage = role + content 组成，role有四种（user，system、tool、assistant）
            if m.get("role") != "tool":
                continue

            content = m.get("content")
            if not isinstance(content, str) or len(content) <= 1500:
                continue
            # 将多行字符串 content 按照换行符切分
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
            # 不是"中间内容"——是插在头尾之间的一行「跳过提示」
            skip_notice = f"\n... ({total_lines} lines, snipped to save context) ...\n"
            snipped = head + skip_notice + tail

            m["content"] = snipped
            changed = True

        return changed

    @staticmethod
    def _safe_split(messages: list[dict], keep_recent: int) -> int:
        """计算「保留最近 N 条」的切分点，并保证切分点不会切在 tool 消息上。
        铁律：一条带 tool_calls 的 assistant 消息，后面必须跟着配对的 tool 回复，少一个 OpenAI 兼容 API 都会拒。
        如果切分点恰好落在一条 tool 回复上：尾巴以 tool 开头，而产生它的
        那条 assistant(tool_calls) 被切到前面压进摘要里没了 → 这条 tool
        回复成了孤儿，前面找不到对应 tool_calls → 下次请求 API 当场拒绝。

        解法：切分点往前退，直到边界那条消息不再是 tool。就这么一个while 循环，短得不能再短；
        但少了它，压缩就是定时炸弹——平时不响，偏在长对话、窗口吃紧、最不该出事的时候炸。

        这种 bug 有一切「隐蔽 bug」的特征：依赖跨越多条消息的不变式，
        平时不触发，只在「切分点恰好落在工具调用中间」才暴露。
        """
        # 原版: split = max(0, len(messages) - keep_recent)
        candidate = len(messages) - keep_recent
        if candidate < 0:
            split = 0
        else:
            split = candidate

        # 边界落在 tool 消息上 → 往前退，直到不再是 tool，确保 assistant + tool 时刻保持前后连贯
        while split > 0 and messages[split].get("role") == "tool":
            split -= 1

        return split

    # ── 摘要消息的标记与确认语 ──────────────────────────────────────────
    # 压缩后的历史长这样：
    #   [0] user:      "{MARKER}\n{摘要正文}"
    #   [1] assistant: "{ACK}"   ← 模型表示「我记下了」
    #   [2:] ...       原封不动的近期消息
    _SUMMARY_MARKER = "[Context compressed - conversation summary]"
    _COLLAPSE_MARKER = "[Hard context reset]"
    _SUMMARY_ACK = "Got it, I have the context from our earlier conversation."
    _COLLAPSE_ACK = "Context restored. Continuing from where we left off."

    @classmethod
    def has_summary_prefix(cls, messages: list[dict]) -> bool:
        """判断开头两条是不是「摘要 + 确认」结构。

        两条都要对得上：第一条 user 以某个 MARKER 开头，第二条 assistant
        正好是对应的 ACK 原文。
        """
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
        """看 messages 第一条是不是我们之前写的摘要 （以 MARKER 开头）。
- 是 → 剥掉 MARKER 取出旧摘要正文（`prior` ），扔掉紧跟的 ACK，剩下的（`rest` ）才是新对话。下次压缩时，`prior` 原文保留，只对`rest` 写新摘要。
- 不是 → 返回空，全部当新对话处理。
        """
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
                # 剥掉 MARKER 前缀，剩下的就是旧摘要正文
                prior = head[len(marker):].lstrip("\n")
                rest = messages[1:]

                # 紧跟着的那条 ACK 也一起扔掉
                if rest and rest[0].get("role") == "assistant":
                    rest = rest[1:]

                return prior, rest

        return "", messages

    def _summarize_old(self, messages: list[dict], llm: "LLM | None",
                       keep_recent: int = 8) -> bool:
        """Layer 2：把旧对话交给模型写摘要，最近 8 条原样不动。8条是当前任务的工作记忆，压掉它就是丢了当前的上下文。
maybe_compress 触发 (current > _summarize_at 且 len > 10)
  ↓
_summarize_old(messages, llm, keep_recent=8)
  │
  ├─ 1. _safe_split(messages, 8)
  │     └─ 回退切割点，确保 tail 第一条不是 tool
  │     └─ old = messages[:split]  tail = messages[split:]
  │
  ├─ 2. _split_prior_summary(old)
  │     └─ 如果有旧摘要前缀 -> 提取 prior, 丢 ACK, 剩余 = fresh
  │     └─ 如果没有 -> prior='', fresh=old
  │
  ├─ 3. _flatten(fresh)
  │     └─ 每条消息压成 [role] content 一行纯文本
  │
  ├─ 4. _get_summary(fresh, llm)
  │     ├─ 有 LLM: system prompt + flat[:15000] -> LLM 返回摘要
  │     └─ 无 LLM: _extract_key_info 正则提取文件路径+error
  │
  ├─ 5. 如果有 prior: summary = prior + '\n' + summary
  │
  └─ 6. 重写 messages
        ├─ messages[0] = user: [Context compressed] + summary
        ├─ messages[1] = assistant: ACK
        └─ messages[2:] = tail (最近8条)
        """
        if len(messages) <= keep_recent:
            return False

        # 走 _safe_split 而不是直接切 —— 防止切出孤儿 tool 消息
        split = self._safe_split(messages, keep_recent)
#       `[:split]` = 从开头到  split（不含） 。
        old = messages[:split]
        #：`[split:]` = 从plit（含）到末尾 。
        tail = messages[split:]

        # 把「上一次的旧摘要」拆出来，避免摘要套摘要丢细节
        prior, fresh = self._split_prior_summary(old)

        # 没有新内容可压（只有旧摘要本身）→ 什么都不做
        if prior and not fresh:
            return False

        summary = self._get_summary(fresh, llm)

        if prior:
            # 原版: summary = f"{prior}\n{summary}"
            summary = prior + "\n" + summary

        # 重写整个消息列表：摘要 + ACK + 近期消息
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
        """Layer 3：急刹车。只保留最后几条消息 + 一个摘要，其余全部折叠。
        """
        # 原版: split = self._safe_split(messages, 4 if len(messages) > 4 else 2)
        if len(messages) > 4:
            keep = 4
        else:
            keep = 2

        # 同样走 _safe_split，保证不留孤儿 tool 回复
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
        """生成摘要：优先调 LLM，失败/无模型时退化成正则提取。

        给模型的指令很聚焦——这正是长任务里真正需要被记住的东西：
          保留：改过的文件路径、关键决定、遇到的错误、当前任务状态
          丢掉：啰嗦的命令输出、代码清单、来回的废话
        """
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
                pass

        # fallback: extract key lines
        return self._extract_key_info(messages)

    @staticmethod
    def _flatten(messages: list[dict]) -> str:
        """把消息列表压成一行一条的纯文本，喂给 LLM 写摘要用。
把 messages 列表 每行压成一条`[role] 文本` ，跳过 content 为 None 的（发起 tool_calls 的），每条截到 400 字，最后用换行拼起来。
        目的是给"写摘要的 LLM"喂一段 好读的纯文本对话 ，而不是结构化 JSON。
        """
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
        """无 LLM 时的兜底摘要：用正则抽出文件路径和带 error 的行。
        没有可用模型（或摘要调用失败）时，
        至少把「碰过哪些文件、见过哪些错误」这些最关键的骨架留下。
        """
        files_seen = set()
        errors = []

        for m in messages:
            # 原版: if not isinstance(text := m.get("content"), str) or not text:
            text = m.get("content")
            if not isinstance(text, str):
                continue
            if not text:
                continue

            # extract file paths（形如 path/to/file.py）
            for match in re.finditer(r'[\w./\-]+\.\w{1,5}', text):
                files_seen.add(match.group())

            # extract error lines（任何一行小写后含 "error"）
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
