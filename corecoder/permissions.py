"""User consent for tool calls, distilled from Claude Code's permissions.

The tools split in two. Read-only ones (read_file, glob, grep, todo_write)
run the moment the model asks; the mutating ones (edit_file, write_file,
bash, and spawning a sub-agent) stop for a yes first. "Always allow" is
remembered per tool, and the REPL passes a persist_path so the grant also
survives restarts via ~/.corecoder/permissions.json. Per tool rather than
per command, because one approved bash prefix says nothing about the next
command anyway.

When there is nobody to ask (one-shot -p mode, or a library embedding with
no callback), a mutating call is refused instead of blocking on input that
can never arrive. The refusal travels back as an ordinary tool result, so
the loop survives and the model can route around it.

本文件是 permissions.py 的「去糖展开版」：把 frozenset 字面量、列表推导式、
链式 `or`、`isinstance(..., list)` 这种「一行写完」的写法，全部展开成最直白的
for 循环 + if/else + 中间变量，并在关键节点打印与 llm.py 一致格式的日志
（`print(f"  [Permission.方法] 中文说明, 关键变量=值")`），方便对照学习。
"""

import json
import threading
from pathlib import Path

DEFAULT_STORE = Path.home() / ".corecoder" / "permissions.json"


class Permission:
    """Session-scoped consent state. No prompts itself: the CLI hands in
    `ask`, and the only I/O is the optional always-allow store."""

    # ── 原 permissions.py 写法 ─────────────────────────────────
    #   READ_ONLY = frozenset({"read_file", "glob", "grep", "todo_write"})
    # ── 去糖后 ──────────────────────────────────────────────
    # frozenset 字面量 = 一次性建 set 再冻结。这里拆成「先建 set → 再冻结」两步，
    # 并把成员显式写出来，便于看清单里到底有哪些只读工具。
    _READ_ONLY_LIST = ["read_file", "glob", "grep", "todo_write"]
    READ_ONLY = frozenset(_READ_ONLY_LIST)

    def __init__(self, ask=None, allow_all: bool = False, persist_path: Path | None = None):
        # ask(tool_name, arguments) -> "once" | "always" | "deny"
        print(f"  [Permission.__init__] 创建权限层  ask={'有回调' if ask else '无'}  "
              f"allow_all={allow_all}  persist_path={persist_path}")
        self.ask = ask
        self.allow_all = allow_all
        self._always: set[str] = set()          # 本会话已「总是放行」的工具名
        self._persist_path = persist_path
        self._lock = threading.RLock()           # 并行工具调用时串行化决策
        if persist_path is not None:
            # ── 原 permissions.py 写法 ────────────────────────
            #   saved = json.loads(persist_path.read_text(encoding="utf-8"))
            #   always = saved.get("always", []) if isinstance(saved, dict) else []
            #   if isinstance(always, list):
            #       self._always = {t for t in always if isinstance(t, str) and t}
            # ── 去糖后 ────────────────────────────────────────
            try:
                raw_text = persist_path.read_text(encoding="utf-8")
                saved = json.loads(raw_text)
            except (OSError, ValueError) as e:
                # a missing or corrupt store just means nothing granted yet
                print(f"  [Permission.__init__] 权限存储读取/解析失败: {type(e).__name__}: {e}  "
                      f"(视为空, 继续)")
                saved = None

            # saved.get("always", []) if isinstance(saved, dict) else []
            #   → 先判 saved 是不是 dict；是 dict 才取 "always"，取不到就给 []
            if isinstance(saved, dict):
                always_field = saved.get("always", [])
            else:
                always_field = []

            # {t for t in always if isinstance(t, str) and t}
            #   → 列表推导式展开成 for 循环 + 手动过滤（只留非空字符串）
            cleaned = set()
            if isinstance(always_field, list):
                for t in always_field:
                    if isinstance(t, str) and t != "":
                        cleaned.add(t)
            self._always = cleaned
            print(f"  [Permission.__init__] 从存储恢复 always 放行集: {sorted(self._always)}")

    def check(self, tool_name: str, arguments: dict) -> str | None:
        """Decide one call. None lets it through; a string is the refusal
        the model receives as its tool result."""
        print(f"  [Permission.check] 决策入口 tool={tool_name}  args={arguments}")
        with self._lock:
            return self._check(tool_name, arguments)

    def _check(self, tool_name: str, arguments: dict) -> str | None:
        # ── 原 permissions.py 写法 ─────────────────────────────────
        #   if tool_name in self.READ_ONLY or self.allow_all or tool_name in self._always:
        #       return None
        # ── 去糖后 ──────────────────────────────────────────────
        # 三个条件拆开判，每一步都打日志，方便看清是哪条路径放行的。
        if tool_name in self.READ_ONLY:
            print(f"  [Permission._check] tool={tool_name} 属只读集 → 放行(None)")
            return None
        if self.allow_all:
            print(f"  [Permission._check] allow_all=True(--yes) → 放行(None)")
            return None
        if tool_name in self._always:
            print(f"  [Permission._check] tool={tool_name} 已在本会话 always 集 → 放行(None)")
            return None

        # ── 走到这里：是一个「会改变状态」的工具，需要决定要不要问人 ──
        if self.ask is None:
            # 没有可交互的回调（一次性 -p 模式 / 库嵌入）→ 拒绝，绝不挂起等待
            refusal = (
                f"Permission denied: {tool_name} mutates state and this session is "
                "non-interactive, so nobody can approve it. Rerun with --yes, or "
                "tell the user the exact step so they can run it themselves."
            )
            print(f"  [Permission._check] tool={tool_name} 无 ask 回调(非交互) → 自动拒绝")
            return refusal

        # 有回调 → 把决定权交回 CLI，等用户回答 "once" / "always" / "deny"
        print(f"  [Permission._check] tool={tool_name} 询问用户 ask(tool, args) ...")
        verdict = self.ask(tool_name, arguments)
        print(f"  [Permission._check] 用户回答 verdict={verdict!r}")

        if verdict == "always":
            # 「总是放行」→ 记进本会话集合并落盘持久化
            self._always.add(tool_name)
            self._save()
            print(f"  [Permission._check] tool={tool_name} 加入 always 集并已持久化 → 放行(None)")
            return None

        if verdict == "once":
            # 「本次放行」→ 放行但不记住，下一次还会再问
            print(f"  [Permission._check] tool={tool_name} 仅本次放行(once, 不记忆)")
            return None

        # 其它任何回答（含 "deny" 和乱输）都按拒绝处理
        refusal = (
            f"Permission denied: the user refused this {tool_name} call. "
            "Do not retry it unchanged; ask what they would prefer instead."
        )
        print(f"  [Permission._check] tool={tool_name} 被用户拒绝 → 返回拒绝文案")
        return refusal

    # "内存已记"是 即时生效 的基础层，"磁盘已落"是 跨会话延续 的持久层——前者不依赖后者，但后者决定了用户要不要每次重启都重新点头
    def _save(self) -> None:
        if self._persist_path is None:
            print(f"  [Permission._save] 未配置 persist_path → 不落盘")
            return
        try:
            # ── 原 permissions.py 写法 ────────────────────────
            #   self._persist_path.write_text(
            #       json.dumps({"always": sorted(self._always)}, indent=2) + "\n",
            #       encoding="utf-8",
            #   )
            # ── 去糖后 ────────────────────────────────────────
            # sorted(self._always) 把集合转成有序 list，方便 diff / 人读
            always_list = sorted(self._always)
            payload_dict = {"always": always_list}
            payload_text = json.dumps(payload_dict, indent=2) + "\n"
            self._persist_path.parent.mkdir(parents=True, exist_ok=True)
            self._persist_path.write_text(payload_text, encoding="utf-8")
            print(f"  [Permission._save] 已写入 {self._persist_path}  always={always_list}")
        except OSError as e:
            # the grant still stands for the rest of this session
            print(f"  [Permission._save] 写入失败: {type(e).__name__}: {e}  "
                  f"(本会话仍生效, 仅不落盘)")
