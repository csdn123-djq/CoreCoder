import os, sys, json

sys.path.insert(0, ".")
from dotenv import load_dotenv

load_dotenv()
from corecoder.agent import Agent
from corecoder.llm import LLM
from corecoder.permissions import Permission

llm = LLM(
    model=os.getenv("CORECODER_MODEL"),
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL"),
)
agent = Agent(llm=llm)


def sep(title):
    print(f"\n{'=' * 68}")
    print(f"  {title}")
    print(f"{'=' * 68}")


def show_msgs(label, msgs):
    print(f"\n  [{label}] —— 共 {len(msgs)} 条")
    for i, m in enumerate(msgs):
        r = m["role"]
        if r == "assistant" and m.get("tool_calls"):
            tcs = [tc["id"][-8:] for tc in m["tool_calls"]]
            print(f"    [{i}] assistant: content={m.get('content')!r}  tool_calls ids=...{tcs}")
        elif r == "tool":
            c = m.get("content", "")[:55]
            print(f"    [{i}] tool:     tool_call_id=...{m['tool_call_id'][-8:]}  content={c!r}")
        else:
            c = str(m.get("content", ""))[:60]
            print(f"    [{i}] {r:9s}: {c!r}")


# ════════════════════════════════════════════════════════════════
# 疑问 1 + 疑问 2：循环骨架 + _full_messages 每轮重建
# ════════════════════════════════════════════════════════════════

sep("PART A: 先看 _full_messages() 每轮重建了什么")

agent.messages.append({"role": "user", "content": "在 /tmp/ 写 hello.txt"})
agent.plan_mode = True  # 模拟用户敲了 /plan

full = agent._full_messages()
print(f"\n  _full_messages() 返回 {len(full)} 条消息 (1 个 system + {len(full) - 1} 条历史)")
sys_msg = full[0]["content"]
print(f"\n  system 消息前 200 字:\n  {sys_msg[:200]}")
print(f"\n  包含 'PLAN_MODE_PROMPT': {'plan mode' in sys_msg.lower()}")
print(f"  包含 'Current task list': {'Current task list' in sys_msg}")

agent.plan_mode = False  # 关掉
full2 = agent._full_messages()
sys_msg2 = full2[0]["content"]
print(f"\n  plan_mode=False 后再调 _full_messages():")
print(f"  包含 'PLAN_MODE_PROMPT': {'plan mode' in sys_msg2.lower()}")
print("  ↑ 这就是 '每轮重建' 的意义：同一行代码 _full_messages()，不同时刻返回不同 system")

sep("PART B: 跑完整一次 chat()，逐轮 dump messages")
agent.plan_mode = False
agent.messages.clear()

# 手动复现 chat() 的循环体，每轮打点
agent.messages.append({"role": "user", "content": "在 /tmp 写一行 hello 然后 cat 它"})
show_msgs("B0: append user 后", agent.messages)

for rnd in range(5):
    print(f"\n  —— Round {rnd} 开始 ——")

    resp = llm.chat(messages=agent._full_messages(), tools=agent._tool_schemas())
    tc_names = [tc.name for tc in resp.tool_calls]
    print(f"  LLM 返回: content={resp.content[:50]}  tool_calls={tc_names}")

    if not resp.tool_calls:
        agent.messages.append(resp.message)
        show_msgs(f"B{rnd}: tool_calls 为空 → append → return 前", agent.messages)
        print(f"\n  ★ Agent.chat() 在这里 return，循环结束")
        print(f"  ★ 最终回复: {resp.content!r}")
        break

    # 按 agent.py L97: 先塞 assistant
    agent.messages.append(resp.message)
    show_msgs(f"B{rnd}: L97 append assistant(tool_calls)", agent.messages)

    # 执行工具
    tc = resp.tool_calls[0]
    result = agent._pre_hooks(tc) or agent._permit(tc)
    if result is None:
        result = agent._exec_tool(tc)

    agent.messages.append({"role": "tool", "tool_call_id": tc.id, "content": result[:200]})
    show_msgs(f"B{rnd}: append tool result", agent.messages)

# ════════════════════════════════════════════════════════════════
# 疑问 3：三层闸门
# ════════════════════════════════════════════════════════════════

sep("PART C: 三层闸门演示")

from corecoder.tools.base import Tool as _Tool


class FakeTC:
    def __init__(self, name, arguments):
        self.name = name
        self.arguments = arguments


c_agent = Agent(llm=llm)  # 新 agent

# ── Gate 1: Pre hooks ──
print("\n  Gate 1: Pre hooks")


class DummyHooks:
    def run_pre(self, name, args):
        if name == "bash" and "rm -rf" in args.get("command", ""):
            return "PreToolUse hook blocked: disallowed command"
        return None

    def run_post(self, name, args, result):
        pass


c_agent.hooks = DummyHooks()
result = c_agent._pre_hooks(FakeTC("bash", {"command": "rm -rf /tmp"}))
print(f"    bash('rm -rf /tmp') → _pre_hooks 返回: {result!r}")
result2 = c_agent._pre_hooks(FakeTC("bash", {"command": "ls"}))
print(f"    bash('ls')          → _pre_hooks 返回: {result2!r}")
print("    ↑ pre hook 有权 veto，返回 str 就阻断")

# ── Gate 2: Plan mode ──
print("\n  Gate 2: Plan mode")
c_agent.plan_mode = True
r = c_agent._permit(FakeTC("bash", {"command": "ls"}))
print(f"    plan_mode=True, tc=bash          → _permit: {'拒绝' if r else '放行'}  {r[:60] if r else ''}")
r2 = c_agent._permit(FakeTC("grep", {"pattern": "x"}))
print(f"    plan_mode=True, tc=grep (read)   → _permit: {'拒绝' if r2 else '放行'}")
print("    ↑ plan mode outrank 一切，即使 hooks/permission 放行也拒绝")

# ── Gate 3: Permission 实例 ──
print("\n  Gate 3: Permission 实例")
c_agent.plan_mode = False
perm = Permission()  # 默认 ask=None, allow_all=False
r = c_agent._permit(FakeTC("bash", {"command": "ls"}))
print(f"    Permission(默认), tc=bash        → _permit: {'拒绝' if r else '放行'}  {r[:70] if r else ''}")
print("    ↑ 默认 Permission 实例 ask=None, 非 READ_ONLY 一律拒绝（one-shot 安全）")

r2 = c_agent._permit(FakeTC("grep", {"pattern": "x"}))
print(f"    Permission(默认), tc=grep        → _permit: {'拒绝' if r2 else '放行'}")
print("    ↑ grep 是 READ_ONLY → 放行")

c_agent.permission = None  # 关掉 permission
r3 = c_agent._permit(FakeTC("bash", {"command": "ls"}))
print(f"    permission=None, tc=bash         → _permit: {'拒绝' if r3 else '放行'}")
print("    ↑ permission=None 时直接放行")

# ── 三层串联顺序 ──
print("\n  三层闸门串联顺序 (_exec_tool 调用点):")
print("    result = agent._pre_hooks(tc)   # Gate 1")
print("           or agent._permit(tc)     # Gate 2+3 (plan mode >> Permission)")
print("    if result is None:               # 三层都放行")
print("        result = agent._exec_tool(tc)")
print("    → 最终 result 塞回 messages 当 tool reply")

print("\n" + "=" * 68)
print("  全部跑完。对照源码:")
print("  循环骨架      → agent.py L71-L131")
print("  _full_messages → agent.py L54-L66")
print("  三层闸门      → agent.py L104-L106 (串行) / L192 (并行)")
print("  _permit       → agent.py L145-L158")
print("=" * 68)