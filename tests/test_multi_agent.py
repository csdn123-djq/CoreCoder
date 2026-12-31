"""Multi-agent fan-out and the shared state it must keep safe."""

import concurrent.futures
import threading
import time
from types import SimpleNamespace

from corecoder.agent import Agent
from corecoder.llm import LLM
from corecoder.permissions import Permission
from corecoder.tools.agent import AgentTool
from corecoder.tools.todo import TodoWriteTool
from examples.multi_agent_demo import run_demo


def parent_agent():
    tool = AgentTool()
    todo = TodoWriteTool()
    todo.execute(tasks=[{"content": "parent task", "status": "pending"}])
    parent = Agent(llm=LLM.__new__(LLM), tools=[tool, todo])
    return parent, tool, todo


def test_multi_agent_schema_accepts_named_tasks():
    schema = AgentTool().schema()["function"]["parameters"]
    tasks = schema["properties"]["tasks"]
    print(f"\n===== test_multi_agent_schema_accepts_named_tasks =====")
    print(f"tasks.type          : {tasks['type']}")
    print(f"tasks.maxItems      : {tasks['maxItems']}")
    print(f"tasks.items.required: {tasks['items']['required']}")
    print(f"tasks.items.name    : {'name' in tasks['items']['properties']}")
    print(f"depends_on.type     : {tasks['items']['properties']['depends_on']['type']}")
    print(f"anyOf               : {schema['anyOf']}")
    assert tasks["type"] == "array"
    assert tasks["maxItems"] == 8
    assert tasks["items"]["required"] == ["task"]
    assert "name" in tasks["items"]["properties"]
    assert tasks["items"]["properties"]["depends_on"]["type"] == "array"
    assert tasks["items"]["properties"]["depends_on"]["items"] == {"type": "string"}
    assert schema["anyOf"] == [{"required": ["task"]}, {"required": ["tasks"]}]


def test_offline_multi_agent_demo(capsys):
    assert run_demo() == 0
    output = capsys.readouterr().out
    assert "### researcher" in output
    assert "### implementer" in output
    assert "### reviewer" in output
    assert "unhashable records" in output
    assert "Dependent pipeline" in output


def test_single_sub_agent_keeps_its_existing_contract(monkeypatch):
    parent, tool, parent_todo = parent_agent()
    captured = {}

    def fake_chat(self, text, **kwargs):
        captured["text"] = text
        captured["todo"] = self._todo
        captured["has_agent_tool"] = any(isinstance(t, AgentTool) for t in self.tools)
        captured["tool_names"] = [t.name for t in self.tools]
        return "done"

    monkeypatch.setattr(Agent, "chat", fake_chat)
    result = tool.execute(task="调研代码库的认证实现方式")
    print(f"\n===== test_single_sub_agent_keeps_its_existing_contract =====")
    print(f"返回结果           : {result!r}")
    print(f"子agent收到的 prompt: {captured['text']!r}")
    print(f"子agent是否有 agent 工具: {captured['has_agent_tool']}")
    print(f"子agent的工具集     : {captured['tool_names']}")
    print(f"子agent的任务清单   : {captured['todo']._tasks}")
    print(f"父agent的消息数     : {len(parent.messages)}")
    print(f"父agent的任务清单   : {parent_todo._tasks}")
    assert result == "[Sub-agent completed]\ndone"
    assert captured["text"] == "调研代码库的认证实现方式"
    assert captured["todo"] is not parent_todo
    assert captured["todo"]._tasks == []
    assert captured["has_agent_tool"] is False
    assert parent.messages == []
    assert parent_todo.render() == "1. [pending] parent task"


def test_named_sub_agents_overlap_and_report_in_input_order(monkeypatch):
    parent, tool, parent_todo = parent_agent()
    barrier = threading.Barrier(3)
    completed = {role: threading.Event() for role in ("researcher", "implementer", "reviewer")}
    events = []
    children = {}

    def fake_chat(self, text, **kwargs):
        role = text.split("\n", 1)[0].removeprefix("You are ").removesuffix(".")
        children[role] = {
            "id": id(self),
            "has_agent_tool": any(isinstance(t, AgentTool) for t in self.tools),
            "todo_tasks": self._todo._tasks.copy(),
            "messages": self.messages + [{"role": "user", "content": text}],
        }
        barrier.wait(timeout=2)
        if role == "implementer":
            assert completed["reviewer"].wait(timeout=2)
        elif role == "researcher":
            assert completed["implementer"].wait(timeout=2)
        events.append(role)
        completed[role].set()
        return f"{role} report"

    monkeypatch.setattr(Agent, "chat", fake_chat)
    tasks = [
        {"name": "researcher", "task": "inspect"},
        {"name": "implementer", "task": "fix"},
        {"name": "reviewer", "task": "check"},
    ]
    result = tool.execute(tasks=tasks)

    print(f"\n===== test_named_sub_agents_overlap_and_report_in_input_order =====")
    print(f"3个worker并发完成顺序: {events}")
    print(f"3个worker是否独立实例: {len({child['id'] for child in children.values()})} 个不同 id")
    for role, child in children.items():
        print(f"  {role}: has_agent_tool={child['has_agent_tool']}  todo={child['todo_tasks']}  messages={len(child['messages'])}")
    print(f"汇总报告顺序: researcher < implementer < reviewer")
    print(f"报告片段: {result[result.index('### researcher'):result.index('### researcher')+60]!r}")
    assert events == ["reviewer", "implementer", "researcher"]
    assert result.index("### researcher") < result.index("### implementer") < result.index("### reviewer")
    assert "### researcher\nresearcher report" in result
    assert set(children) == {"researcher", "implementer", "reviewer"}
    assert len({child["id"] for child in children.values()}) == 3
    expected_tasks = {"researcher": "inspect", "implementer": "fix", "reviewer": "check"}
    for role, task in expected_tasks.items():
        child = children[role]
        assert child["has_agent_tool"] is False
        assert child["todo_tasks"] == []
        assert child["messages"] == [{"role": "user", "content": f"You are {role}.\n\n{task}"}]
    assert parent.messages == []
    assert parent_todo.render() == "1. [pending] parent task"


def test_multi_agent_failure_does_not_cancel_siblings(monkeypatch):
    _, tool, _ = parent_agent()

    def fake_chat(self, text, **kwargs):
        if "broken" in text:
            raise RuntimeError("synthetic failure")
        return "healthy report"

    monkeypatch.setattr(Agent, "chat", fake_chat)
    result = tool.execute(tasks=[{"task": "healthy"}, {"task": "broken"}])
    print(f"\n===== test_multi_agent_failure_does_not_cancel_siblings =====")
    print(f"healthy 结果: {'healthy report' in result}")
    print(f"broken 结果: {'Sub-agent error: synthetic failure' in result}")
    print(f"两个worker互不影响，一个异常不取消另一个")
    assert "healthy report" in result
    assert "Sub-agent error: synthetic failure" in result


def test_multi_agent_dependencies_share_results_in_dependency_order(monkeypatch):
    _, tool, _ = parent_agent()
    events = []
    prompts = {}

    def fake_chat(self, text, **kwargs):
        role = text.split("\n", 1)[0].removeprefix("You are ").removesuffix(".")
        prompts[role] = text
        events.append(("start", role))
        if role == "implementer":
            assert ("end", "researcher") in events
            assert "researcher report" in text
        elif role == "reviewer":
            assert ("end", "implementer") in events
            assert "implementer report" in text
        events.append(("end", role))
        return f"{role} report"

    monkeypatch.setattr(Agent, "chat", fake_chat)
    result = tool.execute(
        tasks=[
            {"name": "reviewer", "task": "Review both outputs", "depends_on": ["implementer"]},
            {"name": "implementer", "task": "Use the research", "depends_on": ["researcher"]},
            {"name": "researcher", "task": "Inspect first"},
        ]
    )

    assert events.index(("end", "researcher")) < events.index(("start", "implementer"))
    assert events.index(("end", "implementer")) < events.index(("start", "reviewer"))
    print(f"\n===== test_multi_agent_dependencies_share_results_in_dependency_order =====")
    print(f"事件流转: {events}")
    print(f"依赖链: researcher -> implementer -> reviewer")
    print(f"implementer 的 prompt 含 'researcher report': {'researcher report' in prompts.get('implementer', '')}")
    print(f"reviewer 的 prompt 含 'implementer report': {'implementer report' in prompts.get('reviewer', '')}")
    assert result.index("### reviewer") < result.index("### implementer") < result.index("### researcher")
    assert "researcher report" in prompts["implementer"]
    assert "implementer report" in prompts["reviewer"]


def test_multi_agent_failed_dependency_skips_downstream_but_not_independent_work(monkeypatch):
    _, tool, _ = parent_agent()
    started = []

    def fake_chat(self, text, **kwargs):
        role = text.split("\n", 1)[0].removeprefix("You are ").removesuffix(".")
        started.append(role)
        if role == "researcher":
            raise RuntimeError("research failed")
        return f"{role} report"

    monkeypatch.setattr(Agent, "chat", fake_chat)
    result = tool.execute(
        tasks=[
            {"name": "researcher", "task": "fail"},
            {"name": "implementer", "task": "must not start", "depends_on": ["researcher"]},
            {"name": "reviewer", "task": "independent review"},
        ]
    )

    skipped_msg = "Sub-agent skipped: dependency 'researcher' failed"
    print(f"\n===== test_multi_agent_failed_dependency_skips_downstream_but_not_independent_work =====")
    print(f"实际启动的 worker: {started}")
    print(f"期望: {{'researcher', 'reviewer'}} (implementer 被跳过)")
    print(f"skipped 消息: {skipped_msg in result}")
    print(f"reviewer 独立完成: {'reviewer report' in result}")
    assert len(started) == 2 and set(started) == {"researcher", "reviewer"}
    assert skipped_msg in result
    assert "reviewer report" in result


def test_multi_agent_rejects_invalid_dependencies_without_spawning(monkeypatch):
    _, tool, _ = parent_agent()

    def unexpected_chat(self, text, **kwargs):
        raise AssertionError("invalid work must not spawn")

    monkeypatch.setattr(Agent, "chat", unexpected_chat)
    invalid_calls = [
        {"tasks": [{"name": "same", "task": "one"}, {"name": "same", "task": "two"}]},
        {"tasks": [{"name": "one", "task": "one", "depends_on": ["missing"]}]},
        {"tasks": [{"name": "one", "task": "one", "depends_on": ["one"]}]},
        {
            "tasks": [
                {"name": "one", "task": "one", "depends_on": ["two"]},
                {"name": "two", "task": "two", "depends_on": ["one"]},
            ]
        },
        {"tasks": [{"name": "one", "task": "one", "depends_on": "researcher"}]},
        {"tasks": [{"name": "one", "task": "one", "depends_on": ["  "]}]},
    ]
    for kwargs in invalid_calls:
        assert tool.execute(**kwargs).startswith("Error:")


def test_multi_agent_rejects_ambiguous_or_unbounded_work(monkeypatch):
    _, tool, _ = parent_agent()

    def unexpected_chat(self, text, **kwargs):
        raise AssertionError("invalid work must not spawn")

    monkeypatch.setattr(Agent, "chat", unexpected_chat)
    invalid_calls = [
        {},
        {"task": "one", "tasks": [{"task": "two"}]},
        {"tasks": []},
        {"tasks": [{"task": str(i)} for i in range(9)]},
        {"tasks": [{"name": "missing task"}]},
        {"tasks": [{"task": "   "}]},
    ]
    for kwargs in invalid_calls:
        assert tool.execute(**kwargs).startswith("Error:")


class InstrumentedInt(int):
    """Yield inside += so a missing usage lock cannot pass by luck."""

    active = 0
    maximum = 0
    guard = threading.Lock()

    def __add__(self, other):
        with self.guard:
            type(self).active += 1
            type(self).maximum = max(type(self).maximum, type(self).active)
        time.sleep(0.01)
        with self.guard:
            type(self).active -= 1
        return int(self) + other


def test_shared_llm_usage_accounting_is_serialized():
    llm = LLM(model="test", api_key="synthetic")
    llm.total_prompt_tokens = InstrumentedInt()
    llm.total_completion_tokens = InstrumentedInt()
    chunk = SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
        choices=[],
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda _: llm._drain(iter([chunk]), None, None), range(4)))
    print(f"\n===== test_shared_llm_usage_accounting_is_serialized =====")
    print(f"并发 4 线程 drain 后:")
    print(f"  total_prompt_tokens   : {llm.total_prompt_tokens}")
    print(f"  total_completion_tokens: {llm.total_completion_tokens}")
    print(f"  峰值并发 active         : {InstrumentedInt.maximum} (必须=1，证明锁串行化)")
    assert llm.total_prompt_tokens == 4
    assert llm.total_completion_tokens == 4
    assert InstrumentedInt.maximum == 1


def test_permission_prompt_is_serialized_for_agent_workers():
    active = 0
    maximum = 0
    guard = threading.Lock()

    def ask(name, arguments):
        nonlocal active, maximum
        with guard:
            active += 1
            maximum = max(maximum, active)
        time.sleep(0.01)
        with guard:
            active -= 1
        return "once"

    permission = Permission(ask=ask)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda _: permission.check("write_file", {}), range(4)))
    assert maximum == 1


def test_research_mode_exposes_only_read_only_tools(monkeypatch, tmp_path):
    from corecoder.tools.write import WriteFileTool

    agent_tool = AgentTool()
    Agent(llm=LLM.__new__(LLM), tools=[agent_tool, TodoWriteTool(), WriteFileTool()])
    target = tmp_path / "must-not-exist.txt"
    captured = {}

    def fake_chat(self, text, **kwargs):
        captured["tools"] = {tool.name for tool in self.tools}
        captured["write_result"] = self._exec_tool(
            SimpleNamespace(
                id="write-1",
                name="write_file",
                arguments={"path": str(target), "content": "not allowed"},
            )
        )
        return "done"

    monkeypatch.setattr(Agent, "chat", fake_chat)
    assert agent_tool.execute(task="inspect", mode="research") == "[Sub-agent completed]\ndone"
    assert captured["tools"] == {"todo_write"}
    assert "unknown tool 'write_file'" in captured["write_result"]
    assert not target.exists()


def test_coder_default_and_mixed_team_preserve_tool_boundaries(monkeypatch):
    from corecoder.tools.write import WriteFileTool

    agent_tool = AgentTool()
    Agent(llm=LLM.__new__(LLM), tools=[agent_tool, TodoWriteTool(), WriteFileTool()])
    children = {}

    def fake_chat(self, text, **kwargs):
        role = text.split("\n", 1)[0].removeprefix("You are ").removesuffix(".")
        children[role] = {tool.name for tool in self.tools}
        return f"{role} done"

    monkeypatch.setattr(Agent, "chat", fake_chat)
    agent_tool.execute(
        tasks=[
            {"name": "researcher", "task": "inspect", "mode": "research"},
            {"name": "implementer", "task": "fix"},
        ]
    )
    assert children["researcher"] == {"todo_write"}
    assert children["implementer"] == {"todo_write", "write_file"}


def test_agent_mode_schema_and_validation(monkeypatch):
    schema = AgentTool().schema()["function"]["parameters"]
    assert schema["properties"]["mode"]["enum"] == ["coder", "research"]
    assert schema["properties"]["tasks"]["items"]["properties"]["mode"]["enum"] == ["coder", "research"]

    def unexpected_chat(self, text, **kwargs):
        raise AssertionError("invalid mode must not spawn")

    monkeypatch.setattr(Agent, "chat", unexpected_chat)
    _, tool, _ = parent_agent()
    assert tool.execute(task="inspect", mode="writer").startswith("Error:")
    assert tool.execute(tasks=[{"task": "inspect", "mode": "writer"}]).startswith("Error:")

# 最重要： 连接： 1. Agent核心过程 2. Context上下文压缩 3. LLM真实调用（流创建& 流接受） 4. 父子Agent调用
def test_real_chinese_parent_child_agent_flow():
    """真实中文场景：父 agent 委派子 agent 调研认证实现（真实 LLM HTTP 调用）。

    前置条件：环境里必须有可用的 api key（否则自动 skip，不污染 CI）。
    完整对话流（由模型驱动）:
      用户 -> 父agent: "帮我调研代码库的认证实现"
      父agent: 决定调 agent 工具 -> 委派任务给子 agent
      子agent: 独立循环，自己调研 -> 返回结论给父 agent
      父agent: 拿到 tool 回报 -> 综合结论回复用户
    """
    import pytest
    from corecoder.config import Config
    from corecoder.llm import LLM

    # ── 1. 从 .env 读真实配置，没 key 就 skip（真调要花钱，CI 里不跑） ──
    config = Config.from_env()
    if not config.api_key:
        pytest.skip("无真实 API key（未配置 OPENAI_API_KEY / DEEPSEEK_API_KEY），跳过真实 LLM 调用测试")

    llm = LLM(
        model=config.model,
        api_key=config.api_key,
        base_url=config.base_url,
    )

    # ── 2. 构造父 agent，注入真实 LLM ──
    # 必须用 ALL_TOOLS（bash/read/grep/glob/...），而非手工 [agent, todo]：
    # 子 agent 的工具集是从父 agent 浅拷贝继承的，父工具集寒酸会导致
    # 子 agent 只拿到 todo_write，无法真正调研代码库。
    from corecoder.tools import ALL_TOOLS
    parent = Agent(llm=llm, tools=list(ALL_TOOLS))

    print(f"\n===== test_real_chinese_parent_child_agent_flow (真实LLM: {config.model} @ {config.base_url}) =====")
    print(f"父agent初始消息数: {len(parent.messages)}")
    print(f"父agent工具集    : {[t.name for t in parent.tools]}")

    # ── 3. 父 agent 处理用户输入（真的触发多轮 HTTP 调用） ──
    # 轻量任务：单次 read_file 即可回答，避免子 agent 反复 grep/bash 撞 20 轮上限
    user_input = (
        "请委派一个子 agent 读一下 /Users/dujiaqi/Desktop/CoreCoder/article/06-session-and-cli.md这个文件，"
        "告诉我这个文件我最要学习的部分。它返回结论后，你再综合回复给我。"
    )
    print(f"\n用户输入: {user_input!r}")

    result = parent.chat(user_input)

    # ── 4. 打印流转结果 ──
    print(f"\n───── 流转结果 ─────")
    print(f"父agent最终回复  : {result!r}")
    print(f"父agent最终消息数: {len(parent.messages)}")
    print(f"token 消耗       : prompt={llm.total_prompt_tokens}  completion={llm.total_completion_tokens}")

    print(f"\n───── 父agent消息历史 ─────")
    for i, msg in enumerate(parent.messages):
        role = msg["role"]
        if role == "user":
            print(f"  [{i}] user: {msg['content'][:60]!r}")
        elif role == "assistant":
            if msg.get("tool_calls"):
                tc = msg["tool_calls"][0]
                print(f"  [{i}] assistant: tool_call -> {tc['function']['name']}({tc['function']['arguments'][:40]!r}...)")
            else:
                print(f"  [{i}] assistant: {msg.get('content', '')[:60]!r}")
        elif role == "tool":
            print(f"  [{i}] tool ({msg['tool_call_id']}): {msg['content'][:80]!r}...")

    # ── 5. 断言（真实 LLM 下只验证结构性契约，不绑定具体措辞） ──
    # 父 agent 必然经过「调 agent 工具 -> 收到 tool 回报 -> 再回复」三步
    assert len(parent.messages) >= 4, "至少应有 user + assistant(tool_call) + tool + assistant 回复"
    assert parent.messages[0]["role"] == "user"

    # 找到父 agent 调 agent 工具的那条 assistant 消息
    tool_call_msg = next(m for m in parent.messages[1:] if m.get("tool_calls"))
    assert tool_call_msg["tool_calls"][0]["function"]["name"] == "agent"

    # 紧跟其后必有一条配对的 tool 回报消息
    tool_reply = next(m for m in parent.messages if m["role"] == "tool")
    assert tool_reply["tool_call_id"] == tool_call_msg["tool_calls"][0]["id"]

    # 最终回复是最后一条 assistant 文本（模型自由生成，非空即可）
    final_msg = parent.messages[-1]
    assert final_msg["role"] == "assistant"
    assert final_msg.get("content"), "最终回复不应为空"


# ═══════════════════════════════════════════════════════════════════════════
# _exec_tools_parallel 单元测试套件
#
# 目标方法: corecoder/agent.py L267 `Agent._exec_tools_parallel`
# 被测职责:
#   ① 主线程逐个跑 hooks + permission 闸门（被拦截的不进线程池）
#   ② ThreadPoolExecutor 并行执行放行的工具
#   ③ bash 工具注入/回流 session_cwd
#   ④ 按输入顺序收集 results（OpenAI 协议要求）
#   ⑤ post hooks 只对实际执行了的工具触发
# ═══════════════════════════════════════════════════════════════════════════


from corecoder.tools.base import Tool


class _MockTool(Tool):
    """可配置行为的 mock 工具，用于驱动并行执行的各分支。

    参数:
        name:     工具名（用于 _tool_by_name 查找）
        result:   execute() 返回值（默认 "ok"）
        delay:    execute() 阻塞秒数（模拟 IO/网络延迟）
        exc:      execute() 抛出的异常（None 表示不抛）
    """

    def __init__(self, name="mock", result="ok", delay=0.0, exc=None):
        self.name = name
        self.description = f"mock tool {name}"
        self.parameters = {"type": "object", "properties": {}}
        self._result = result
        self._delay = delay
        self._exc = exc
        self.call_count = 0  # 统计实际执行次数

    def execute(self, **kwargs) -> str:
        self.call_count += 1
        if self._delay > 0:
            time.sleep(self._delay)
        if self._exc is not None:
            raise self._exc
        return self._result


class _TC:
    """模拟 LLM 返回的单个 tool_call，形状与 ToolCall dataclass 一致。"""

    def __init__(self, i, name="mock", arguments=None):
        self.id = str(i)
        self.name = name
        self.arguments = arguments or {}


def _make_agent(tools):
    """构造一个脱离真实 LLM 的 Agent 实例，仅用于调用 _exec_tools_parallel。"""
    return Agent(llm=LLM.__new__(LLM), tools=tools)


# ─────────────────────────────────────────────────────────────────────────────
# 场景 1：正常并行执行成功
# ─────────────────────────────────────────────────────────────────────────────
def test_exec_tools_parallel_happy_path():
    """测试目的: 验证 N 个放行的工具被并行执行，结果按输入顺序返回。
    前置条件: 构造 3 个 mock 工具，无闸门拦截，无异常。
    执行步骤: 调用 _exec_tools_parallel 传入 3 个 _TC。
    预期断言:
      - 返回列表长度 == 3
      - results[i] 与输入顺序一一对应（验证顺序语义）
      - 每个工具的 call_count == 1（确实执行了）
      - 总耗时 < 串行预期（验证并行真实生效）
    """
    tool_a = _MockTool(name="a", result="from_a", delay=0.05)
    tool_b = _MockTool(name="b", result="from_b", delay=0.05)
    tool_c = _MockTool(name="c", result="from_c", delay=0.05)
    agent = _make_agent([tool_a, tool_b, tool_c])

    calls = [_TC(1, "a"), _TC(2, "b"), _TC(3, "c")]

    start = time.time()
    results = agent._exec_tools_parallel(calls)
    elapsed = time.time() - start
    #测试时：0.05701708793640137。确实并行是0.05秒
    print(f"elapsed: {elapsed}")
    # 顺序对应：results[0] 必须是 a 的结果
    assert results == ["from_a", "from_b", "from_c"]
    #  self.call_count = 0  # 统计实际执行次数
    assert tool_a.call_count == 1
    assert tool_b.call_count == 1
    assert tool_c.call_count == 1
    # 3 个工具各 0.05s，串行需 0.15s，并行应远小于此
    assert elapsed < 0.15, f"并行总耗时 {elapsed:.3f}s 过长，疑似串行执行"


# ─────────────────────────────────────────────────────────────────────────────
# 场景 2：部分任务执行失败（工具内部抛异常）
# ─────────────────────────────────────────────────────────────────────────────
def test_exec_tools_parallel_partial_failure():
    """测试目的: 验证一个工具抛异常不影响其他工具，异常被包装成错误字符串返回。
    前置条件: 构造 1 个正常工具 + 1 个抛 RuntimeError 的工具。
    执行步骤: 调用 _exec_tools_parallel。
    预期断言:
      - 返回列表长度 == 2（失败的也占位置）
      - 正常工具的结果正确
      - 异常工具的结果是 "Error executing ..." 前缀（_exec_tool 的异常包装）
      - 失败工具 call_count == 1（确实被调用了，不是没进线程池）
    """
    good = _MockTool(name="good", result="succeeded")
    bad = _MockTool(name="bad", exc=RuntimeError("boom"))
    agent = _make_agent([good, bad])

    calls = [_TC(1, "good"), _TC(2, "bad")]
    results = agent._exec_tools_parallel(calls)

    assert len(results) == 2
    assert results[0] == "succeeded"
    assert results[1].startswith("Error executing bad")
    assert "boom" in results[1]
    assert good.call_count == 1
    assert bad.call_count == 1


# ─────────────────────────────────────────────────────────────────────────────
# 场景 3：空任务列表输入
# ─────────────────────────────────────────────────────────────────────────────
def test_exec_tools_parallel_empty_input():
    """测试目的: 验证空 tool_calls 列表不报错，返回空结果列表。
    前置条件: 构造任意 agent，传入空列表。
    执行步骤: 调用 _exec_tools_parallel([])。
    预期断言:
      - 返回空列表
      - 不抛任何异常（线程池正常退出，无任务要提交）
    """
    agent = _make_agent([_MockTool()])
    results = agent._exec_tools_parallel([])
    assert results == []


# ─────────────────────────────────────────────────────────────────────────────
# 场景 4：超时异常场景（bash 工具 timeout 触发 TimeoutExpired）
# ─────────────────────────────────────────────────────────────────────────────
def test_exec_tools_parallel_timeout_handling(tmp_path):
    """测试目的: 验证 bash 工具超时（subprocess.TimeoutExpired）被正确捕获并返回错误文本。
    前置条件: 使用真实 bash 工具，命令为 sleep 远超 timeout。
    执行步骤: 构造 bash tool_call，command="sleep 5", timeout=1。
    预期断言:
      - 返回结果包含 "timed out" 字样（bash.py L114-115 的分支）
      - 整个调用在 ~1s 内返回（不会真等 5s）
    """
    from corecoder.tools.bash import BashTool

    bash = BashTool()
    agent = _make_agent([bash])

    calls = [_TC(1, "bash", {"command": "sleep 5", "timeout": 1})]

    start = time.time()
    results = agent._exec_tools_parallel(calls)
    elapsed = time.time() - start

    assert len(results) == 1
    assert "timed out" in results[0]
    # 超时 1s 就该返回，不应真等 5s
    assert elapsed < 3, f"超时未生效，实际等待了 {elapsed:.1f}s"


# ─────────────────────────────────────────────────────────────────────────────
# 场景 5：任务依赖关系场景（闸门拦截 + 未拦截混合）
# ─────────────────────────────────────────────────────────────────────────────
def test_exec_tools_parallel_gate_intercepts_some_calls():
    """测试目的: 验证 permission 闸门对部分调用的否决生效，被否决的不进线程池、不跑 post hooks。
    前置条件:
      - 构造 2 个工具: allow_me / deny_me
      - permission 的 ask 回调对 allow_me 返回 "once"（放行），对 deny_me 返回 "deny"（否决）
    执行步骤: 调用 _exec_tools_parallel 传入 2 个 _TC。
    预期断言:
      - results[0] == allow_me 的正常结果（放行）
      - results[1] 以 "Permission denied" 开头且含 deny_me（被否决，且没有执行）
      - deny_me.call_count == 0（根本没进线程池）
      - allow_me.call_count == 1（正常执行）
    """
    from corecoder.permissions import Permission

    allow_tool = _MockTool(name="allow_me", result="allowed_ok")
    deny_tool = _MockTool(name="deny_me", result="should_not_run")
    agent = _make_agent([allow_tool, deny_tool])
    # Permission 的 ask 回调语义: 返回 "once"/"always" 才放行，其它一律拒绝
    # （permissions.py L122-140: verdict=="once" → None 放行；其它 → 拒绝文案）
    agent.permission = Permission(
        ask=lambda name, args: "once" if name == "allow_me" else "deny"
    )

    calls = [_TC(1, "allow_me"), _TC(2, "deny_me")]
    results = agent._exec_tools_parallel(calls)

    assert results[0] == "allowed_ok"
    assert results[1].startswith("Permission denied")
    assert "deny_me" in results[1]
    assert allow_tool.call_count == 1
    assert deny_tool.call_count == 0  # 被闸门短路，根本没执行


# ─────────────────────────────────────────────────────────────────────────────
# 场景 6：高并发负载场景（10 个工具并行执行，验证线程池不串线）
# ─────────────────────────────────────────────────────────────────────────────
def test_exec_tools_parallel_high_concurrency_10_calls():
    """测试目的: 验证 10 个工具同时进线程池，结果顺序不被打乱、不互相串线。
    前置条件: 构造 10 个 mock 工具，每个 delay=0.05s。
    执行步骤: 一次性传入 10 个 _TC。
    预期断言:
      - 返回列表长度 == 10
      - results[i] 严格等于第 i 个工具的预期结果（按提交顺序）
      - 总耗时 < 10 * 0.05 = 0.5s（验证并行真实生效）
      - 每个工具 call_count == 1（无重复、无遗漏）
    """
    tools = [
        _MockTool(name=f"worker_{i}", result=f"result_{i}", delay=0.05)
        for i in range(10)
    ]
    agent = _make_agent(tools)

    calls = [_TC(i, f"worker_{i}") for i in range(10)]

    start = time.time()
    results = agent._exec_tools_parallel(calls)
    elapsed = time.time() - start

    assert len(results) == 10
    # 关键: results[i] 必须等于第 i 个工具的结果，不能因为并行乱序
    assert results == [f"result_{i}" for i in range(10)]
    for t in tools:
        assert t.call_count == 1
    # 10 个工具各 0.05s，串行需 0.5s+，并行应远小于此
    assert elapsed < 0.5, f"高并发 {elapsed:.3f}s 过长，疑似未真正并行"
