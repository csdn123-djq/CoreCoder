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
