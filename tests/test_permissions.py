"""Consent gating for mutating tools: the Permission layer and its wiring.

本文件给 Permission 权限层的每个测试用例补「场景说明」docstring，
并在关键节点打印与 llm.py 一致格式的日志（`print(f"  [test_xxx] ...")`），
便于对照学习：每个用例验证权限决策矩阵里的哪一条分支。
"""

import json

from corecoder import Agent
from corecoder.demo import ScriptedLLM
from corecoder.llm import LLMResponse, ToolCall
from corecoder.permissions import Permission
from corecoder.tools.agent import AgentTool
from corecoder.tools.write import WriteFileTool
from tests.conftest import get_tool


def _write_call(call_id, path):
    """构造一个 write_file 的 ToolCall，供多数用例复用。"""
    return ToolCall(id=call_id, name="write_file",
                    arguments={"file_path": str(path), "content": "x\n"})


def _two_writes_then_text(tmp_path):
    """脚本化 LLM：先两次 write_file，最后给一句收尾文本。
    用于「验证多次写是否每次都问 / 是否被 always 记住」这类用例。"""
    return [
        LLMResponse(tool_calls=[_write_call("c1", tmp_path / "a.txt")]),
        LLMResponse(tool_calls=[_write_call("c2", tmp_path / "b.txt")]),
        LLMResponse(content="done"),
    ]


def test_read_only_tools_run_without_consent(tmp_path):
    """场景：只读工具免授权。
    前置：permission=Permission() 没有 ask 回调（理论上会拒绝所有写操作）。
    动作：让模型调用 read_file（属于 READ_ONLY 集）。
    断言：只读工具不受权限层拦截，agent 正常拿到文件内容并回答。
    目的：验证「只读集里的工具永远直通，与是否有 ask 回调无关」。"""
    f = tmp_path / "note.txt"
    f.write_text("hello", encoding="utf-8")
    print(f"  [test_read_only_tools_run_without_consent] 准备只读文件 {f}")
    agent = Agent(
        llm=ScriptedLLM([
            LLMResponse(tool_calls=[ToolCall(id="c1", name="read_file", arguments={"file_path": str(f)})]),
            LLMResponse(content="read it"),
        ]),
        tools=[get_tool("read_file")],
        permission=Permission(),  # nobody to ask, and it doesn't matter
    )

    result = agent.chat("go")
    print(f"  [test_read_only_tools_run_without_consent] chat 返回={result!r}  "
          f"工具结果含 'hello'={'hello' in agent.messages[2]['content']}")
    assert result == "read it"
    assert "hello" in agent.messages[2]["content"]


def test_allow_once_asks_again_for_the_next_call(tmp_path):
    """场景：「本次放行(once)」不记忆，下一次还要再问。
    前置：ask 回调永远返回 "once"，并记录每次被问到的工具名。
    动作：模型连续两次 write_file。
    断言：两次都触发了 ask（asked == ["write_file","write_file"]），
    且两个文件都确实被写出来——说明 once 放行但不跨调用记忆。"""
    asked = []
    agent = Agent(
        llm=ScriptedLLM(_two_writes_then_text(tmp_path)),
        tools=[WriteFileTool()],
        permission=Permission(ask=lambda name, args: asked.append(name) or "once"),
    )

    result = agent.chat("go")
    print(f"  [test_allow_once_asks_again_for_the_next_call] chat 返回={result!r}  "
          f"被询问次数={len(asked)}  asked={asked}")
    assert result == "done"
    assert asked == ["write_file", "write_file"]  # every call asks
    assert (tmp_path / "a.txt").exists() and (tmp_path / "b.txt").exists()


def test_always_allow_is_remembered_for_the_session(tmp_path):
    """场景：「总是放行(always)」会被本会话记住，后续同工具不再问。
    前置：ask 回调第一次返回 "always"，并记录被问的工具名。
    动作：模型连续两次 write_file。
    断言：只问了一次（asked == ["write_file"]），第二次直接放行，
    两个文件都写出——验证 always 集在会话内生效。
     permission=Permission(ask=lambda name, args: asked.append(name) or "always"):  def fake_ask(name, args):
    asked.append(name)   # 记录这次询问
    return "always"       # 放行
    """
    asked = []
    agent = Agent(
        llm=ScriptedLLM(_two_writes_then_text(tmp_path)),
        tools=[WriteFileTool()],
        permission=Permission(ask=lambda name, args: asked.append(name) or "always"),
    )

    result = agent.chat("go")
    print(f"  [test_always_allow_is_remembered_for_the_session] chat 返回={result!r}  "
          f"被询问次数={len(asked)}  asked={asked}")
    assert result == "done"
    assert asked == ["write_file"]  # the second call went straight through
    assert (tmp_path / "a.txt").exists() and (tmp_path / "b.txt").exists()


def test_deny_skips_execution_and_reports_back(tmp_path):
    """场景：用户拒绝(deny) → 工具不执行，拒绝文案作为普通工具结果回传给模型。
    前置：ask 回调永远返回 "deny"。
    动作：模型请求一次 write_file。
    断言：循环没崩、模型收到 'understood'；目标文件没被创建；
    回传的 tool 消息里含 'Permission denied'——
    验证「拒绝以普通 tool result 形式回流，让模型能绕路」。"""
    agent = Agent(
        llm=ScriptedLLM([
            LLMResponse(tool_calls=[_write_call("c1", tmp_path / "a.txt")]),
            LLMResponse(content="understood"),
        ]),
        tools=[WriteFileTool()],
        permission=Permission(ask=lambda name, args: "deny"),
    )

    result = agent.chat("go")
    refusal = agent.messages[2]
    print(f"  [test_deny_skips_execution_and_reports_back] chat 返回={result!r}  "
          f"文件存在={ (tmp_path / 'a.txt').exists() }  "
          f"拒绝文案含 Permission denied={'Permission denied' in refusal['content']}")
    assert result == "understood"  # the loop survived the refusal
    assert not (tmp_path / "a.txt").exists()
    assert refusal["role"] == "tool" and refusal["tool_call_id"] == "c1"
    assert "Permission denied" in refusal["content"]


def test_no_callback_means_auto_deny(tmp_path):
    """场景：非交互模式（一次性 -p）下，没有 ask 回调 → 自动拒绝，绝不挂起。
    前置：permission=Permission()（无 ask）。
    动作：模型请求一次 write_file。
    断言：循环正常结束，文件没创建，回传文案含 'non-interactive'——
    验证「没人能审批时，宁可拒绝也不死等输入」。"""
    # one-shot -p mode wires Permission() with no ask: refuse, never hang
    agent = Agent(
        llm=ScriptedLLM([
            LLMResponse(tool_calls=[_write_call("c1", tmp_path / "a.txt")]),
            LLMResponse(content="ok"),
        ]),
        tools=[WriteFileTool()],
        permission=Permission(),
    )

    result = agent.chat("go")
    print(f"  [test_no_callback_means_auto_deny] chat 返回={result!r}  "
          f"文件存在={ (tmp_path / 'a.txt').exists() }  "
          f"文案含 non-interactive={'non-interactive' in agent.messages[2]['content']}")
    assert result == "ok"
    assert not (tmp_path / "a.txt").exists()
    assert "non-interactive" in agent.messages[2]["content"]


def test_allow_all_approves_without_any_callback(tmp_path):
    """场景：--yes 模式（allow_all=True）→ 所有变更工具一律放行，无需任何回调。
    前置：permission=Permission(allow_all=True)，且没有 ask。
    动作：模型连续两次 write_file。
    断言：两次都成功写出文件，agent 正常返回 'done'——
    验证 allow_all 是权限层的最高短路分支。"""
    # what --yes wires in
    agent = Agent(
        llm=ScriptedLLM(_two_writes_then_text(tmp_path)),
        tools=[WriteFileTool()],
        permission=Permission(allow_all=True),
    )

    result = agent.chat("go")
    print(f"  [test_allow_all_approves_without_any_callback] chat 返回={result!r}  "
          f"a存在={ (tmp_path / 'a.txt').exists() }  b存在={ (tmp_path / 'b.txt').exists() }")
    assert result == "done"
    assert (tmp_path / "a.txt").exists() and (tmp_path / "b.txt").exists()


def test_always_allow_persists_across_instances(tmp_path):
    """场景：always 授权跨实例（跨进程）持久化。
    前置：用一个临时 permissions.json 作为 persist_path；第一个 Permission
    通过 ask 返回 "always" 给 bash 授权并落盘。
    动作：再起一个全新的 Permission（模拟新进程，且无 ask 回调），分别 check
    bash 和 edit_file。
    断言：bash 在新实例里直接放行（授权活下来了）；edit_file 被拒（只授权了
    bash）；ask 只被调用过一次——验证「按工具名持久化、不越权」。"""
    store = tmp_path / "permissions.json"
    asked = []
    first = Permission(ask=lambda name, args: asked.append(name) or "always",
                       persist_path=store)
    print(f"  [test_always_allow_persists_across_instances] 第一实例授权 bash, "
          f"落盘文件存在={store.exists()}")
    assert first.check("bash", {}) is None

    second = Permission(persist_path=store)  # a fresh process, nobody to ask
    bash_verdict = second.check("bash", {})
    edit_verdict = second.check("edit_file", {})
    print(f"  [test_always_allow_persists_across_instances] 新实例 bash 放行={bash_verdict is None}  "
          f"edit_file 被拒={edit_verdict is not None}  asked={asked}")
    assert bash_verdict is None        # the grant survived
    assert edit_verdict is not None     # but only that tool
    assert asked == ["bash"]


def test_corrupt_permissions_store_is_ignored(tmp_path):
    """场景：存储文件内容损坏（不是合法 JSON）→ 优雅降级为空权限。
    前置：往 permissions.json 写一段非法 JSON '{ nope'。
    动作：用该路径构造 Permission 并 check("bash")。
    断言：返回文案含 'non-interactive'——证明损坏文件被忽略、按空权限处理，
    而不是抛异常崩溃。"""
    store = tmp_path / "permissions.json"
    store.write_text("{ nope", encoding="utf-8")
    verdict = Permission(persist_path=store).check("bash", {})
    print(f"  [test_corrupt_permissions_store_is_ignored] 损坏存储下 bash 判定含 "
          f"non-interactive={'non-interactive' in verdict}")
    assert "non-interactive" in verdict


def test_malformed_permissions_store_types_are_ignored(tmp_path):
    """场景：存储 JSON 合法但字段类型不对（always 不是字符串列表）→ 逐条忽略。
    前置：依次写入 9 种畸形 payload（数字/None/布尔/字符串/嵌套 dict/list/裸字符串）。
    动作：每种都构造 Permission 并 check bash 和 b。
    断言：畸形条目下 bash 都被当未授权（含 non-interactive）；
    最后一种合法 payload（['bash','',42]）只保留 'bash'，空串和数字被过滤掉——
    验证「类型防御 + 只接受非空字符串」。"""
    store = tmp_path / "permissions.json"
    for payload in (
        {"always": 123},
        {"always": None},
        {"always": True},
        {"always": "bash"},
        {"always": {"bash": False}},
        ["bash"],
        "bash",
        None,
    ):
        store.write_text(json.dumps(payload), encoding="utf-8")
        perm = Permission(persist_path=store)
        assert "non-interactive" in perm.check("bash", {})
        assert "non-interactive" in perm.check("b", {})

    store.write_text(json.dumps({"always": ["bash", "", 42]}), encoding="utf-8")
    perm = Permission(persist_path=store)
    bash_ok = perm.check("bash", {}) is None
    edit_denied = "non-interactive" in perm.check("edit_file", {})
    print(f"  [test_malformed_permissions_store_types_are_ignored] 合法混合列表下 "
          f"bash 放行={bash_ok}  edit_file 被拒={edit_denied}  "
          f"(空串和数字被过滤)")
    assert bash_ok
    assert edit_denied


def test_without_persist_path_nothing_is_written(tmp_path):
    """场景：未配置 persist_path 时，即使选了 always 也不落盘。
    前置：Permission(ask=...) 但不传 persist_path。
    动作：check("bash")，ask 返回 "always"。
    断言：本会话内 bash 放行成功，但 tmp_path 下没有任何 permissions.json——
    验证「没有持久化路径就纯内存，绝不乱写文件」。"""
    p = Permission(ask=lambda name, args: "always")
    verdict = p.check("bash", {})
    file_created = (tmp_path / "permissions.json").exists()
    print(f"  [test_without_persist_path_nothing_is_written] bash 放行={verdict is None}  "
          f"是否落盘={file_created}")
    assert verdict is None
    assert not file_created


def test_parallel_calls_each_get_their_own_decision(tmp_path):
    """场景：同一轮里并行发起多个工具调用，各自独立决策、互不影响。
    前置：ask 对 bash 返回 "deny"、对 write_file 返回 "once"。
    动作：一轮同时下发 bash(touch 标记文件) 和 write_file(写 ok.txt)。
    断言：bash 被拒（标记文件没生成）、write_file 放行（ok.txt 写出）；
    两个 tool 结果分别正确回流——验证并行调用下权限层按 call 独立判定。"""
    marker = tmp_path / "touched"
    calls = [
        ToolCall(id="c1", name="bash", arguments={"command": f"touch {marker}"}),
        _write_call("c2", tmp_path / "ok.txt"),
    ]
    agent = Agent(
        llm=ScriptedLLM([LLMResponse(tool_calls=calls), LLMResponse(content="done")]),
        tools=[get_tool("bash"), WriteFileTool()],
        permission=Permission(ask=lambda name, args: "deny" if name == "bash" else "once"),
    )

    result = agent.chat("go")
    results = {m["tool_call_id"]: m["content"] for m in agent.messages if m.get("role") == "tool"}
    print(f"  [test_parallel_calls_each_get_their_own_decision] chat 返回={result!r}  "
          f"bash被拒={'Permission denied' in results['c1']}  "
          f"write放行={results['c2'].startswith('Wrote')}  "
          f"标记文件存在={marker.exists()}  ok.txt存在={ (tmp_path / 'ok.txt').exists() }")
    assert result == "done"
    assert not marker.exists()              # the denied bash never ran
    assert (tmp_path / "ok.txt").exists()   # the allowed write did
    assert "Permission denied" in results["c1"]
    assert results["c2"].startswith("Wrote")


def test_sub_agent_inherits_the_permission_layer(tmp_path):
    """场景：子代理复用同一套权限层（权限决策能跟随进子代理）。
    前置：ask 对 agent 工具本身返回 "once"，对其它（write_file）返回 "deny"。
    动作：父代理发起 agent 子任务 → 子代理在脚本里尝试 write_file。
    断言：ask 依次被问了 ["agent","write_file"]（权限跟着进了子代理），
    且目标文件没创建（子代理的写被拒），父代理最终正常收尾——
    验证「权限层不是只罩住父代理，子代理同样受约束」。"""
    seen = []

    def ask(name, args):
        seen.append(name)
        return "once" if name == "agent" else "deny"

    target = tmp_path / "sub.txt"
    agent = Agent(
        llm=ScriptedLLM([
            LLMResponse(tool_calls=[ToolCall(id="c1", name="agent", arguments={"task": "write the file"})]),
            LLMResponse(tool_calls=[_write_call("c2", target)]),  # the sub-agent's move
            LLMResponse(content="could not write"),               # the sub-agent's reply
            LLMResponse(content="parent done"),
        ]),
        tools=[AgentTool(), WriteFileTool()],
        permission=Permission(ask=ask),
    )

    result = agent.chat("go")
    print(f"  [test_sub_agent_inherits_the_permission_layer] chat 返回={result!r}  "
          f"权限被问顺序={seen}  子代理写的文件存在={target.exists()}")
    assert result == "parent done"
    assert seen == ["agent", "write_file"]  # consent followed into the sub-agent
    assert not target.exists()


# --- the CLI side of the layer ---

def test_yes_flag_parses(monkeypatch):
    """场景：CLI 的 --yes 参数能被正确解析成 True。
    前置：把 sys.argv 伪造成 ["corecoder","--yes"]。
    动作：调用 cli._parse_args()。
    断言：返回的命名空间 .yes 为 True——验证命令行开关接线正确。"""
    from corecoder.cli import _parse_args
    monkeypatch.setattr("sys.argv", ["corecoder", "--yes"])
    args = _parse_args()
    print(f"  [test_yes_flag_parses] argv=['corecoder','--yes']  yes={args.yes}")
    assert args.yes


def test_ask_prompt_maps_answers(monkeypatch):
    """场景：CLI 交互式提问把用户输入映射成 once/always/deny。
    前置：用 monkeypatch 把 pt_prompt 替换成依次吐出 y/a/n/乱码 的迭代器。
    动作：连续调用 cli._ask_permission 四次。
    断言：y→once、a→always、n→deny、乱码→deny（垃圾输入按拒绝处理）——
    验证「问答映射表」的四种分支。"""
    from corecoder import cli
    answers = iter(["y", "a", "n", "garbage"])
    monkeypatch.setattr(cli, "pt_prompt", lambda *a, **k: next(answers))

    v1 = cli._ask_permission("bash", {"command": "ls"})
    v2 = cli._ask_permission("bash", {})
    v3 = cli._ask_permission("bash", {})
    v4 = cli._ask_permission("bash", {})
    print(f"  [test_ask_prompt_maps_answers] 输入 y/a/n/garbage → 判定 "
          f"{v1}/{v2}/{v3}/{v4}")
    assert v1 == "once"
    assert v2 == "always"
    assert v3 == "deny"
    assert v4 == "deny"  # junk input is a no


def test_ask_prompt_eof_denies(monkeypatch):
    """场景：提问时遇到 EOF（用户 Ctrl-D / 无 stdin）→ 按拒绝处理，不抛异常。
    前置：让 pt_prompt 直接抛 EOFError。
    动作：调用 cli._ask_permission("bash", {})。
    断言：返回 "deny"——验证「拿不到输入时安全降级为拒绝」。"""
    from corecoder import cli

    def eof(*a, **k):
        raise EOFError

    monkeypatch.setattr(cli, "pt_prompt", eof)
    verdict = cli._ask_permission("bash", {})
    print(f"  [test_ask_prompt_eof_denies] EOFError 时判定={verdict!r}")
    assert verdict == "deny"
