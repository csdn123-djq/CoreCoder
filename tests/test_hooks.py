"""Pre/PostToolUse shell hooks: loading, matching, blocking, failing open."""

import logging

from corecoder import Agent
from corecoder.demo import ScriptedLLM
from corecoder.hooks import Hooks, load_hooks
from corecoder.llm import LLMResponse, ToolCall
from corecoder.permissions import Permission
from corecoder.tools.agent import AgentTool
from corecoder.tools.write import WriteFileTool

log = logging.getLogger(__name__)


def _write_call(call_id, path):
    return ToolCall(id=call_id, name="write_file",
                    arguments={"file_path": str(path), "content": "x\n"})


def _agent(tmp_path, hooks, permission=None):
    return Agent(
        llm=ScriptedLLM([
            LLMResponse(tool_calls=[_write_call("c1", tmp_path / "a.txt")]),
            LLMResponse(content="done"),
        ]),
        tools=[WriteFileTool()],
        permission=permission,
        hooks=hooks,
    )


def test_pre_hook_blocks_with_reason_and_the_tool_never_runs(tmp_path):
    # 场景: PreToolUse 钩子 exit 2 否决工具调用,stderr 作为原因回传给模型,
    #       工具不执行、权限确认不触发、agent 循环正常存活
    blocker = tmp_path / "blocker.sh"
    blocker.write_text("#!/bin/sh\necho 'writes are frozen today' >&2\nexit 2\n")
    asked = []
    agent = _agent(
        tmp_path,
        Hooks(pre=[{"matcher": "*", "command": f"sh {blocker}"}], post=[]),
        permission=Permission(ask=lambda n, a: asked.append(n) or "once"),
    )

    log.info("[场景1] 触发否决,检查 agent 循环是否存活")
    assert agent.chat("go") == "done"          # the loop survived the veto
    log.info("[场景1] 检查工具文件未生成")
    assert not (tmp_path / "a.txt").exists()   # the tool never executed
    result = agent.messages[2]
    log.info("[场景1] 校验 tool 消息回传原因: %r", result.get("content"))
    assert result["role"] == "tool" and result["tool_call_id"] == "c1"
    assert "writes are frozen today" in result["content"]  # the model gets the reason
    log.info("[场景1] 校验权限确认未被触发, asked=%s", asked)
    assert asked == []                         # hooks gate before consent is asked


def test_pre_hook_exit2_with_empty_stderr_falls_back_to_default_reason(tmp_path):
    # 场景: PreToolUse 钩子 exit 2 但 stderr 为空,回传模型的原因兜底为
    #       "no reason given",工具仍被否决不执行
    agent = _agent(tmp_path, Hooks(pre=[{"matcher": "*", "command": "exit 2"}], post=[]))

    log.info("[场景1b] 钩子 exit 2 且 stderr 为空,执行 agent.chat")
    assert agent.chat("go") == "done"
    log.info("[场景1b] 校验回传兜底原因: %r", agent.messages[2].get("content"))
    assert not (tmp_path / "a.txt").exists()
    assert "no reason given" in agent.messages[2]["content"]


def test_pre_hook_passing_lets_the_call_through(tmp_path):
    # 场景: PreToolUse 钩子 exit 0 通过,工具调用放行并正常执行
    agent = _agent(tmp_path, Hooks(pre=[{"matcher": "", "command": "true"}], post=[]))

    log.info("[场景2] 钩子 exit 0 通过,执行 agent.chat")
    assert agent.chat("go") == "done"
    log.info("[场景2] 校验工具文件已生成")
    assert (tmp_path / "a.txt").exists()


def test_post_hook_observes_the_finished_call(tmp_path):
    # 场景: PostToolUse 钩子在工具执行后触发,stdin 收到调用 JSON(含
    #       tool_name 与 tool_response),只能观察不能拦截
    marker = tmp_path / "seen.jsonl"
    agent = _agent(tmp_path, Hooks(pre=[], post=[{"matcher": "*", "command": f"cat >> {marker}"}]))

    log.info("[场景3] 触发 post 钩子,执行 agent.chat")
    assert agent.chat("go") == "done"
    seen = marker.read_text()
    log.info("[场景3] post 钩子捕获内容: %r", seen)
    assert '"tool_name": "write_file"' in seen  # the call JSON arrived on stdin
    assert '"tool_response"' in seen            # post hooks see the result too


def test_matcher_scopes_a_hook_to_one_tool(tmp_path):
    # 场景: matcher 精确匹配 "bash" 时,不匹配 write_file 的调用,
    #       钩子被跳过、工具正常执行
    # a bash-only veto must not touch a write_file call
    cmd = "echo blocked >&2; exit 2"
    agent = _agent(tmp_path, Hooks(pre=[{"matcher": "bash", "command": cmd}], post=[]))

    log.info("[场景4] matcher=bash 不匹配 write_file,执行 agent.chat")
    assert agent.chat("go") == "done"
    log.info("[场景4] 校验工具文件仍生成(钩子被跳过)")
    assert (tmp_path / "a.txt").exists()


def test_matcher_star_catches_every_tool(tmp_path):
    # 场景: matcher="*" 显式通配,与 matcher="" 语义相同,匹配所有工具,
    #       write_file 的调用被否决
    agent = _agent(tmp_path, Hooks(pre=[{"matcher": "*", "command": "sh -c 'echo nope >&2; exit 2'"}], post=[]))

    log.info("[场景4b] matcher=* 通配所有工具,执行 agent.chat")
    assert agent.chat("go") == "done"
    log.info("[场景4b] 校验工具被否决未生成,回传原因: %r", agent.messages[2].get("content"))
    assert not (tmp_path / "a.txt").exists()
    assert "nope" in agent.messages[2]["content"]


def test_missing_hooks_file_means_no_hooks(tmp_path, caplog):
    # 场景: hooks.json 不存在,加载结果为空钩子且不产生任何警告日志
    with caplog.at_level(logging.WARNING):
        hooks = load_hooks(tmp_path / "nope.json")
    log.info("[场景5] 缺失文件加载结果: not hooks=%s, 日志条数=%d", not hooks, len(caplog.records))
    assert not hooks
    assert caplog.records == []


def test_broken_hooks_file_is_ignored_with_one_warning(tmp_path, caplog):
    # 场景: hooks.json 是非法 JSON,加载忽略该文件,只记录一条
    #       "ignoring" 警告,结果为空钩子
    bad = tmp_path / "hooks.json"
    bad.write_text("{not json")
    with caplog.at_level(logging.WARNING):
        hooks = load_hooks(bad)
    log.info("[场景6] 非法 JSON 加载: 日志条数=%d, 内容=%r", len(caplog.records),
             [r.getMessage() for r in caplog.records])
    assert not hooks
    assert len(caplog.records) == 1
    assert "ignoring" in caplog.records[0].getMessage()


def test_failing_hook_is_skipped_with_a_warning(tmp_path, caplog):
    # 场景: 钩子 exit 1(非 0 非 2)被跳过并记一条警告,采用 fail-open
    #       策略放行工具调用
    agent = _agent(tmp_path, Hooks(pre=[{"matcher": "*", "command": "exit 1"}], post=[]))
    with caplog.at_level(logging.WARNING):
        log.info("[场景7] 钩子 exit 1,执行 agent.chat(fail-open)")
        assert agent.chat("go") == "done"
    log.info("[场景7] 校验工具已生成且捕获警告: %r", [r.getMessage() for r in caplog.records])
    assert (tmp_path / "a.txt").exists()  # fail open
    assert any("exited 1" in r.getMessage() for r in caplog.records)


def test_slow_hook_times_out_and_is_skipped(tmp_path, caplog, monkeypatch):
    # 场景: 钩子超时(sleep 5 vs TIMEOUT 0.3s)触发 TimeoutExpired,
    #       被跳过并记警告,不挂起 agent 循环,工具正常执行
    monkeypatch.setattr("corecoder.hooks.TIMEOUT", 0.3)
    agent = _agent(tmp_path, Hooks(pre=[{"matcher": "*", "command": "sleep 5"}], post=[]))
    with caplog.at_level(logging.WARNING):
        log.info("[场景8] 钩子 sleep 5 vs TIMEOUT 0.3s,执行 agent.chat")
        assert agent.chat("go") == "done"
    log.info("[场景8] 校验工具已生成且捕获超时警告: %r", [r.getMessage() for r in caplog.records])
    assert (tmp_path / "a.txt").exists()
    assert any("TimeoutExpired" in r.getMessage() for r in caplog.records)


def test_hooks_gate_each_call_of_a_parallel_batch(tmp_path):
    # 场景: 同一轮并行批量的多次工具调用,pre/post 钩子逐个对每次调用
    #       各触发一次(2 次 pre + 2 次 post),不合并不遗漏
    calls = [
        _write_call("c1", tmp_path / "a.txt"),
        _write_call("c2", tmp_path / "b.txt"),
    ]
    pre_log = tmp_path / "pre.jsonl"
    post_log = tmp_path / "post.jsonl"
    agent = Agent(
        llm=ScriptedLLM([LLMResponse(tool_calls=calls), LLMResponse(content="done")]),
        tools=[WriteFileTool()],
        hooks=Hooks(
            pre=[{"matcher": "*", "command": f"cat >> {pre_log}"}],
            post=[{"matcher": "*", "command": f"cat >> {post_log}"}],
        ),
    )

    log.info("[场景9] 并行批量两次调用,执行 agent.chat")
    assert agent.chat("go") == "done"
    log.info("[场景9] pre_log 内容: %r", pre_log.read_text())
    log.info("[场景9] post_log 内容: %r", post_log.read_text())
    assert (tmp_path / "a.txt").exists() and (tmp_path / "b.txt").exists()
    assert pre_log.read_text().count('"tool_name"') == 2
    assert post_log.read_text().count('"tool_response"') == 2


def test_sub_agent_inherits_the_hooks(tmp_path):
    # 场景: 子 Agent 继承父级钩子配置,write_file 的否决同样作用于
    #       子 Agent 内部发起的工具调用
    target = tmp_path / "sub.txt"
    agent = Agent(
        llm=ScriptedLLM([
            LLMResponse(tool_calls=[ToolCall(id="c1", name="agent", arguments={"task": "write the file"})]),
            LLMResponse(tool_calls=[_write_call("c2", target)]),  # the sub-agent's move
            LLMResponse(content="could not write"),               # the sub-agent's reply
            LLMResponse(content="parent done"),
        ]),
        tools=[AgentTool(), WriteFileTool()],
        hooks=Hooks(pre=[{"matcher": "write_file", "command": "sh -c 'echo no >&2; exit 2'"}], post=[]),
    )

    log.info("[场景10] 子 Agent 继承钩子,执行 agent.chat")
    assert agent.chat("go") == "parent done"
    log.info("[场景10] 校验子 Agent 的 write_file 也被否决, target.exists=%s", target.exists())
    assert not target.exists()  # the veto followed the work into the sub-agent


def test_malformed_hooks_shapes_are_ignored_with_warning(tmp_path, caplog):
    # 场景: 配置层畸形数据 —— 顶层为数组(非对象)记一条 ignoring 警告;
    #       PreToolUse 为 null、条目非 dict、matcher 非字符串、command 非
    #       字符串/空串均被过滤,仅保留形状合法的钩子条目
    bad_root = tmp_path / "list_hooks.json"
    bad_root.write_text("[]", encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        log.info("[场景11] 顶层为数组,执行 load_hooks")
        assert not load_hooks(bad_root)
    log.info("[场景11] 顶层数组警告: %r", [r.getMessage() for r in caplog.records])
    assert any("ignoring" in r.getMessage() for r in caplog.records)

    bad_entries = tmp_path / "bad_entries.json"
    bad_entries.write_text(
        '{"PreToolUse": null, "PostToolUse": ["str", {"matcher": 123, "command": "true"}, '
        '{"matcher": "*", "command": 456}, {"matcher": "*", "command": "true"}]}',
        encoding="utf-8",
    )
    hooks = load_hooks(bad_entries)
    log.info("[场景11] 畸形条目过滤结果: pre=%s, post=%s", hooks.pre, hooks.post)
    assert hooks.pre == []
    assert hooks.post == [{"matcher": "*", "command": "true"}]


def test_load_hooks_from_a_valid_file_reports_loaded_counts(tmp_path, caplog):
    # 场景: 合法 hooks.json 正常加载,记一条 INFO 汇总日志,pre/post
    #       条目数与文件一致
    good = tmp_path / "hooks.json"
    good.write_text(
        '{"PreToolUse": [{"matcher": "write_file", "command": "true"}], '
        '"PostToolUse": [{"matcher": "*", "command": "true"}]}',
        encoding="utf-8",
    )
    with caplog.at_level(logging.INFO):
        log.info("[场景12] 合法 hooks.json,执行 load_hooks")
        hooks = load_hooks(good)
    log.info("[场景12] 加载结果: pre=%s, post=%s", hooks.pre, hooks.post)
    log.info("[场景12] INFO 汇总日志: %r", [r.getMessage() for r in caplog.records])
    assert len(hooks.pre) == 1 and len(hooks.post) == 1
    assert any("1 pre, 1 post hooks loaded" in r.getMessage() for r in caplog.records)
