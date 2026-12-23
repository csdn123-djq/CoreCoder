"""Tests for the offline scripted demo and ScriptedLLM."""

import pytest

from corecoder.demo import ScriptedLLM, _TASK, _script, run_demo
from corecoder.llm import LLMResponse, ToolCall


def test_scripted_llm_plays_turns_in_order():
    llm = ScriptedLLM([
        LLMResponse(content="first"),
        LLMResponse(content="second", tool_calls=[ToolCall(id="c1", name="bash", arguments={"command": "true"})]),
    ])

    print(f"\n===== test_scripted_llm_plays_turns_in_order =====")
    print(f"初始脚本数        : {len(llm._turns)}")
    print(f"model             : {llm.model}")
    print(f"total_prompt_tokens: {llm.total_prompt_tokens}")
    print(f"total_completion_tokens: {llm.total_completion_tokens}")
    print(f"estimated_cost     : {llm.estimated_cost}")

    r1 = llm.chat(messages=[])
    print(f"\n第 1 次 chat 后:")
    print(f"  r1.content      : {r1.content!r}")
    print(f"  r1.tool_calls   : {r1.tool_calls}")
    print(f"  剩余脚本数      : {len(llm._turns)}")
    print(f"  completion_tokens: {llm.total_completion_tokens}  (按空格分词计词数)")

    r2 = llm.chat(messages=[])
    print(f"\n第 2 次 chat 后:")
    print(f"  r2.content      : {r2.content!r}")
    print(f"  r2.tool_calls[0]: id={r2.tool_calls[0].id} name={r2.tool_calls[0].name} args={r2.tool_calls[0].arguments}")
    print(f"  剩余脚本数      : {len(llm._turns)}")
    print(f"  completion_tokens: {llm.total_completion_tokens}")

    assert r1.content == "first"
    assert r2.content == "second"
    assert r2.tool_calls[0].name == "bash"

    print(f"\n第 3 次 chat (脚本已空，应抛 RuntimeError):")
    try:
        llm.chat(messages=[])
    except RuntimeError as e:
        print(f"  抛出 RuntimeError: {e}")
    with pytest.raises(RuntimeError):
        llm.chat(messages=[])


def test_demo_runs_the_full_loop(tmp_path, monkeypatch):
    monkeypatch.setattr("corecoder.demo.tempfile.mkdtemp", lambda prefix: str(tmp_path))

    print(f"\n===== test_demo_runs_the_full_loop =====")
    print(f"demo 工作目录     : {tmp_path}")
    print(f"_TASK            : {_TASK}")

    exit_code = run_demo()
    print(f"\nrun_demo 返回码   : {exit_code}")
    print(f"工作目录文件列表  : {sorted(p.name for p in tmp_path.iterdir())}")

    fib = (tmp_path / "fib.py").read_text()
    print(f"\nfib.py 行数       : {len(fib.splitlines())}")
    print(f"fib.py 内容预览   :")
    for line in fib.splitlines():
        print(f"    {line}")
    test_fib = (tmp_path / "test_fib.py").read_text()
    print(f"\ntest_fib.py 行数  : {len(test_fib.splitlines())}")
    print(f"test_fib.py 内容   :")
    for line in test_fib.splitlines():
        print(f"    {line}")

    assert exit_code == 0
    assert "def fib(n):" in fib
    assert (tmp_path / "test_fib.py").exists()


def test_script_points_at_the_demo_workdir(tmp_path):
    turns = _script(tmp_path)
    print(f"\n===== test_script_points_at_the_demo_workdir =====")
    print(f"脚本轮数          : {len(turns)}")
    for i, turn in enumerate(turns):
        print(f"\n  第 {i} 轮:")
        print(f"    content   : {turn.content!r}")
        for tc in turn.tool_calls:
            print(f"    tool_call : id={tc.id} name={tc.name}")
            print(f"    arguments : {tc.arguments}")
    paths = [tc.arguments.get("file_path", "") for turn in turns for tc in turn.tool_calls]
    print(f"\n所有 file_path 参数:")
    for p in paths:
        print(f"  {p}")
    print(f"  全部以 tmp_path 开头: {all(p.startswith(str(tmp_path)) for p in paths if p)}")
    assert all(path.startswith(str(tmp_path)) for path in paths if path)


def test_plan_hooks_example_guards_then_lets_through(tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path

    print(f"\n===== test_plan_hooks_example_guards_then_lets_through =====")
    spec = importlib.util.spec_from_file_location(
        "plan_hooks_demo", Path(__file__).parent.parent / "examples" / "plan_hooks_demo.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    monkeypatch.setattr(mod.tempfile, "mkdtemp", lambda prefix: str(tmp_path))

    exit_code = mod.run()
    print(f"\nmod.run() 返回码  : {exit_code}")
    print(f"工作目录文件列表  : {sorted(p.name for p in tmp_path.iterdir())}")
    fib = (tmp_path / "fib.py").read_text()
    print(f"\nfib.py 行数       : {len(fib.splitlines())}")
    print(f"fib.py 内容:")
    for line in fib.splitlines():
        print(f"    {line}")
    test_fib = (tmp_path / "test_fib.py").read_text()
    print(f"\ntest_fib.py 行数  : {len(test_fib.splitlines())}")
    print(f"test_fib.py 内容:")
    for line in test_fib.splitlines():
        print(f"    {line}")

    assert exit_code == 0
    fib = (tmp_path / "fib.py").read_text()
    assert "ValueError" in fib
    assert "test_negative_raises" in (tmp_path / "test_fib.py").read_text()
