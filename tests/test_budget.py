"""Estimated-cost budget checks in the provider layer."""

import sys
import threading
import time
import types
from unittest import mock

import pytest

from corecoder.config import Config
from corecoder.llm import LLM, LiteLLM


def _stream(content="ok", prompt=1000, completion=500):
    usage = types.SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion)
    delta = types.SimpleNamespace(content=content, tool_calls=None)
    return iter([types.SimpleNamespace(usage=usage, choices=[types.SimpleNamespace(delta=delta)])])


def _llm(budget, model="gpt-4o-mini"):
    llm = LLM(model=model, api_key="sk-test", max_cost_usd=budget)
    llm.client = mock.Mock()
    return llm


def test_minimax_m4_budget_uses_the_models_token_rates(monkeypatch, tmp_path):
    monkeypatch.setattr("corecoder.llm.PRICING_FILE", tmp_path / "pricing.json")
    llm = _llm(0.002, model="MiniMax-M4")
    print(f"\n===== test_minimax_m4_budget_uses_the_models_token_rates =====")
    print(f"model            : {llm.model}")
    print(f"max_cost_usd     : {llm.max_cost_usd}")
    print(f"MiniMax-M4 定价   : 输入 $0.80/M, 输出 $3.10/M")
    print(f"total_prompt_tokens: {llm.total_prompt_tokens}")
    print(f"total_completion_tokens: {llm.total_completion_tokens}")

    llm.client.chat.completions.create.return_value = _stream(prompt=1000, completion=500)
    llm.chat(messages=[{"role": "user", "content": "hi"}])

    print(f"\n第 1 次 chat 后:")
    print(f"  prompt_tokens   : {llm.total_prompt_tokens}")
    print(f"  completion_tokens: {llm.total_completion_tokens}")
    cost = llm.estimated_cost
    print(f"  estimated_cost  : ${cost:.6f}")
    print(f"  计算过程        : 1000/1e6 * 0.80 + 500/1e6 * 3.10 = ${1000/1e6*0.80 + 500/1e6*3.10:.6f}")
    print(f"  budget          : ${llm.max_cost_usd}")
    print(f"  cost >= budget? : {cost >= llm.max_cost_usd}")

    assert llm.estimated_cost == pytest.approx(0.00235)
    print(f"\n第 2 次 chat (应触发 BudgetExceededError):")
    try:
        llm.chat(messages=[{"role": "user", "content": "again"}])
    except RuntimeError as e:
        print(f"  抛出 {type(e).__name__}: {e}")
    with pytest.raises(RuntimeError, match="reached the budget"):
        llm.chat(messages=[{"role": "user", "content": "again"}])
    llm.client.chat.completions.create.assert_called_once()


def test_config_reads_optional_budget(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    print(f"\n===== test_config_reads_optional_budget =====")
    monkeypatch.delenv("CORECODER_MAX_COST_USD", raising=False)
    c1 = Config.from_env()
    print(f"删除环境变量后: max_cost_usd = {c1.max_cost_usd}  (应为 None)")
    assert Config.from_env().max_cost_usd is None

    monkeypatch.setenv("CORECODER_MAX_COST_USD", "1.25")
    c2 = Config.from_env()
    print(f"设为 '1.25' 后: max_cost_usd = {c2.max_cost_usd}  (应为 1.25)")
    assert Config.from_env().max_cost_usd == 1.25

    monkeypatch.setenv("CORECODER_MAX_COST_USD", "0")
    c3 = Config.from_env()
    print(f"设为 '0' 后: max_cost_usd = {c3.max_cost_usd}  (应为 0，不视为 None)")
    assert Config.from_env().max_cost_usd == 0


@pytest.mark.parametrize("value", ["-1", "nan", "inf", "not-a-number"])
def test_config_rejects_invalid_budget(monkeypatch, tmp_path, value):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CORECODER_MAX_COST_USD", value)
    print(f"\n===== test_config_rejects_invalid_budget =====")
    print(f"测试值            : {value!r}")
    try:
        Config.from_env()
        print(f"  未抛异常 (异常!)")
    except ValueError as e:
        print(f"  抛出 ValueError: {e}")
    with pytest.raises(ValueError, match="CORECODER_MAX_COST_USD"):
        Config.from_env()


def test_zero_budget_blocks_before_the_first_provider_call():
    llm = _llm(0)
    print(f"\n===== test_zero_budget_blocks_before_the_first_provider_call =====")
    print(f"model            : {llm.model}")
    print(f"max_cost_usd     : {llm.max_cost_usd}  (0 = 立即阻断)")
    print(f"total_prompt_tokens: {llm.total_prompt_tokens}  (还没调过)")
    print(f"total_completion_tokens: {llm.total_completion_tokens}")
    print(f"estimated_cost   : {llm.estimated_cost}")
    print(f"budget 检查逻辑  : cost >= budget (0 >= 0 = True)")
    with pytest.raises(RuntimeError, match="budget") as blocked:
        llm.chat(messages=[{"role": "user", "content": "hi"}])
    print(f"\n抛出异常类型      : {type(blocked.value).__name__}")
    print(f"异常消息         : {blocked.value}")
    print(f"provider 调用次数 : {llm.client.chat.completions.create.call_count}  (应为 0)")
    assert type(blocked.value).__name__ == "BudgetExceededError"
    llm.client.chat.completions.create.assert_not_called()


@pytest.mark.parametrize("budget", [0.00045, 0.0001])
def test_completed_response_can_reach_budget_but_next_call_stops(budget):
    llm = _llm(budget)
    create = llm.client.chat.completions.create
    create.return_value = _stream()
    print(f"\n===== test_completed_response_can_reach_budget_but_next_call_stops =====")
    print(f"model            : {llm.model}  (gpt-4o-mini: 输入 $0.15/M, 输出 $0.6/M)")
    print(f"budget           : ${budget}")
    print(f"stream 参数      : prompt=1000, completion=500")
    print(f"单次预期成本      : 1000/1e6*0.15 + 500/1e6*0.6 = ${1000/1e6*0.15 + 500/1e6*0.6:.6f}")

    first = llm.chat(messages=[{"role": "user", "content": "hi"}])
    print(f"\n第 1 次 chat 后:")
    print(f"  first.content  : {first.content!r}")
    print(f"  prompt_tokens  : {llm.total_prompt_tokens}")
    print(f"  completion_tokens: {llm.total_completion_tokens}")
    print(f"  estimated_cost  : ${llm.estimated_cost:.6f}")
    print(f"  create.call_count: {create.call_count}")
    print(f"  cost >= budget? : {llm.estimated_cost >= budget}")
    assert first.content == "ok"
    assert llm.estimated_cost == pytest.approx(0.00045)

    print(f"\n第 2 次 chat (应触发 BudgetExceededError):")
    with pytest.raises(RuntimeError, match="budget") as blocked:
        llm.chat(messages=[{"role": "user", "content": "again"}])
    print(f"  异常类型        : {type(blocked.value).__name__}")
    print(f"  异常消息        : {blocked.value}")
    print(f"  create.call_count: {create.call_count}  (仍为 1，未发起新调用)")
    assert type(blocked.value).__name__ == "BudgetExceededError"
    assert create.call_count == 1


def test_unknown_price_blocks_later_calls_instead_of_ignoring_budget():
    llm = _llm(1, model="custom-unpriced-model")
    create = llm.client.chat.completions.create
    create.return_value = _stream()
    print(f"\n===== test_unknown_price_blocks_later_calls_instead_of_ignoring_budget =====")
    print(f"model            : {llm.model}  (不在内置定价表)")
    print(f"max_cost_usd     : ${llm.max_cost_usd}")
    print(f"estimated_cost   : {llm.estimated_cost}  (未知模型 -> None)")

    result = llm.chat(messages=[{"role": "user", "content": "hi"}])
    print(f"\n第 1 次 chat (成功，调 provider):")
    print(f"  content        : {result.content!r}")
    print(f"  prompt_tokens  : {llm.total_prompt_tokens}")
    print(f"  completion_tokens: {llm.total_completion_tokens}")
    print(f"  estimated_cost  : {llm.estimated_cost}  (仍为 None，无法算成本)")
    print(f"  create.call_count: {create.call_count}")
    assert result.content == "ok"

    print(f"\n第 2 次 chat (已知有 usage 但无定价，应抛 BudgetExceededError):")
    with pytest.raises(RuntimeError, match="pricing") as blocked:
        llm.chat(messages=[{"role": "user", "content": "again"}])
    print(f"  异常类型        : {type(blocked.value).__name__}")
    print(f"  异常消息        : {blocked.value}")
    print(f"  create.call_count: {create.call_count}  (仍为 1，第二次在 budget 检查阶段被阻断)")
    assert type(blocked.value).__name__ == "BudgetExceededError"
    assert create.call_count == 1


def test_budget_also_guards_litellm_backend():
    fake = types.ModuleType("litellm")
    fake.completion = mock.MagicMock()
    sys.modules["litellm"] = fake
    print(f"\n===== test_budget_also_guards_litellm_backend =====")
    try:
        llm = LiteLLM(model="openai/gpt-4o-mini", max_cost_usd=0)
        print(f"model            : {llm.model}")
        print(f"max_cost_usd     : {llm.max_cost_usd}  (0 = 立即阻断)")
        print(f"total_prompt_tokens: {llm.total_prompt_tokens}")
        print(f"litellm.completion 调用次数: {fake.completion.call_count}")
        with pytest.raises(RuntimeError, match="budget"):
            llm.chat(messages=[{"role": "user", "content": "hi"}])
        print(f"\n抛出异常后:")
        print(f"  litellm.completion 调用次数: {fake.completion.call_count}  (应为 0)")
        fake.completion.assert_not_called()
    finally:
        sys.modules.pop("litellm", None)


def test_configured_budget_serializes_shared_llm_calls():
    llm = _llm(1)
    create = llm.client.chat.completions.create
    barrier = threading.Barrier(2)
    state = {"active": 0, "peak": 0}
    state_lock = threading.Lock()
    print(f"\n===== test_configured_budget_serializes_shared_llm_calls =====")
    print(f"max_cost_usd     : ${llm.max_cost_usd}")
    print(f"线程数           : 2")
    print(f"预算锁           : RLock (可重入)")
    print(f"目标: 两个并发 chat 必须串行化，peak active = 1")

    def streaming_call(**kwargs):
        def chunks():
            with state_lock:
                state["active"] += 1
                state["peak"] = max(state["peak"], state["active"])
            time.sleep(0.05)
            usage = types.SimpleNamespace(prompt_tokens=1, completion_tokens=1)
            delta = types.SimpleNamespace(content="ok", tool_calls=None)
            yield types.SimpleNamespace(usage=usage, choices=[types.SimpleNamespace(delta=delta)])
            with state_lock:
                state["active"] -= 1

        return chunks()

    create.side_effect = streaming_call
    errors = []

    def worker():
        try:
            barrier.wait(timeout=2)
            llm.chat(messages=[{"role": "user", "content": "hi"}])
        except (RuntimeError, TypeError, ValueError) as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=3)

    print(f"\n结果:")
    print(f"  errors          : {errors}")
    print(f"  create.call_count: {create.call_count}  (两个线程各调一次)")
    print(f"  state['active']  : {state['active']}  (应回到 0)")
    print(f"  state['peak']    : {state['peak']}  (应=1，证明串行化)")
    print(f"  prompt_tokens    : {llm.total_prompt_tokens}  (两个线程各 1)")
    print(f"  completion_tokens: {llm.total_completion_tokens}")
    assert not errors
    assert create.call_count == 2
    assert state["peak"] == 1


# ============================================================================
# _drain 流式 chunk 聚合测试
# 模拟 OpenAI 流式协议的 6 个 chunk，验证 _drain 如何组装成 LLMResponse
# ============================================================================

def _make_tc_delta(idx, *, id=None, name=None, args=None):
    """构造 tool_call delta。

    对应 OpenAI 流式协议的 ChoiceDeltaToolCall:
      {index: 0, id: "call_xxx", type: "function", function: {name, arguments}}
    """
    return types.SimpleNamespace(
        index=idx,
        id=id,
        type="function",
        function=types.SimpleNamespace(name=name, arguments=args),
    )


def _make_chunk(*, content=None, tool_calls=None, usage=None, finish_reason=None, role=None):
    """构造一个模拟 OpenAI 流式 chunk 的 SimpleNamespace。

    对应 OpenAI 流式协议的 ChatCompletionChunk:
      {choices: [{delta: {...}, index: 0, finish_reason: ...}], usage: {...} | None}
    """
    # 第一层: delta (增量内容，只放非 None 的字段)
    delta = types.SimpleNamespace(
        **{k: v for k, v in [
            ("role", role),               # 通常只有第一个 chunk 有
            ("content", content),         # 文本增量
            ("tool_calls", tool_calls),   # 工具调用增量
        ] if v is not None}
    )

    # 第二层: choice (单个选项)
    choice = types.SimpleNamespace(
        delta=delta,
        index=0,
        finish_reason=finish_reason,   # "stop" / "tool_calls" / None
    )

    # 第三层: chunk (顶层，usage 只在最后一个 chunk 有)
    return types.SimpleNamespace(
        choices=[choice],
        usage=types.SimpleNamespace(**usage) if usage else None,
    )


def test_drain_streaming_chunks_assemble_llm_response():
    """模拟 6 个 OpenAI 流式 chunk，验证 _drain 的聚合过程。"""
    print(f"\n===== test_drain_streaming_chunks_assemble_llm_response =====")

    # 构造 6 个 chunk，完全模拟用户描述的 OpenAI 流式协议
    chunks = [
        # chunk #1: 开始，role=assistant
        _make_chunk(role="assistant", content=""),
        # chunk #2: 文本增量 "Hello"
        _make_chunk(content="Hello"),
        # chunk #3: 文本增量 " world"
        _make_chunk(content=" world"),
        # chunk #4: tool_call 开始，带 id 和 name
        _make_chunk(tool_calls=[_make_tc_delta(0, id="call_123", name="bash", args="")]),
        # chunk #5: tool_call 参数增量（JSON 被拆成两半）
        _make_chunk(tool_calls=[_make_tc_delta(0, args='{"command":')]),
        # chunk #6: 结束 + usage
        _make_chunk(
            content=None,
            finish_reason="tool_calls",
            usage={"prompt_tokens": 100, "completion_tokens": 50},
        ),
    ]

    stream = iter(chunks)
    llm = _llm(None)  # 无预算限制
    print(f"构造了 {len(chunks)} 个 chunk 的流式响应")

    # 调用 _drain，同时收集 on_token 回调
    collected_tokens = []
    result = llm._drain(stream, on_token=lambda t: collected_tokens.append(t), on_reasoning=None)

    print(f"\n--- _drain 结果 ---")
    print(f"  content          : {result.content!r}")
    print(f"  content 长度     : {len(result.content)}")
    print(f"  tool_calls 数量  : {len(result.tool_calls)}")
    for i, tc in enumerate(result.tool_calls):
        print(f"    [{i}] id={tc.id}  name={tc.name}  arguments={tc.arguments}")
    print(f"  prompt_tokens    : {result.prompt_tokens}")
    print(f"  completion_tokens: {result.completion_tokens}")
    print(f"  reasoning_content: {result.reasoning_content!r}")
    print(f"  on_token 收集    : {collected_tokens}")

    print(f"\n--- 验证 message property ---")
    msg = result.message
    print(f"  role             : {msg['role']}")
    print(f"  content          : {msg['content']!r}")
    print(f"  tool_calls       : {msg.get('tool_calls')}")
    print(f"  tool_call arguments (原始 JSON) : {msg['tool_calls'][0]['function']['arguments']!r}")

    print(f"\n--- 验证累计用量 ---")
    print(f"  total_prompt_tokens   : {llm.total_prompt_tokens}")
    print(f"  total_completion_tokens: {llm.total_completion_tokens}")

    # 断言
    assert result.content == "Hello world"
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].id == "call_123"
    assert result.tool_calls[0].name == "bash"
    # args='{"command":' 不是合法 JSON，json.loads 失败 -> 走 except 用空 dict
    assert result.tool_calls[0].arguments == {}
    assert result.prompt_tokens == 100
    assert result.completion_tokens == 50
    assert msg["role"] == "assistant"
    assert msg["content"] == "Hello world"
    assert len(msg["tool_calls"]) == 1
    assert msg["tool_calls"][0]["id"] == "call_123"
    assert llm.total_prompt_tokens == 100
    assert llm.total_completion_tokens == 50


def test_drain_streaming_with_valid_json_tool_call():
    """tool_call 参数 JSON 完整拼接后能正确解析。"""
    print(f"\n===== test_drain_streaming_with_valid_json_tool_call =====")

    chunks = [
        _make_chunk(content="Let me run that"),
        _make_chunk(tool_calls=[_make_tc_delta(0, id="call_abc", name="bash", args='{"command": ')]),
        _make_chunk(tool_calls=[_make_tc_delta(0, args='"ls"}')]),
        _make_chunk(finish_reason="tool_calls", usage={"prompt_tokens": 50, "completion_tokens": 20}),
    ]

    stream = iter(chunks)
    llm = _llm(None)
    result = llm._drain(stream, on_token=None, on_reasoning=None)

    print(f"  content          : {result.content!r}")
    print(f"  tool_calls[0]     : id={result.tool_calls[0].id}  name={result.tool_calls[0].name}")
    print(f"  arguments         : {result.tool_calls[0].arguments}")
    print(f"  prompt_tokens     : {result.prompt_tokens}")
    print(f"  completion_tokens : {result.completion_tokens}")

    assert result.content == "Let me run that"
    assert result.tool_calls[0].arguments == {"command": "ls"}
    assert result.prompt_tokens == 50
    assert result.completion_tokens == 20


def test_drain_reasoning_content_collected_separately():
    """thinking 模型的 reasoning_content 单独收集，不混入 content。"""
    print(f"\n===== test_drain_reasoning_content_collected_separately =====")

    # 模拟 DeepSeek 的 reasoning_content 字段
    reasoning_delta = types.SimpleNamespace(content="Let me think...", reasoning_content="用户问了...")
    reasoning_choice = types.SimpleNamespace(delta=reasoning_delta, index=0, finish_reason=None)
    reasoning_chunk = types.SimpleNamespace(choices=[reasoning_choice], usage=None)

    answer_delta = types.SimpleNamespace(content="The answer is 42", reasoning_content=None)
    answer_choice = types.SimpleNamespace(delta=answer_delta, index=0, finish_reason="stop")
    answer_chunk = types.SimpleNamespace(choices=[answer_choice], usage=types.SimpleNamespace(prompt_tokens=20, completion_tokens=10))

    stream = iter([reasoning_chunk, answer_chunk])
    llm = _llm(None)

    collected_reasoning = []
    result = llm._drain(stream, on_token=None, on_reasoning=lambda r: collected_reasoning.append(r))

    print(f"  content           : {result.content!r}")
    print(f"  reasoning_content  : {result.reasoning_content!r}")
    print(f"  on_reasoning 收集  : {collected_reasoning}")
    print(f"  prompt_tokens     : {result.prompt_tokens}")
    print(f"  completion_tokens : {result.completion_tokens}")

    assert result.content == "Let me think...The answer is 42"
    assert result.reasoning_content == "用户问了..."
    assert collected_reasoning == ["用户问了..."]
    assert result.prompt_tokens == 20
    assert result.completion_tokens == 10
