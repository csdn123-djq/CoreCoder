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
