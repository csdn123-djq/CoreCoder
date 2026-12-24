"""LLM provider layer - thin wrapper over OpenAI-compatible APIs.

Since most providers (DeepSeek, Qwen, Kimi, GLM, Ollama, etc.) expose an
OpenAI-compatible endpoint, we just use the openai SDK directly.  Switch
provider by changing OPENAI_BASE_URL + OPENAI_API_KEY. That's it.

For providers that are NOT OpenAI-compatible (AWS Bedrock, Google Vertex,
etc.), use the LiteLLM backend which routes to 100+ providers through a
single unified interface. Set CORECODER_PROVIDER=litellm.
"""

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from openai import APIConnectionError, APIError, APITimeoutError, BadRequestError, OpenAI, RateLimitError


class BudgetExceededError(RuntimeError):
    """No further provider call is allowed by the estimated-cost budget."""


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class LLMResponse:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_content: str | None = None

    @property
    def message(self) -> dict:
        """Convert to OpenAI message format for appending to history."""
        msg: dict = {"role": "assistant", "content": self.content or None}
        if self.tool_calls:
            msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": json.dumps(tc.arguments),
                    },
                }
                for tc in self.tool_calls
            ]
            if self.reasoning_content is not None:
                msg["reasoning_content"] = self.reasoning_content
        return msg


# pricing per million tokens: (input, output)
# sources: openai.com/api/pricing, api-docs.deepseek.com, platform.claude.com,
#          platform.moonshot.ai, alibabacloud.com/help/en/model-studio
_PRICING = {
    # OpenAI - current flagships
    "gpt-5.5": (5, 30),
    "gpt-5.4": (2.5, 15),
    "gpt-5.4-mini": (0.75, 4.5),
    "gpt-5.4-nano": (0.2, 1.25),
    "o4-mini": (1.1, 4.4),
    # OpenAI - previous gen (still widely used)
    "gpt-4.1": (2, 8),
    "gpt-4.1-mini": (0.4, 1.6),
    "gpt-4.1-nano": (0.1, 0.4),
    "gpt-4o": (2.5, 10),
    "gpt-4o-mini": (0.15, 0.6),
    # DeepSeek
    "deepseek-chat": (0.27, 1.10),
    "deepseek-reasoner": (0.55, 2.19),
    # Anthropic Claude
    "claude-opus-4-6": (5, 25),
    "claude-sonnet-4-6": (3, 15),
    "claude-haiku-4-5": (1, 5),
    # Alibaba Qwen
    "qwen3-max": (0.78, 3.9),
    "qwen3-plus": (0.26, 0.78),
    "qwen-max": (0.78, 3.9),
    # MiniMax API
    "MiniMax-M4": (0.80, 3.10),
    # Moonshot Kimi
    "kimi-k3": (3, 15),
    "kimi-k2.5": (0.6, 3),
}

# same shape as the table above; entries here win over the built-ins
PRICING_FILE = Path.home() / ".corecoder" / "pricing.json"


def _load_pricing() -> dict:
    """Built-in prices overlaid with the user's pricing.json, so a new model
    or a price change lands without waiting for a release. A missing or
    broken file just means the built-ins."""
    pricing = dict(_PRICING)
    try:
        overrides = json.loads(PRICING_FILE.read_text(encoding="utf-8"))
        pricing.update({m: (float(r[0]), float(r[1])) for m, r in overrides.items()})
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError):
        pass
    return pricing


def estimate_cost_for_usage(model_usage: dict[str, tuple[int, int]]) -> float | None:
    """Estimate USD cost for per-model token totals, or None if a model has no price."""
    pricing = _load_pricing()
    cost = 0.0
    for model, (prompt_tokens, completion_tokens) in model_usage.items():
        if not prompt_tokens and not completion_tokens:
            continue
        rates = pricing.get(model)
        if rates is None:
            return None
        input_rate, output_rate = rates
        cost += prompt_tokens * input_rate / 1_000_000 + completion_tokens * output_rate / 1_000_000
    return cost


def _adapt_rejected_param(params: dict, exc: BadRequestError) -> bool:
    """Translate or drop one parameter a provider rejected with a 400.

    Newer OpenAI models (gpt-5, o-series) accept only ``max_completion_tokens``
    and the default temperature; the 400 message quotes the offender
    (``'max_tokens'``). Keep that name quoted: the rejection text
    for ``max_completion_tokens`` must not re-trigger the translation.
    Returns False when nothing recognizable was rejected.
    """
    message = str(exc).lower()
    if "'max_tokens'" in message and "max_tokens" in params:
        params["max_completion_tokens"] = params.pop("max_tokens")
        return True
    if "temperature" in message and "temperature" in params:
        params.pop("temperature")
        return True
    return False


class LLM:
    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str | None = None,
        fallback_models: list[str] | tuple[str, ...] | None = None,
        on_fallback=None,
        max_cost_usd: float | None = None,
        **kwargs,
    ):
        self.model = model
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.fallback_models = tuple(dict.fromkeys(m.strip() for m in fallback_models or () if m.strip()))
        self.on_fallback = on_fallback
        self.max_cost_usd = max_cost_usd
        self.extra = kwargs  # temperature, max_tokens, etc.
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self._usage_by_model: dict[str, list[int]] = {}
        self._usage_lock = threading.Lock()
        self._budget_lock = threading.RLock()

    @property
    def estimated_cost(self) -> float | None:
        """Rough cost estimate in USD, using the model that served each call."""
        usage = getattr(self, "_usage_by_model", None)
        if usage is not None:
            with self._usage_lock:
                model_usage = [(model, *counts) for model, counts in usage.items()]
                if not model_usage:
                    model_usage = [(self.model, self.total_prompt_tokens, self.total_completion_tokens)]
        else:
            # Keep lightweight LLM.__new__ embedders and older pickled objects valid.
            model_usage = [(self.model, self.total_prompt_tokens, self.total_completion_tokens)]
        return estimate_cost_for_usage(
            {model: (prompt_tokens, completion_tokens) for model, prompt_tokens, completion_tokens in model_usage},
        )

    def _check_budget(self):
        budget = getattr(self, "max_cost_usd", None)
        if budget is None:
            print(f"  [LLM._check_budget] 无预算限制, 放行")
            return
        cost = self.estimated_cost
        if cost is None:
            if self.total_prompt_tokens or self.total_completion_tokens:
                print(f"  [LLM._check_budget] 有 usage 但无定价, 抛 BudgetExceededError")
                raise BudgetExceededError(
                    f"Estimated-cost budget ${budget:.6f} cannot be checked because pricing "
                    "is missing for recorded model usage; add the model to pricing.json."
                )
            print(f"  [LLM._check_budget] 无 usage, 放行")
            return
        if cost >= budget:
            print(f"  [LLM._check_budget] cost=${cost:.6f} >= budget=${budget:.6f}, 阻断")
            raise BudgetExceededError(
                f"Estimated cost ${cost:.6f} has reached the budget ${budget:.6f}; no further model calls are allowed."
            )
        print(f"  [LLM._check_budget] cost=${cost:.6f} < budget=${budget:.6f}, 放行")

    @staticmethod
    def _is_transient_error(exc: Exception) -> bool:
        if isinstance(exc, (RateLimitError, APITimeoutError, APIConnectionError)):
            return True
        return isinstance(exc, APIError) and (getattr(exc, "status_code", None) or 0) >= 500

    def _create_stream(self, params: dict):
        """Create one stream, adapting only parameters the provider names in a 400."""
        while True:
            try:
                return self._call_with_retry(params)
            except BadRequestError as e:
                if _adapt_rejected_param(params, e):
                    continue
                if "stream_options" not in params:
                    raise
                params.pop("stream_options")

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        on_token=None,
        on_reasoning=None,
    ) -> LLMResponse:
        """Stream one response, enforcing the optional estimated-cost budget."""
        if getattr(self, "max_cost_usd", None) is None:
            return self._chat(messages, tools, on_token, on_reasoning)
        lock = getattr(self, "_budget_lock", None)
        if lock is None:
            lock = self._budget_lock = threading.RLock()
        # A shared LLM may serve several sub-agents. Keep the check, request and
        # usage accounting in one critical section when a budget is configured.
        with lock:
            self._check_budget()
            return self._chat(messages, tools, on_token, on_reasoning)

    def _chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        on_token=None,
        on_reasoning=None,
    ) -> LLMResponse:
        """Send messages, stream back response, handle tool calls.

        on_reasoning, when given, receives reasoning deltas from thinking
        models. Reasoning stays display-only for plain answers and OpenRouter;
        DeepSeek/Kimi reasoning_content is kept on tool-call turns because
        their thinking protocols require it in the following request.
        """
        models = (self.model, *(m for m in self.fallback_models if m != self.model))
        print(f"\n  [LLM._chat] 模型链: {models}  消息数={len(messages)}  tools={'有' if tools else '无'}")
        last_err = None
        for model_index, model in enumerate(models):
            print(f"  [LLM._chat] --- 尝试模型 [{model_index}] {model} ---")
            params: dict = {
                "model": model,
                "messages": messages,
                "stream": True,
                **self.extra,
                "stream_options": {"include_usage": True},
            }
            if tools:
                params["tools"] = tools

            try:
                stream = self._create_stream(params)
                print(f"  [LLM._chat] 流创建成功")
            except Exception as e:
                # Fallback is only for a request that never started streaming.
                # A 400 or an exhausted mid-stream retry must not be hidden by
                # replaying already visible output through another model.
                if model_index + 1 < len(models) and self._is_transient_error(e):
                    print(f"  [LLM._chat] 流创建失败: {type(e).__name__}: {e}  (可恢复, 切下一模型)")
                    last_err = e
                    continue
                print(f"  [LLM._chat] 流创建失败: {type(e).__name__}: {e}  (不可恢复, 抛异常)")
                raise

            if model_index and getattr(self, "on_fallback", None):
                print(f"  [LLM._chat] 触发 fallback 回调 -> {model}")
                self.on_fallback(model)
            for attempt in range(3):
                try:
                    print(f"  [LLM._chat] drain 尝试 [{attempt+1}/3]")
                    return self._drain(stream, on_token, on_reasoning, model=model)
                except (RateLimitError, APITimeoutError, APIConnectionError) as e:
                    print(f"  [LLM._chat] drain 失败: {type(e).__name__}: {e}")
                    last_err = e
                except APIError as e:
                    # retry 5xx mid-stream drops but not 4xx
                    status_code = getattr(e, "status_code", None)
                    if not status_code or status_code < 500:
                        print(f"  [LLM._chat] drain 失败: {type(e).__name__} status={status_code} (4xx, 不重试)")
                        raise
                    print(f"  [LLM._chat] drain 失败: {type(e).__name__} status={status_code} (5xx, 重试)")
                    last_err = e
                # Nothing has been executed yet, so re-issuing this same model's
                # request is safe. Create-time retries stay in _call_with_retry.
                if attempt < 2:
                    wait = 2**attempt
                    print(f"  [LLM._chat] 等待 {wait}s 后重建流")
                    time.sleep(wait)
                    stream = self._create_stream(params)
                    print(f"  [LLM._chat] 流重建成功")
            print(f"  [LLM._chat] 模型 {model} 3 次尝试全部失败")
            raise last_err
        print(f"  [LLM._chat] 所有模型都失败")
        raise last_err

    def _drain(self, stream, on_token, on_reasoning, model=None):
        """
        `create()` 本身只负责「打通管道」（大模型http请求），`_drain` 负责「接住从管道（大模型）里流出来的数据」。
        流式输出（Streaming）是目前大模型工程化落地的标准配置
        LLM 底层是“流”的，数据是被 SSE 协议切碎成一个个 Chunk 推过来的，
        所以代码中需要一个 _drain 方法作为流式数据聚合器
        消费一个 stream，拼成 LLMResponse。"""
        content_parts = []
        reasoning_parts = None  # 延迟初始化：没有 thinking model 就不分配
        tc_map = {}  # index -> {"id":..., "name":..., "args":...}
        prompt_tok = 0
        completion_tok = 0

        for chunk in stream:
            # usage 只在最后一个 chunk 出现： usage（用量）
            usage = getattr(chunk, "usage", None)
            if usage is not None:
                raw_prompt = getattr(usage, "prompt_tokens", 0)
                if raw_prompt is None:
                    raw_prompt = 0
                prompt_tok = raw_prompt

                raw_completion = getattr(usage, "completion_tokens", 0)
                if raw_completion is None:
                    raw_completion = 0
                completion_tok = raw_completion

            choices = getattr(chunk, "choices", None)
            if choices is None or len(choices) == 0:
                continue
            delta = choices[0].delta

            # ── thinking 模型 CoT 收集 ─────────────────────
            reasoning_content = getattr(delta, "reasoning_content", None)
            if reasoning_content is not None:
                if reasoning_parts is None:
                    reasoning_parts = []
                reasoning_parts.append(reasoning_content)

            reasoning_alt = getattr(delta, "reasoning", None)  # OpenRouter 格式
            if reasoning_content is not None:
                reasoning_to_show = reasoning_content
            else:
                reasoning_to_show = reasoning_alt

            if reasoning_to_show is not None and on_reasoning is not None:
                on_reasoning(reasoning_to_show)

            # ── 文本累积 + 回调 ─────────────────────────────
            chunk_text = getattr(delta, "content", None)
            if chunk_text is not None:
                content_parts.append(chunk_text)
                if on_token is not None:
                    on_token(chunk_text)

            # ── tool_call 碎片按 index 分桶 ─────────────────
            tool_calls_delta = getattr(delta, "tool_calls", None)
            if tool_calls_delta is not None:
                for tc_delta in tool_calls_delta:
                    idx = tc_delta.index

                    if idx not in tc_map:
                        tc_map[idx] = {"id": "", "name": "", "args": ""}

                    if tc_delta.id is not None:
                        tc_map[idx]["id"] = tc_delta.id

                    if tc_delta.function is not None:
                        if tc_delta.function.name is not None:
                            tc_map[idx]["name"] = tc_delta.function.name
                        if tc_delta.function.arguments is not None:
                            # ── 原 llm.py: tc_map[idx]["args"] += ... ──
                            #    += 是追加式拼接（流式拆成了多个碎片）
                            tc_map[idx]["args"] += tc_delta.function.arguments

        # ══════════════════════════════════════════════════════
        # 碎片全部读完后统一 json.loads
        # ══════════════════════════════════════════════════════
        parsed = []
        sorted_indices = sorted(tc_map.keys())
        for idx in sorted_indices:
            raw = tc_map[idx]
            try:
                args_dict = json.loads(raw["args"])
            except json.JSONDecodeError:
                args_dict = {}
            except KeyError:
                args_dict = {}
            parsed.append(ToolCall(
                id=raw["id"],
                name=raw["name"],
                arguments=args_dict,
            ))

        # ── 线程安全地累加 token 计数 ──────────────────────
        with self._usage_lock:
            self.total_prompt_tokens += prompt_tok
            self.total_completion_tokens += completion_tok

            if hasattr(self, "_usage_by_model"):
                # ── 原 llm.py: usage = self._usage_by_model.setdefault(model or self.model, [0, 0])
                #    去糖：手动检查 + 创建
                if model is None:
                    key = self.model
                else:
                    key = model

                if key not in self._usage_by_model:
                    self._usage_by_model[key] = [0, 0]
                usage = self._usage_by_model[key]
                usage[0] += prompt_tok
                usage[1] += completion_tok

        # ── 构造 LLMResponse 返回 ───────────────────────────
        full_content = "".join(content_parts)

        if reasoning_parts is None:
            full_reasoning = None
        else:
            full_reasoning = "".join(reasoning_parts)

        return LLMResponse(
            content=full_content,
            tool_calls=parsed,
            prompt_tokens=prompt_tok,
            completion_tokens=completion_tok,
            reasoning_content=full_reasoning,
        )

    def _call_with_retry(self, params: dict, max_retries: int = 3):
        """发起一次流式请求，瞬时错误用指数退避重试。

        「流创建」与「流消费」分离:
          - create() 只负责「接通管道」：向大模型发 HTTP 请求、建立 SSE
            长连接，然后立即返回一个 Stream 迭代器（数据还没到本地）。
          - _drain() 负责「接住水流」：在 ``for chunk in stream`` 中
            逐块接收大模型推回的 token，并组装成 LLMResponse。

        重试边界:
          - 流创建阶段失败（限流/超时/连接拒绝/5xx）→ 安全重试，
            因为用户还没看到任何输出，重试不会产生重复内容。
          - 4xx 错误（如参数不合法）→ 不重试，直接抛。
        """
        for attempt in range(max_retries):
            try:
                self._check_budget()
                # 接通管道：发起 HTTP 请求 + 建立 SSE 连接，返回 Stream 迭代器
                # 水流（大模型的回答）在 _drain 的 for chunk in stream 中才逐块到达
                return self.client.chat.completions.create(**params)
            except (RateLimitError, APITimeoutError, APIConnectionError):
                # 限流/超时/连接拒绝: 等指数退避后重试
                if attempt == max_retries - 1:
                    raise
                wait = 2 ** attempt
                time.sleep(wait)
            except APIError as e:
                # 5xx 服务端错误可重试; 4xx 客户端错误不重试
                # base APIError 没有 status_code，防御性读取
                status_code = getattr(e, "status_code", None)
                if status_code and status_code >= 500 and attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
                else:
                    raise


class LiteLLM(LLM):
    """LLM backend via LiteLLM, supporting 100+ providers.

    Use this when your target provider is NOT OpenAI-compatible
    (AWS Bedrock, Google Vertex, Cohere, etc.) or when you want
    a single interface to switch between any provider by changing
    the model string.

    Set CORECODER_PROVIDER=litellm and use LiteLLM model strings
    like ``anthropic/claude-3-haiku``, ``bedrock/anthropic.claude-v2``,
    ``vertex_ai/gemini-pro``, etc.
    """

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        fallback_models: list[str] | tuple[str, ...] | None = None,
        on_fallback=None,
        max_cost_usd: float | None = None,
        **kwargs,
    ):
        # skip LLM.__init__ which creates an OpenAI client
        self.model = model
        self.api_key = api_key
        self.base_url = base_url
        self.fallback_models = tuple(dict.fromkeys(m.strip() for m in fallback_models or () if m.strip()))
        self.on_fallback = on_fallback
        self.max_cost_usd = max_cost_usd
        self.extra = kwargs
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self._usage_by_model: dict[str, list[int]] = {}
        self._usage_lock = threading.Lock()
        self._budget_lock = threading.RLock()

    @staticmethod
    def _is_transient_error(exc: Exception) -> bool:
        message = str(exc).lower()
        return any(
            keyword in message
            for keyword in ["rate_limit", "timeout", "connection", "500", "502", "503", "504", "529"]
        )

    def _call_with_retry(self, params: dict, max_retries: int = 3):
        """Retry on transient errors with exponential backoff via litellm."""
        import litellm

        params["drop_params"] = True
        if self.api_key:
            params["api_key"] = self.api_key
        if self.base_url:
            params["api_base"] = self.base_url

        for attempt in range(max_retries):
            try:
                self._check_budget()
                return litellm.completion(**params)
            except Exception as e:
                if self._is_transient_error(e) and attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
                else:
                    raise
