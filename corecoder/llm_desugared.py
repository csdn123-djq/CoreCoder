"""LLM provider layer — 语法糖已展开版（功能与 llm.py 完全一致）。

这个文件是 llm.py 的"去糖版本"——把所有列表推导式、字典推导式、
嵌套三元表达式、setdefault、getattr 链式调用等高级语法糖，
全部展开成最直白的 for 循环 + if-else + 中间变量。

对照学习时，先看 llm.py 的简短版，再看本文件的直白版——
就能看懂 Python 语法糖在底层到底翻译成了什么。
"""

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from openai import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    BadRequestError,
    OpenAI,
    RateLimitError,
)


# ──────────────────────────────────────────────────────────────────────────
# 自定义异常
# ──────────────────────────────────────────────────────────────────────────

class BudgetExceededError(RuntimeError):
    """预算耗尽时抛出。"""


# ──────────────────────────────────────────────────────────────────────────
# ToolCall — LLM 返回的单个工具调用
# ──────────────────────────────────────────────────────────────────────────

@dataclass
class ToolCall:
    id: str          # 协议匹配用，必须和 tool reply 的 tool_call_id 一致
    name: str        # 工具名，Agent 通过它在 _tool_by_name 字典里找实例
    arguments: dict  # 参数（已 json.loads 成 dict，Agent 内部方便操作）


# ──────────────────────────────────────────────────────────────────────────
# LLMResponse — 一次流式响应的完整结果
# ──────────────────────────────────────────────────────────────────────────

@dataclass
class LLMResponse:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_content: str | None = None

    @property
    def message(self) -> dict:
        """把 LLMResponse 转成 OpenAI 协议格式的 dict，塞回 messages 历史。"""

        # ── 原 llm.py 写法 ─────────────────────────────────────
        #   msg = {"role": "assistant", "content": self.content or None}
        # ── 去糖后 ─────────────────────────────────────────────

        # self.content or None 的意思：空字符串 → None（协议要求）
        if self.content:
            content_for_api = self.content
        else:
            content_for_api = None

        msg = {
            "role": "assistant",
            "content": content_for_api,
        }

        # ── 原 llm.py 写法 ─────────────────────────────────────
        #   if self.tool_calls:
        #       msg["tool_calls"] = [
        #           {
        #               "id": tc.id,
        #               "type": "function",
        #               "function": {
        #                   "name": tc.name,
        #                   "arguments": json.dumps(tc.arguments),
        #               },
        #           }
        #           for tc in self.tool_calls
        #       ]
        # ── 去糖后 ─────────────────────────────────────────────

        if len(self.tool_calls) > 0:
            tool_calls_for_api = []       # 创建空列表
            for tc in self.tool_calls:    # for 循环遍历
                # arguments 在 ToolCall 里是 dict，协议要求 JSON 字符串
                # tc.arguments： 转变成JSON格式
                args_json_str = json.dumps(tc.arguments)
                one_tool_call_dict = {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        # argument： 是参数，以Json形式存在
                        "arguments": args_json_str,
                    },
                }
                tool_calls_for_api.append(one_tool_call_dict)  # 逐个 append
            msg["tool_calls"] = tool_calls_for_api

            # think 模型的 CoT 内容，在 tool_call 轮次必须带回（协议要求）
            if self.reasoning_content is not None:
                msg["reasoning_content"] = self.reasoning_content

        return msg


# ──────────────────────────────────────────────────────────────────────────
# 价格表（硬编码 + 用户 pricing.json 覆盖）
# ──────────────────────────────────────────────────────────────────────────

_PRICING = {
    # key = 模型名, value = (输入单价$/1M, 输出单价$/1M)
    "gpt-5.5": (5, 30),
    "deepseek-chat": (0.27, 1.10),
    "deepseek-reasoner": (0.55, 2.19),
    "claude-opus-4-6": (5, 25),
    "qwen3-max": (0.78, 3.9),
    "kimi-k3": (3, 15),
    # ... 省略更多，和 llm.py 完全一样
}

PRICING_FILE = Path.home() / ".corecoder" / "pricing.json"


def _load_pricing() -> dict:
    """加载价格表：内置版 + 用户 JSON 覆盖。"""
    pricing = dict(_PRICING)          # 复制一份，不修改内置表
    try:
        raw = PRICING_FILE.read_text(encoding="utf-8")
        overrides = json.loads(raw)

        # ── 原 llm.py 写法 ─────────────────────────────────────
        #   pricing.update({m: (float(r[0]), float(r[1])) for m, r in overrides.items()})
        # ── 去糖后 ─────────────────────────────────────────────

        overrides_clean = {}
        for model_name, price_list in overrides.items():
            input_price = float(price_list[0])
            output_price = float(price_list[1])
            overrides_clean[model_name] = (input_price, output_price)
        # 使用 overrides_clean去覆盖原来的pricing： 相同即覆盖更新，未存在即添加进去
        pricing.update(overrides_clean)
    except OSError:
        pass    # 文件不存在 → 跳过，继续用内置表
    except ValueError:
        pass    # JSON 解析失败 → 跳过
    except (TypeError, KeyError, IndexError, AttributeError):
        pass    # 格式不对（缺字段、类型错）→ 跳过
    return pricing


def estimate_cost_for_usage(model_usage):
    """按模型分别计算总费用（美元）。"""
    pricing = _load_pricing()
    total_cost = 0.0

    # ── 原 llm.py 写法 ─────────────────────────────────────
    #   for model, (prompt_tokens, completion_tokens) in model_usage.items():
    # ── 去糖后 ─────────────────────────────────────────────

    for model, token_counts in model_usage.items():
        prompt_tokens = token_counts[0]
        completion_tokens = token_counts[1]

        if prompt_tokens == 0 and completion_tokens == 0:
            continue

        rates = pricing.get(model)
        if rates is None:
            return None   # 这个模型没定价 → 整个估算返回 None

        input_rate = rates[0]
        output_rate = rates[1]
        input_cost = prompt_tokens * input_rate / 1_000_000
        output_cost = completion_tokens * output_rate / 1_000_000
        total_cost += input_cost + output_cost

    return total_cost


# ──────────────────────────────────────────────────────────────────────────
# Provider 400 参数自适应
# ──────────────────────────────────────────────────────────────────────────

def _adapt_rejected_param(params, exc):
    """Provider 报 400 时，自动修复被拒绝的参数名。"""
    message_lower = str(exc).lower()

    # 情况 1: 新模型不接受 max_tokens，要改名成 max_completion_tokens
    if "'max_tokens'" in message_lower and "max_tokens" in params:
        # ── 原 llm.py 写法 ─────────────────────────────────────
        #   params["max_completion_tokens"] = params.pop("max_tokens")
        # ── 去糖后 ─────────────────────────────────────────────
        old_value = params["max_tokens"]
        del params["max_tokens"]
        params["max_completion_tokens"] = old_value
        return True

    # 情况 2: 新模型不接受 temperature，直接删掉
    if "temperature" in message_lower and "temperature" in params:
        # ── 原 llm.py 写法 ─────────────────────────────────────
        #   params.pop("temperature")
        # ── 去糖后 ─────────────────────────────────────────────
        del params["temperature"]
        return True

    return False   # 不认识被拒的参数 → 让异常继续 propagate


# ──────────────────────────────────────────────────────────────────────────
# LLM 类 — 主入口
# ──────────────────────────────────────────────────────────────────────────

class LLM:
    def __init__(
        self,
        model,
        api_key,
        base_url=None,
        fallback_models=None,
        on_fallback=None,
        max_cost_usd=None,
        **kwargs,
    ):
        self.model = model
        self.client = OpenAI(api_key=api_key, base_url=base_url)

        # ── 原 llm.py 写法 ─────────────────────────────────────
        #   self.fallback_models = tuple(dict.fromkeys(m.strip() for m in fallback_models or () if m.strip()))
        # ── 去糖后 ─────────────────────────────────────────────
        if fallback_models is None:
            raw_list = []
        else:
            raw_list = fallback_models

        stripped_list = []
        for m in raw_list:
            stripped = m.strip()
            if stripped != "":
                stripped_list.append(stripped)

        # dict.fromkeys 自动去重 + 保序（字典 key 在 Python 3.7+ 保序）
        seen = {}
        for m in stripped_list:
            if m not in seen:
                seen[m] = None
        deduped_list = list(seen.keys())
        self.fallback_models = tuple(deduped_list)

        self.on_fallback = on_fallback
        self.max_cost_usd = max_cost_usd
        self.extra = kwargs  # **kwargs 捕获的额外参数，后面会展开成 params

        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self._usage_by_model = {}
        self._usage_lock = threading.Lock()
        self._budget_lock = threading.RLock()

    @property
    def estimated_cost(self):
        """估算累计费用（美元）。"""
        # 获取对象的属性值：获取_usage_by_model属性的值
        usage_dict = getattr(self, "_usage_by_model", None)

        # ── 原 llm.py 写法 ─────────────────────────────────────
        #   model_usage = [(model, *counts) for model, counts in usage.items()]
        #   + 后面又用 dict 推导式转回去
        # ── 全部去糖 ─────────────────────────────────────────────

        if usage_dict is not None:
            # 加锁，调用acquire()
            with self._usage_lock:
                model_usage_for_function = {}
                for model, counts in usage_dict.items():
                    prompt_tokens = counts[0]
                    completion_tokens = counts[1]
                    model_usage_for_function[model] = (prompt_tokens, completion_tokens)

                if len(model_usage_for_function) == 0:
                    # dict 为空 → 用全局计数代替
                    model_usage_for_function[self.model] = (
                        self.total_prompt_tokens,
                        self.total_completion_tokens,
                    )
        else:
            # _usage_by_model 不存在（向后兼容 pickle）
            model_usage_for_function = {
                self.model: (self.total_prompt_tokens, self.total_completion_tokens),
            }
         # 根据模型 去计算总费用： 按模型分别计算总费用（美元）
        return estimate_cost_for_usage(model_usage_for_function)

    def _check_budget(self):
        """检查预算，超了就 raise。"""
        budget = getattr(self, "max_cost_usd", None)
        if budget is None:
            return   # 没配预算 → 放行
        # 计算模型的总费用多少
        cost = self.estimated_cost
        if cost is None:
            # cost 算不出来（某个模型没定价）
            if self.total_prompt_tokens > 0 or self.total_completion_tokens > 0:
                # 已经有消费了但算不出来 → 拒绝（怕超了不知道）
                raise BudgetExceededError(
                    f"Estimated-cost budget ${budget:.6f} cannot be checked "
                    f"because pricing is missing."
                )
            return   # 还没花钱 → 放行第一次调用
        # 成本  > 预算费用： 抛出异常
        if cost >= budget:
            raise BudgetExceededError(
                f"Estimated cost ${cost:.6f} has reached the budget ${budget:.6f}."
            )

    @staticmethod
    def _is_transient_error(exc):
        """判断异常是不是临时错误（可以重试）。"""
        # SDK 已经帮我们判定了
        if isinstance(exc, (RateLimitError, APITimeoutError, APIConnectionError)):
            return True

        # APIError + 5xx 服务端错误
        if isinstance(exc, APIError):
            status_code = getattr(exc, "status_code", None)
            if status_code is None:
                status_code = 0
            if status_code >= 500:
                return True

        return False

    def _create_stream(self, params):
        """创建一次 stream，自动适配 provider 参数。"""
        while True:
            try:
                return self._call_with_retry(params)
            except BadRequestError as e:
                # 修复参数名，如：新模型不接受 max_tokens，要改名成 max_completion_tokens
                fixed = _adapt_rejected_param(params, e)
                if fixed:
                # continue 的作用：跳过本次循环剩下的代码，直接回到 while True 的开头，用修改后的参数再次发起请求
                    continue   # 改了参数 → 再试一次

                if "stream_options" not in params:
                    raise
                # 检查参数里有没有 stream_options。
                # 如果有，执行 del params["stream_options"]（删除这个可能导致报错的参数）。
                #del后再次走到 While True，发起请求
                del params["stream_options"]

    def chat(self, messages, tools=None, on_token=None, on_reasoning=None):
        """入口方法。有预算时加锁包裹"检查→请求→记账"三步。"""
        if getattr(self, "max_cost_usd", None) is None:
            # 没配预算 → 直接调用，0 额外开销
            return self._chat(messages, tools, on_token, on_reasoning)

        # 配了预算 → 需要 RLock 保护原子性
        lock = getattr(self, "_budget_lock", None)
        if lock is None:
            lock = self._budget_lock = threading.RLock()

        with lock:
            self._check_budget()
            return self._chat(messages, tools, on_token, on_reasoning)

    def _chat(self, messages, tools=None, on_token=None, on_reasoning=None):
        """主循环：provider 层 fallback + mid-stream 重试。"""

        # ── 原 llm.py 写法 ─────────────────────────────────────
        #   models = (self.model, *(m for m in self.fallback_models if m != self.model))
        # ── 去糖后 ─────────────────────────────────────────────
        models = [self.model]
        # 兜底数组，循环并添加到 数组中供调用时兜底使用
        for m in self.fallback_models:
            if m != self.model:
                models.append(m)

        last_err = None

        # ══════════════════════════════════════════════════════
        # 外层 for —— provider 层 fallback
        # ══════════════════════════════════════════════════════
        for model_index, model in enumerate(models):
            params = {
                "model": model,
                "messages": messages,
                "stream": True,
                # ── 原 llm.py: **self.extra ─────────────────────
                #    去糖：手动展开成 dict copy
            }
           # 遍历 extra等参数下的键值对，然后存储在params
            for key, value in self.extra.items():
                params[key] = value

            params["stream_options"] = {"include_usage": True}

            if tools is not None and len(tools) > 0:
                params["tools"] = tools

            try:
                stream = self._create_stream(params)
            except Exception as e:
                # fallback 只在"请求尚未开始流式"时才生效
                more_fallbacks_exist = model_index + 1 < len(models)
                # 如果备用模型可用 + 返回的常见错误： 交给下个兜底模型 发起调用
                if more_fallbacks_exist and self._is_transient_error(e):
                    last_err = e
                    continue   # 切下一个模型
                raise        # 不能 fallback → 直接冒泡

            # 触发 on_fallback 回调（非主模型时）
            if model_index > 0 and getattr(self, "on_fallback", None) is not None:
                self.on_fallback(model)

            # ══════════════════════════════════════════════════════
            # 内层 for —— mid-stream 重试：
            # 在流式数据传输的过程中，如果因为网络波动等临时原因导致传输中断，程序会自动丢弃当前不完整的流，
            # 并重新发起一次全新的请求，直到成功或达到最大重试次数
            # ══════════════════════════════════════════════════════
            for attempt in range(3):
                try:
                    return self._drain(stream, on_token, on_reasoning, model=model)
                except RateLimitError as e:
                    last_err = e
                except APITimeoutError as e:
                    last_err = e
                except APIConnectionError as e:
                    last_err = e
                except APIError as e:
                    status_code = getattr(e, "status_code", None)
                    if status_code is None:
                        status_code = 0
                    if status_code < 500:
                        raise   # 客户端错误 → 重试没用
                    last_err = e

                # 还能重试就 sleep + 重建 stream
                if attempt < 2:
                    wait = 2 ** attempt   # 指数退避：1s, 2s, 4s
                    time.sleep(wait)
                    stream = self._create_stream(params)

            raise last_err   # 3 次都不行 → 冒泡到外层 for

        raise last_err

    def _drain(self, stream, on_token, on_reasoning, model=None):
        """
        流式输出（Streaming）是目前大模型工程化落地的标准配置
        LLM 底层是“流”的，数据是被 SSE 协议切碎成一个个 Chunk 推过来的，
        所以代码中需要一个 _drain 方法作为流式数据聚合器
        消费一个 stream，拼成 LLMResponse。"""
        content_parts = []
        reasoning_parts = None    # 延迟初始化：没有 thinking model 就不分配
        tc_map = {}               # index -> {"id":..., "name":..., "args":...}
        prompt_tok = 0
        completion_tok = 0

        for chunk in stream:
            # usage 只在最后一个 chunk 出现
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

    def _call_with_retry(self, params, max_retries=3):
        """创建时重试：3 次指数退避。"""
        for attempt in range(max_retries):
            try:
                self._check_budget()
                return self.client.chat.completions.create(**params)
            except RateLimitError:
                if attempt == max_retries - 1:
                    raise
                wait = 2 ** attempt
                time.sleep(wait)
            except APITimeoutError:
                if attempt == max_retries - 1:
                    raise
                wait = 2 ** attempt
                time.sleep(wait)
            except APIConnectionError:
                if attempt == max_retries - 1:
                    raise
                wait = 2 ** attempt
                time.sleep(wait)
            except APIError as e:
                status_code = getattr(e, "status_code", None)
                if status_code is None:
                    status_code = 0
                if status_code >= 500 and attempt < max_retries - 1:
                    wait = 2 ** attempt
                    time.sleep(wait)
                else:
                    raise


# ──────────────────────────────────────────────────────────────────────────
# LiteLLM 子类 — 复用基类 90% 的逻辑，只换 provider 适配层
# ──────────────────────────────────────────────────────────────────────────

class LiteLLM(LLM):
    """通过 LiteLLM 路由到 100+ provider（Bedrock、Vertex、Cohere 等）。"""

    def __init__(
        self,
        model,
        api_key=None,
        base_url=None,
        fallback_models=None,
        on_fallback=None,
        max_cost_usd=None,
        **kwargs,
    ):
        # 跳过重写 LLM.__init__（它会创建 OpenAI client，我们不需要）
        self.model = model
        self.api_key = api_key
        self.base_url = base_url

        # 和 LLM.__init__ 里完全一样的去糖逻辑
        if fallback_models is None:
            raw_list = []
        else:
            raw_list = fallback_models
        stripped_list = []
        for m in raw_list:
            stripped = m.strip()
            if stripped != "":
                stripped_list.append(stripped)
        seen = {}
        for m in stripped_list:
            if m not in seen:
                seen[m] = None
        self.fallback_models = tuple(seen.keys())

        self.on_fallback = on_fallback
        self.max_cost_usd = max_cost_usd
        self.extra = kwargs
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self._usage_by_model = {}
        self._usage_lock = threading.Lock()
        self._budget_lock = threading.RLock()

    @staticmethod
    def _is_transient_error(exc):
        message_lower = str(exc).lower()
        transient_keywords = ["rate_limit", "timeout", "connection", "500", "502", "503", "504", "529"]
        for kw in transient_keywords:
            if kw in message_lower:
                return True
        return False

    def _call_with_retry(self, params, max_retries=3):
        import litellm    # 延迟 import，没装也不报错

        params["drop_params"] = True    # 让 LiteLLM 自动删不支持的参数
        if self.api_key is not None:
            params["api_key"] = self.api_key
        if self.base_url is not None:
            params["api_base"] = self.base_url

        for attempt in range(max_retries):
            try:
                self._check_budget()
                return litellm.completion(**params)
            except Exception as e:
                if self._is_transient_error(e) and attempt < max_retries - 1:
                    wait = 2 ** attempt
                    time.sleep(wait)
                else:
                    raise
