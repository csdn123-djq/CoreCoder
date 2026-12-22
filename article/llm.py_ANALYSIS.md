# llm.py 逐行代码详解

**源文件**：`corecoder/llm.py`
**总行数**：464 行
**职责**：封装 OpenAI 兼容 API 的流式调用，包含——流式解析、重试、预算控制、fallback 模型链、Provider 400 自适应、think 模型 CoT 收集

---

## 目录

- [文件头 docstring（L1-L10）](#文件头-docstringl1-l10)
- [Imports（L12-L18）](#importsl12-l18)
- [BudgetExceededError 自定义异常（L21-L22）](#budgetexceedederror-自定义异常l21-l22)
- [ToolCall dataclass（L25-L29）](#toolcall-dataclassl25-l29)
- [LLMResponse dataclass + message property（L32-L58）](#llmresponse-dataclass--message-propertyl32-l58)
- [价格表 + 加载逻辑（L61-L124）](#价格表--加载逻辑l61-l124)
- [_adapt_rejected_param（L127-L143）](#_adapt_rejected_paraml127-l143)
- [LLM 类 init（L146-L167）](#llm-类-initl146-l167)
- [estimated_cost property（L169-L183）](#estimated_cost-propertyl169-l183)
- [_check_budget（L185-L200）](#_check_budgetl185-l200)
- [_is_transient_error（L202-L206）](#_is_transient_errorl202-l206)
- [_create_stream（L208-L218）](#_create_streaml208-l218)
- [chat() 入口（L220-L237）](#chat-入口l220-l237)
- [_chat() 主循环（L239-L296）](#_chat-主循环l239-l296)
- [_drain() 流式解析（L298-L379）](#_drain-流式解析l298-l379)
- [_call_with_retry（L381-L398）](#_call_with_retryl381-l398)
- [LiteLLM 子类（L401-L464）](#litellm-子类l401-l464)
- [整体执行流程时序图](#整体执行流程时序图)
- [关键设计决策总结](#关键设计决策总结)
- [语法小抄](#语法小抄)

---

## 文件头 docstring（L1-L10）

### L1-L10

```python
"""LLM provider layer - thin wrapper over OpenAI-compatible APIs.

Since most providers (DeepSeek, Qwen, Kimi, GLM, Ollama, etc.) expose an
OpenAI-compatible endpoint, we just use the openai SDK directly.  Switch
provider by changing OPENAI_BASE_URL + OPENAI_API_KEY. That's it.

For providers that are NOT OpenAI-compatible (AWS Bedrock, Google Vertex,
etc.), use the LiteLLM backend which routes to 100+ providers through a
single unified interface. Set CORECODER_PROVIDER=litellm.
"""
```

**设计哲学**：薄封装。CoreCoder 不自己实现 HTTP 客户端，直接用官方 openai SDK。绝大多数国内大模型提供商（DeepSeek、通义、Kimi、Ollama）都暴露 OpenAI 兼容端点——只需改 `base_url` + `api_key` 就能切换。非兼容的（Bedrock、Vertex）走 LiteLLM 子类。

---

## Imports（L12-L18）

### L12

```python
import json
```

标准库。用于 `json.loads()`（解析 tool_call 的 arguments 字符串）和 `json.dumps()`（ToolCall dataclass → OpenAI 协议格式的 arguments JSON 字符串）。

### L13

```python
import threading
```

标准库。提供 `Lock` 和 `RLock`——多线程下保护 token 计数、预算检查和 usage 统计。Agent 并行执行多个 tool call 时会起多个线程，每个线程都可能产生 LLM 调用。

### L14

```python
import time
```

标准库。`time.sleep()` 实现指数退避重试。

### L15

```python
from dataclasses import dataclass, field
```

标准库（Python 3.7+）。`@dataclass` 装饰器自动为类生成 `__init__`、`__repr__`、`__eq__` 等方法，让定义数据容器变得极简。`field(default_factory=list)` 是 dataclass 的高级语法——解决可变默认值问题（详见语法小抄）。

### L16

```python
from pathlib import Path
```

标准库。用于定位用户自定义的 `pricing.json` 文件（`Path.home() / ".corecoder" / "pricing.json"`）。

### L18

```python
from openai import APIConnectionError, APIError, APITimeoutError, BadRequestError, OpenAI, RateLimitError
```

openai SDK 的异常类和客户端类。五种异常类覆盖了 API 调用的所有常见失败场景：

| 异常 | 含义 |
|---|---|
| `RateLimitError` | 429 限流（每秒/每分钟请求超了） |
| `APITimeoutError` | 请求超时 |
| `APIConnectionError` | 网络连接失败（DNS、TCP、TLS） |
| `BadRequestError` | 400 参数错误 |
| `APIError` | 其他所有错误（status_code ≥ 400） |

---

## BudgetExceededError 自定义异常（L21-L22）

### L21-L22

```python
class BudgetExceededError(RuntimeError):
    """No further provider call is allowed by the estimated-cost budget."""
```

继承自 `RuntimeError`。不是 API 层面的错误，而是 CoreCoder **自己主动终止**的预算控制异常。`chat()` 调用前先 `_check_budget()`，预算超了就 raise 这个异常→Agent 循环捕获→`return "(reached budget limit)"`。

---

## ToolCall dataclass（L25-L29）

### L25

```python
@dataclass
```

**dataclass 装饰器**——自动生成 `__init__`、`__repr__`、`__eq__`、`__hash__`（如果所有字段都是可哈希的）。

### L26-L29

```python
class ToolCall:
    id: str
    name: str
    arguments: dict
```

三字段，**无默认值**（都是必填）。每个字段的含义：

| 字段 | 来源 | 用途 |
|---|---|---|
| `id` | LLM 返回的 `tool_calls[].id` | 协议匹配——tool reply 的 `tool_call_id` 必须等于它 |
| `name` | LLM 返回的 `tool_calls[].function.name` | Agent 通过它在 `_tool_by_name` 字典里找 Tool 实例 |
| `arguments` | LLM 返回的 `tool_calls[].function.arguments`（JSON 字符串→dict） | 传给 `tool.execute(**arguments)` 执行 |

**不用 dataclass 会是什么样**：

```python
# 反模式：手写 __init__
class ToolCall:
    def __init__(self, id, name, arguments):
        self.id = id
        self.name = name
        self.arguments = arguments
    
    def __repr__(self):
        return f"ToolCall(id={self.id}, name={self.name}, arguments={self.arguments})"
    
    def __eq__(self, other):
        return self.id == other.id and self.name == other.name and self.arguments == other.arguments
```

dataclass 一行装饰器搞定。

---

## LLMResponse dataclass + message property（L32-L58）

### L32-L38

```python
@dataclass
class LLMResponse:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_content: str | None = None
```

**五个字段，三个有默认值**：

| 字段 | 默认值 | 含义 |
|---|---|---|
| `content` | `""` | LLM 生成的纯文本。tool_call 轮次通常为空字符串或 None |
| `tool_calls` | `field(default_factory=list)` | ToolCall 对象列表。空列表表示 LLM 没请求工具 |
| `prompt_tokens` | `0` | 本次请求消耗的 prompt tokens（计费用） |
| `completion_tokens` | `0` | 本次请求消耗的 completion tokens（计费用） |
| `reasoning_content` | `None` | think 模型（deepseek-reasoner、kimi-k3）的 CoT（Chain-of-Thought）文本 |

**`field(default_factory=list)` 的语法解释**：

```python
# ❌ 反模式：不要这样写默认值
tool_calls: list[ToolCall] = []
# 因为 [] 是可变对象，所有实例共享同一个 list，改一个就改了全部

# ✅ 正模式：用 default_factory
tool_calls: list[ToolCall] = field(default_factory=list)
# 每次创建新实例时，dataclass 会自动执行 list() 生成一个新的空列表
```

`str | None` 是 Python 3.10+ 的联合类型写法（等价于 `Optional[str]`）。

### L40-L58 message property

```python
    @property
    def message(self) -> dict:
```

**@property 装饰器**——把方法当属性访问。`resp.message` 看起来像读字段，实际是调这个方法。调用方不需要加括号 `resp.message()`。

### L42

```python
        """Convert to OpenAI message format for appending to history."""
```

docstring。

### L43

```python
        msg: dict = {"role": "assistant", "content": self.content or None}
```

**构造 OpenAI 协议格式的 assistant 消息 dict**。

`self.content or None` 的含义：如果 `self.content` 是空字符串 `""`（falsy），用 `None` 代替。协议要求 content 为空时传 `null`（JSON 的 null → Python 的 None），不是空字符串。

### L44-L55 tool_calls 转协议格式

```python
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
```

**列表推导式**。把 `list[ToolCall]`（agent 内部 dataclass 列表）转成协议格式 `list[dict]`。

**关键转换**：`json.dumps(tc.arguments)` —— arguments 在 ToolCall 里是 Python `dict`（agent 内部方便操作），但协议要求是 **JSON 字符串**（因为 LLM 原始返回的就是字符串形式，API 层不做自动转换）。

### L56-L57 think 模型支持

```python
            if self.reasoning_content is not None:
                msg["reasoning_content"] = self.reasoning_content
```

DeepSeek/Kimi 等 think 模型的 CoT 内容。协议要求**如果 assistant 消息有 tool_calls 且有 reasoning_content，下一轮请求必须把 reasoning_content 也带回**——否则模型会困惑自己上一轮怎么想的。所以 message property 会在 tool_call 轮次自动带上 reasoning_content。

### L58

```python
        return msg
```

返回最终 dict。这就是 `agent.py L97` 的 `self.messages.append(resp.message)` 追加的内容。

---

## 价格表 + 加载逻辑（L61-L124）

### L61-L93 _PRICING 硬编码价格表

```python
_PRICING = {
    "gpt-5.5": (5, 30),          # (输入$/1M, 输出$/1M)
    "deepseek-chat": (0.27, 1.10),
    ...
}
```

**元组字典**。key 是模型名，value 是 `(输入单价, 输出单价)` 的元组（单位美元/百万 tokens）。

**为什么不维护在 Python 代码里？** 价格会变（provider 调价、新模型上线），CoreCoder 维护成本高。所以提供了**用户覆盖机制**——`~/.corecoder/pricing.json` 里自己写。

### L95-L109 _load_pricing

```python
def _load_pricing() -> dict:
    pricing = dict(_PRICING)                     # 复制内置表
    try:
        overrides = json.loads(PRICING_FILE.read_text(encoding="utf-8"))
        pricing.update({m: (float(r[0]), float(r[1])) for m, r in overrides.items()})
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError):
        pass
    return pricing
```

**设计意图**：内置表当 baseline，用户写 pricing.json 覆盖。覆盖的文件不存在、格式不对、缺字段——静默跳过，继续用内置表。`pricing.update(dict)` 会把用户表的同名 key 覆盖掉内置表的。

**列表推导式**：`{m: (float(r[0]), float(r[1])) for m, r in overrides.items()}` —— 用户 JSON 里的数字可能是字符串 `"0.27"`，`float()` 强制转。`r[0]` / `r[1]` 假设用户 JSON 里是 `{model_name: [input_price, output_price]}` 数组格式。

### L112-L124 estimate_cost_for_usage

```python
def estimate_cost_for_usage(model_usage: dict[str, tuple[int, int]]) -> float | None:
    pricing = _load_pricing()
    cost = 0.0
    for model, (prompt_tokens, completion_tokens) in model_usage.items():
        if not prompt_tokens and not completion_tokens:
            continue
        rates = pricing.get(model)
        if rates is None:
            return None                  # 某个模型没定价 → 整个估算返回 None
        input_rate, output_rate = rates
        cost += prompt_tokens * input_rate / 1_000_000 + completion_tokens * output_rate / 1_000_000
    return cost
```

**按模型分别计费然后累加**。因为 fallback 可能换模型，不同模型单价不同，必须分开算再累加。返回 `float | None`——如果某个调用用的模型没有价格表，返回 None 让上层决定（通常是不执行预算检查或抛异常）。

---

## _adapt_rejected_param（L127-L143）

### L127-L143

```python
def _adapt_rejected_param(params: dict, exc: BadRequestError) -> bool:
    message = str(exc).lower()
    if "'max_tokens'" in message and "max_tokens" in params:
        params["max_completion_tokens"] = params.pop("max_tokens")
        return True
    if "temperature" in message and "temperature" in params:
        params.pop("temperature")
        return True
    return False
```

**Provider 400 自适应**。部分新模型（GPT-5 系列、o-series）不接受老参数名：

| Provider 报的错 | 自动修复 |
|---|---|
| `'max_tokens' is not supported` | 把 `max_tokens` 改名成 `max_completion_tokens` |
| `temperature is not supported` | 直接删掉 temperature 参数 |

**返回值含义**：
- `True` — 改了参数，调用方应该 `continue` 重试
- `False` — 不认识被拒的参数，让异常继续 propagate

**为什么用引号 `'max_tokens'`**？因为 `max_completion_tokens` 里也包含 "max_tokens" 子串。加引号可以精确匹配——避免 `max_completion_tokens` 被错误触发改名成 `max_completion_completion_tokens`。

---

## LLM 类 init（L146-L167）

### L157-L162 核心属性

```python
        self.model = model
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.fallback_models = tuple(dict.fromkeys(m.strip() for m in fallback_models or () if m.strip()))
        self.on_fallback = on_fallback
        self.max_cost_usd = max_cost_usd
        self.extra = kwargs  # temperature, max_tokens, etc.
```

**`dict.fromkeys()` 去重保序**：

```python
# 用户输入 "gpt-4o, gpt-4o, deepseek-chat, gpt-4o"
# split + strip → ["gpt-4o", "gpt-4o", "deepseek-chat", "gpt-4o"]

# dict.fromkeys() 用 list 当 key 建 dict，自动去重 + 保序
dict.fromkeys(["gpt-4o", "gpt-4o", "deepseek-chat", "gpt-4o"])
# → {"gpt-4o": None, "deepseek-chat": None}

# dict.keys() 就是去重后保序的列表
tuple(dict.fromkeys(...))
# → ("gpt-4o", "deepseek-chat")
```

`fallback_models or ()` — 用户没传 fallback_models 时用空元组（空元组是 falsy，Python 的 `or` 短路语义）。

### L163-L167 计费用锁

```python
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self._usage_by_model: dict[str, list[int]] = {}
        self._usage_lock = threading.Lock()
        self._budget_lock = threading.RLock()
```

**Lock vs RLock 的区别**：

| | Lock | RLock |
|---|---|---|
| 同名 | 普通锁 | 可重入锁（ReentrantLock） |
| 特性 | 同一个线程获取后不能再次获取 | 同一个线程可以多次获取（N 次 acquire 需要 N 次 release） |
| 用途 | 只需要一次加锁的场景 | 同一线程内多层嵌套加锁（chat → _check_budget → estimated_cost 都要加锁，RLock 避免死锁） |

`_budget_lock` 用 RLock 是因为 `chat()` 调用 `_check_budget()`，`_check_budget()` 里又要读 `estimated_cost`，`estimated_cost` 也要加 usage 锁——多层嵌套下 RLock 不会死锁。

---

## estimated_cost property（L169-L183）

### L169-L183

```python
    @property
    def estimated_cost(self) -> float | None:
        usage = getattr(self, "_usage_by_model", None)
        if usage is not None:
            with self._usage_lock:
                model_usage = [(model, *counts) for model, counts in usage.items()]
                if not model_usage:
                    model_usage = [(self.model, self.total_prompt_tokens, self.total_completion_tokens)]
        else:
            model_usage = [(self.model, self.total_prompt_tokens, self.total_completion_tokens)]
        return estimate_cost_for_usage({model: (prompt_tokens, completion_tokens) for model, prompt_tokens, completion_tokens in model_usage})
```

**三个高级语法一起出现**：

| 语法 | 位置 | 含义 |
|---|---|---|
| `@property` | L169 | 方法当属性用 |
| `getattr(obj, attr, default)` | L172/L178 | 防御式读取属性，属性不存在返回 default |
| `*counts`（星号解包） | L175 | list/tuple 自动拆成多个参数传给 dict |

### L175 星号解包

```python
# _usage_by_model 的 shape: {"gpt-4o": [12000, 3500], "deepseek-chat": [8000, 1200]}
# model, *counts 把 [12000, 3500] 拆成 prompt_tokens=12000, completion_tokens=3500

# 等价于
for model, counts in usage.items():
    prompt_tokens, completion_tokens = counts  # list 解包
    (model, prompt_tokens, completion_tokens)
```

---

## _check_budget（L185-L200）

### L185-L200

```python
    def _check_budget(self):
        budget = getattr(self, "max_cost_usd", None)
        if budget is None:
            return
        cost = self.estimated_cost
        if cost is None:
            if self.total_prompt_tokens or self.total_completion_tokens:
                raise BudgetExceededError(f"Estimated-cost budget ${budget:.6f} cannot be checked because pricing is missing...")
            return
        if cost >= budget:
            raise BudgetExceededError(f"Estimated cost ${cost:.6f} has reached the budget ${budget:.6f}; no further model calls are allowed.")
```

**三种情况**：

| cost vs budget | 已产生 tokens | 行为 |
|---|---|---|
| cost < budget | — | 放行 |
| cost ≥ budget | — | raise BudgetExceededError（已超） |
| cost is None（模型没定价） | 有 tokens | raise BudgetExceededError（无法验证是否超，但已有消费→拒绝） |
| cost is None | 0 tokens | return（还没花钱，放行第一次调用） |

### f-string 的 `{:.6f}` 格式

```python
f"${cost:.6f}"
# cost = 0.123456789
# → "$0.123457"  保留 6 位小数（美元预算需要高精度）
```

---

## _is_transient_error（L202-L206）

### L202-L206

```python
    @staticmethod
    def _is_transient_error(exc: Exception) -> bool:
        if isinstance(exc, (RateLimitError, APITimeoutError, APIConnectionError)):
            return True
        return isinstance(exc, APIError) and (getattr(exc, "status_code", None) or 0) >= 500
```

**@staticmethod**（静态方法装饰器）：
- 不需要 `self` 参数
- 不访问实例属性
- 通过 `LLM._is_transient_error()` 直接调用

**判断 transient error（临时错误，可以重试）的规则**：

| 条件 | 含义 |
|---|---|
| 异常是 RateLimitError / APITimeoutError / APIConnectionError | SDK 已经帮我们判定了是临时问题 → 可以重试 |
| 异常是 APIError + status_code ≥ 500 | 服务端错误（500、502、503、504）→ 可能重试就好 |
| status_code 是 4xx | 客户端错误（参数错、鉴权错）→ 重试没用 |

**`or 0` 的防御式写法**：

```python
(getattr(exc, "status_code", None) or 0) >= 500
# getattr 返回 None 时，None or 0 → 0，0 >= 500 → False
# 避免 None >= 500 抛 TypeError
```

---

## _create_stream（L208-L218）

### L208-L218

```python
    def _create_stream(self, params: dict):
        while True:
            try:
                return self._call_with_retry(params)
            except BadRequestError as e:
                if _adapt_rejected_param(params, e):
                    continue
                if "stream_options" not in params:
                    raise
                params.pop("stream_options")
```

**创建一次 stream，自动适配 provider 参数**。三层 while-try-except：

1. 尝试创建 → 成功就 return
2. 400 BadRequest → `_adapt_rejected_param` 修参数 → 改了就 `continue` 重试
3. 如果还不行但 params 里有 `stream_options`（SDK 默认加的） → 删掉再试（有些旧 provider 不认这个参数）
4. 以上都不行 → raise BadRequestError

---

## chat() 入口（L220-L237）

### L220-L237

```python
    def chat(self, messages, tools=None, on_token=None, on_reasoning=None) -> LLMResponse:
        if getattr(self, "max_cost_usd", None) is None:
            return self._chat(messages, tools, on_token, on_reasoning)
        lock = getattr(self, "_budget_lock", None)
        if lock is None:
            lock = self._budget_lock = threading.RLock()
        with lock:
            self._check_budget()
            return self._chat(messages, tools, on_token, on_reasoning)
```

**有预算 vs 无预算的两条路径**：

```
chat() 被调用
    │
    ├── max_cost_usd 是 None（没配预算）
    │   └── 直接 return self._chat(...)  0 额外开销
    │
    └── max_cost_usd 有值
        └── RLock.acquire() → _check_budget() → _chat() → RLock.release()
```

**为什么 budget 检查和 _chat 要在同一个 lock 里**？因为 `_drain()` 执行完会更新 token 计数（L363-L369）。如果 budget 检查和实际请求不在同一个 lock 保护下，两个并行 sub-agent 可能同时检查 budget 都觉得还够，然后同时发起请求——预算就失效了。Lock 把"检查→请求→记账"三步变成**原子操作**。

---

## _chat() 主循环（L239-L296）

### L253 fallback 模型链

```python
models = (self.model, *(m for m in self.fallback_models if m != self.model))
```

**构造 fallback 模型链**：主模型排第一个，fallback_models 里和主模型重复的去掉。

```python
# self.model = "gpt-4o", fallback_models = ("gpt-4o", "deepseek-chat", "qwen3-plus")
# models = ("gpt-4o", "deepseek-chat", "qwen3-plus")  ← 去重 + 保序
```

### L255-L275 外层 for —— provider 层 fallback

```python
        for model_index, model in enumerate(models):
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
            except Exception as e:
                if model_index + 1 < len(models) and self._is_transient_error(e):
                    last_err = e
                    continue
                raise
```

**关键点**：fallback 只在"请求尚未开始流式"时才生效。如果 `stream = ...` 创建成功了但 `_drain()` 中途报错——那请求已经开始计费了，**不能 replay 到下一个模型**（会浪费用户已付费的输出）。所以 provider 层 fallback 只处理 `_create_stream` 阶段的错误。

### L277-L295 内层 for —— mid-stream 重试

```python
            for attempt in range(3):
                try:
                    return self._drain(stream, on_token, on_reasoning, model=model)
                except (RateLimitError, APITimeoutError, APIConnectionError) as e:
                    last_err = e
                except APIError as e:
                    status_code = getattr(e, "status_code", None)
                    if not status_code or status_code < 500:
                        raise
                    last_err = e
                if attempt < 2:
                    time.sleep(2**attempt)
                    stream = self._create_stream(params)
```

**流式中途报错的重试**：最多 3 次，指数退避 `2**attempt`（1 秒、2 秒、4 秒）。

| 异常类型 | 重试？ | 原因 |
|---|---|---|
| RateLimitError / APITimeoutError / APIConnectionError | ✅ 重试 | SDK 判定的临时问题 |
| APIError + status ≥ 500 | ✅ 重试 | 服务端临时故障 |
| APIError + status < 500 | ❌ raise | 客户端错误（参数错、鉴权错） |
| 超过 3 次 | ❌ raise | last_err 冒泡到外层 for → fallback 或最终 raise |

### L291-L292 语义注释

```python
                # Nothing has been executed yet, so re-issuing this same model's
                # request is safe. Create-time retries stay in _call_with_retry.
                if attempt < 2:
```

注释的关键：**_drain() 中途报错时，stream 还没 return 给调用者——意味着调用者还没开始用这个响应**。所以安全地 `_create_stream(params)` 重新创建一个新 stream 继续。这和 provider 层 fallback 的边界条件（"还没开始流式"）是一致的。

---

## _drain() 流式解析（L298-L379） — 整个 llm.py 最复杂的部分

### L298-L304 初始化累加器

```python
    def _drain(self, stream, on_token, on_reasoning, model: str | None = None) -> LLMResponse:
        content_parts: list[str] = []
        reasoning_parts: list[str] | None = None
        tc_map: dict[int, dict] = {}  # index -> {id, name, arguments_str}
        prompt_tok = 0
        completion_tok = 0
```

**tc_map 的设计**：流式 stream 里，一个 tool_call 被拆成多个 chunk——id 在 chunk 2，name 在 chunk 3，arguments 碎片分散在 chunk 4-11。用 `index`（stream 原始的 `tc_delta.index` 字段）当 key 分桶，同一个 tool_call 的所有碎片都塞进同一个 dict，等所有 chunk 读完后统一 `json.loads(raw["args"])`。

### L306-L314 主循环 + usage 提取

```python
        for chunk in stream:
            usage = getattr(chunk, "usage", None)
            if usage:
                prompt_tok = getattr(usage, "prompt_tokens", 0) or 0
                completion_tok = getattr(usage, "completion_tokens", 0) or 0
            if not getattr(chunk, "choices", None):
                continue
            delta = chunk.choices[0].delta
```

**usage 只出现在最后一个 chunk**（OpenAI SDK 规范）。`getattr` + `or 0` 防御 None 值。有些 provider 会发 null 字段，`prompt_tokens=None` 会导致 `None + int` 报错，`or 0` 强制转 0。

### L324-L331 thinking 模型 CoT 收集

```python
            reasoning_content = getattr(delta, "reasoning_content", None)
            if reasoning_content is not None:
                if reasoning_parts is None:
                    reasoning_parts = []
                reasoning_parts.append(reasoning_content)
            reasoning = reasoning_content or getattr(delta, "reasoning", None)
            if reasoning and on_reasoning:
                on_reasoning(reasoning)
```

**两种 CoT 协议**：
- `reasoning_content` — DeepSeek/Kimi 原生字段
- `reasoning` — OpenRouter 等聚合器标准化后的字段

`reasoning_content or getattr(delta, "reasoning", None)` — 优先 DeepSeek 原生，兜底 OpenRouter 格式。`or` 短路语义：左值 truthy 就不读右值。

### L334-L337 文本累积 + 回调

```python
            if getattr(delta, "content", None):
                content_parts.append(delta.content)
                if on_token:
                    on_token(delta.content)
```

**逐 chunk 触发回调**——REPL 里 `print(tok, end="", flush=True)` 就是这里触发的，实现流式逐字打印。

### L340-L351 tool_call 碎片拼接

```python
            if getattr(delta, "tool_calls", None):
                for tc_delta in delta.tool_calls:
                    idx = tc_delta.index
                    if idx not in tc_map:
                        tc_map[idx] = {"id": "", "name": "", "args": ""}
                    if tc_delta.id:
                        tc_map[idx]["id"] = tc_delta.id
                    if tc_delta.function:
                        if tc_delta.function.name:
                            tc_map[idx]["name"] = tc_delta.function.name
                        if tc_delta.function.arguments:
                            tc_map[idx]["args"] += tc_delta.function.arguments
```

**核心算法 — 按 index 分桶 + 追加拼接 arguments**：

```
stream chunks:
  chunk 1: tool_calls[0].index = 0
  chunk 2: tool_calls[0].id = "call_ABC"
  chunk 3: tool_calls[0].function.name = "bash"
  chunk 4: tool_calls[0].function.arguments = '{"command"'
  chunk 5: tool_calls[0].function.arguments = ':"ls -la'
  chunk 6: tool_calls[0].function.arguments = ' /tmp"}'
  chunk 7: tool_calls[1].index = 1           ← 第二个 tool_call 开始
  chunk 8: tool_calls[1].function.name = "read_file"
  chunk 9: tool_calls[1].function.arguments = '{"file_path"'
  ...

tc_map 最终:
  {
    0: {"id": "call_ABC", "name": "bash",      "args": '{"command":"ls -la /tmp"}'},
    1: {"id": "call_DEF", "name": "read_file", "args": '{"file_path":...}'}
  }
```

**关键细节**：`tc_map[idx]["args"] += tc_delta.function.arguments` —— **追加式拼接**（`+=`），不是覆盖（`=`）。因为 stream 把 arguments JSON 拆成了多个碎片，必须拼回去才能 `json.loads`。

### L354-L361 碎片全部读完后统一解析

```python
        parsed: list[ToolCall] = []
        for idx in sorted(tc_map):
            raw = tc_map[idx]
            try:
                args = json.loads(raw["args"])
            except (json.JSONDecodeError, KeyError):
                args = {}
            parsed.append(ToolCall(id=raw["id"], name=raw["name"], arguments=args))
```

**为什么统一解析而不是边拼边解析**？因为 arguments JSON 是跨 chunk 拆分的——在 chunk 4 时 JSON 还不完整（`'{"command"'`），`json.loads` 会抛错。只有等所有 chunk 都读完，`args` 才是完整 JSON 字符串。

`sorted(tc_map)` —— 按 tool_call index 排序，保序。

**defensive try-except**：如果某个 tool_call 的 args 碎片丢失导致 JSON 不合法，`json.loads` 抛 JSONDecodeError → 用 `{}` 兜底。这让 Agent 不至于因为一个 tool_call 参数不合法而崩掉——ToolCall(arguments={}) 传到 `inspect.signature().bind()` 会返回明确的"缺参数"错误，Agent 自愈。

### L363-L369 token 计数（线程安全）

```python
        with self._usage_lock:
            self.total_prompt_tokens += prompt_tok
            self.total_completion_tokens += completion_tok
            if hasattr(self, "_usage_by_model"):
                usage = self._usage_by_model.setdefault(model or self.model, [0, 0])
                usage[0] += prompt_tok
                usage[1] += completion_tok
```

**Lock 保护**：多个并行 sub-agent 的 `_drain()` 可能同时写计数——Lock 保证计数准确。

**setdefault**（L367）：

```python
self._usage_by_model.setdefault(model or self.model, [0, 0])
# 如果 model key 不存在 → 创建 {model: [0, 0]} 并返回 [0, 0]
# 如果已存在 → 返回已有的 list（不创建新的）
# 然后直接 usage[0] += prompt_tok 就行
```

`hasattr(self, "_usage_by_model")` —— LiteLLM 子类构造函数跳过了 `LLM.__init__`，没有这个属性 → 检查后再访问避免 AttributeError。

### L371-L379 构造 LLMResponse 并返回

```python
        return LLMResponse(
            content="".join(content_parts),
            tool_calls=parsed,
            prompt_tokens=prompt_tok,
            completion_tokens=completion_tok,
            reasoning_content=(
                "".join(reasoning_parts) if reasoning_parts is not None else None
            ),
        )
```

**三元表达式嵌套** — `reasoning_content=("".join(reasoning_parts) if reasoning_parts is not None else None)`：

```python
# reasoning_parts 可能是 None（没有 thinking model）或 list[str]（空列表或有内容）
# None → reasoning_content=None
# []（空列表）→ "".join([]) → "" （空字符串也算有值）
# ["thinking...", " more..."] → "thinking... more..."
```

---

## _call_with_retry（L381-L398）

### L381-L398

```python
    def _call_with_retry(self, params: dict, max_retries: int = 3):
        for attempt in range(max_retries):
            try:
                self._check_budget()
                return self.client.chat.completions.create(**params)
            except (RateLimitError, APITimeoutError, APIConnectionError):
                if attempt == max_retries - 1:
                    raise
                wait = 2 ** attempt
                time.sleep(wait)
            except APIError as e:
                status_code = getattr(e, "status_code", None)
                if status_code and status_code >= 500 and attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
                else:
                    raise
```

**指数退避**：`wait = 2 ** attempt` → attempt=0 等 1 秒，attempt=1 等 2 秒，attempt=2 等 4 秒。比固定间隔好——给服务端越来越长的恢复时间。

**两层重试对比**：

| 层级 | 位置 | 触发时机 | 重试次数 |
|---|---|---|---|
| 创建时重试 | `_call_with_retry` | `client.chat.completions.create()` 调用阶段 | 3 次 |
| 流式中重试 | `_chat` 内层 for | `_drain()` 中途报错 | 3 次 |
| Provider fallback | `_chat` 外层 for | 创建时重试耗尽仍失败 | N 个 fallback 模型 |

---

## LiteLLM 子类（L401-L464）

### L401-L412 类定义

```python
class LiteLLM(LLM):
    """LLM backend via LiteLLM, supporting 100+ providers.
    Use this when your target provider is NOT OpenAI-compatible
    (AWS Bedrock, Google Vertex, Cohere, etc.)"""
```

**继承 LLM 基类**。只重写了 `__init__`、`_is_transient_error`、`_call_with_retry` 三个方法——`chat()`、`_chat()`、`_drain()`、预算检查、tool_call 解析全部复用基类。这就是继承的威力——只换 provider 适配层，上层 90% 的逻辑不动。

### L424-L436 __init__ 跳过重写

```python
        # skip LLM.__init__ which creates an OpenAI client
        self.model = model
        ...
        self._budget_lock = threading.RLock()
```

显式跳过父类 `__init__`（不调 `super().__init__()`），手动复制所有实例属性。因为 LiteLLM 不需要 OpenAI client 对象——它自己有一套 client。

### L446-L464 _call_with_retry 重写

```python
    def _call_with_retry(self, params: dict, max_retries: int = 3):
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
```

**三个关键点**：
- `import litellm` — 延迟 import，没配 `CORECODER_PROVIDER=litellm` 时 litellm 不需要装
- `drop_params=True` — 让 LiteLLM 自动删除目标 provider 不支持的参数
- `litellm.completion(**params)` — LiteLLM 的统一入口，model 字符串决定路由到哪个 provider

---

## 整体执行流程时序图

```
Agent.chat() → llm.chat(messages, tools)
    │
    └── LLM.chat() [L220]
            │
            ├── _check_budget() [L185]          ← 预算检查
            │
            └── LLM._chat() [L239]
                    │
                    ├── models = (主模型, *fallbacks 去重)
                    │
                    └── for model in models [L255]     ← Provider 层 fallback
                            │
                            ├── _create_stream(params) [L208]
                            │     └── while True:
                            │         _call_with_retry(params) [L381]
                            │           ├── 3 次指数退避
                            │           └── 400 BadRequest → _adapt_rejected_param → 改参数 → continue
                            │
                            └── for attempt in range(3) [L279]  ← Mid-stream 重试
                                    │
                                    └── _drain(stream, ...) [L298]
                                            │
                                            ├── for chunk in stream:
                                            │     ├── usage 提取（只在最后一个 chunk）
                                            │     ├── reasoning_content 累积（think 模型）
                                            │     ├── content 累积 + on_token 回调
                                            │     └── tool_calls 碎片按 index 分桶
                                            │           tc_map[idx]["args"] += 碎片
                                            │
                                            ├── json.loads(tc_map[idx]["args"]) 统一解析
                                            ├── self._usage_lock → 累加 token 计数
                                            └── return LLMResponse(content, tool_calls, tokens, reasoning)
```

---

## 关键设计决策总结

| # | 决策 | 源码位置 | 为什么这么做 |
|---|---|---|---|
| 1 | tc_map 按 index 分桶 + args 追加式拼接 | L342-L351 | 流式把一个 tool_call 的 JSON arguments 拆成多个碎片，必须拼回去才能 json.loads |
| 2 | reasoning_content 单独收集但不混入 content | L324-L331 | think 模型的 CoT 要单独显示，不能污染 tool_call 轮次的 content |
| 3 | Provider 400 自适应（max_tokens → max_completion_tokens） | L127-L143 | 新模型（GPT-5 系列）不接受老参数名，自动修复让代码不用版本判断 |
| 4 | RLock 保护预算检查 + 请求 + 记账 | L167/L235 | 多层嵌套加锁（chat → _check_budget → estimated_cost），RLock 避免死锁 |
| 5 | fallback 只在 create 阶段生效 | L272-275 | mid-stream 已开始计费的输出不能 replay 到其他模型 |
| 6 | usage 计数用两个维度（total + by_model） | L163-L165 | fallback 可能换模型，不同单价分开算才能准确计费 |
| 7 | _usage_by_model.setdefault(model, [0, 0]) | L367 | dict.setdefault 一次调用完成"存在就取，不存在就创建" |
| 8 | 价格表硬编码 + 用户 pricing.json 覆盖 | L99-L109 | 价格会变，CoreCoder 维护成本高；用户自己写 json 零成本更新 |

---

## 语法小抄

| 语法 | 出现位置 | 含义 |
|---|---|---|
| `@dataclass` | L25/L32 | 自动生成 __init__/__repr__/__eq__ 的装饰器 |
| `field(default_factory=list)` | L35 | 可变默认值的 dataclass 正确写法（每次创建新实例） |
| `@property` | L40/L169 | 方法当属性访问，不需要加括号 |
| `@staticmethod` | L202/L438 | 不需要 self 参数的静态方法 |
| `str \| None` | L151/L38 等 | Python 3.10+ 联合类型（等价 Optional[str]） |
| `getattr(obj, attr, None)` | L172/L309/L316 | 防御式读取，属性不存在返回默认值 |
| `params.pop("max_tokens")` | L138 | dict.pop() 同时返回被删值和从 dict 移除 |
| `dict.fromkeys()` | L159/L428 | 去重 + 保序 |
| `*counts` 星号解包 | L175 | list 自动拆成多个参数传给 tuple/dict |
| `setdefault(key, default)` | L367 | key 不存在就创建 default 并返回，存在就返回已有值 |
| `2 ** attempt` | L293/L396 | 指数退避：2^0=1s, 2^1=2s, 2^2=4s |
| `"".join(generator)` | L113/L372/L376 | 高效字符串拼接（比 += 快且可处理生成器） |
| `self.extra = kwargs` | L162 | **kwargs 捕获所有额外关键字参数 |
| `**self.extra` | L260 | **dict 展开成关键字参数传给函数 |
| `try-except (E1, E2)` | L357/L282 | 捕获多种异常类型，圆括号 tuple 包裹 |
