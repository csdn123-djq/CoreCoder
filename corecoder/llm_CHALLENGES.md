# llm.py 五大难题详解

**源文件**：`corecoder/llm.py` · 464 行
**定位**：Engine 核心代码的 36%，是 CoreCoder 里最"脏"的一层——因为这里要直面真实世界中 API 协议的混乱、provider 的不一致、流式的碎片化、网络的不稳定

---

## 难题总览

| # | 难题 | 源码范围 | 本质是什么问题 |
|---|---|---|---|
| 1 | Stream 把 tool_call 的 JSON 拆成碎片 | L298-L379 `_drain()` | 协议层面：流式传输把一个完整的 tool_call 切碎了 |
| 2 | Provider 400 自适应 | L127-L143 `_adapt_rejected_param` | 生态层面：不同提供商对参数的态度不一样 |
| 3 | 三级重试 | L208-L296 `_create_stream` + `_chat` | 工程层面：网络不稳定 + 计费已发生不能 replay |
| 4 | 预算控制 + RLock 并发安全 | L220-L237 `chat()` 入口 | 安全层面：并发子代理共用一个 LLM，预算不能超也不能死锁 |
| 5 | Think 模型的 reasoning_content | L324-L331 | 协议层面：CoT 是额外通道，纯答案和 tool_call 轮次处理方式不同 |
| 附 | 定价表 + 用户覆盖 | L64-L109 | 维护层面：价格会变、新模型会出、私有模型要定价 |

---

## 难题 1：Stream 把 tool_call 的 JSON 拆成碎片

### 背景

OpenAI function calling 协议里，一个 tool_call 的完整参数是一个 JSON 字符串：

```json
{"tool_calls": [{"id": "call_001", "function": {"name": "edit_file", "arguments": "{\"file_path\":\"a.py\",\"old_string\":\"x\"}"}}]}
```

这个 JSON 里 `arguments` 字段的值**本身也是一个 JSON 字符串**（协议要求），整个 tool_call 的结构是**嵌套 JSON**。

流式传输时，这个嵌套 JSON 被切成了十几个 chunk——每个 chunk 只带其中一小部分。chunk 和 chunk 之间可能间隔几十毫秒，来自不同的 TCP 包，到达顺序可能抖动。

### 动机

如果不处理好碎片化，`_drain()` 就会崩溃或返回垃圾：
- 直接对单个 chunk 做 `json.loads` → JSON 不完整 → 抛 JSONDecodeError
- 丢弃碎片 → tool_call 丢失 → Agent 循环里 messages 历史不完整 → 下一轮 API 调用被 400 拒绝
- 顺序搞错 → arguments 拼出来的 JSON 结构错误 → Agent 把错误参数传给工具执行

### 做法

分三层：分桶收集 → 追加式拼接 → 统一解析 + 兜底

**第一层：分桶收集（L342-L344）**

```python
tc_map: dict[int, dict] = {}  # index -> {"id": "", "name": "", "args": ""}

for tc_delta in delta.tool_calls:
    idx = tc_delta.index          # 每个 chunk 里的 tc_delta.index 表示"这是第几个 tool_call"
    if idx not in tc_map:         # 第一次见到这个 index → 创建空桶
        tc_map[idx] = {"id": "", "name": "", "args": ""}
```

为什么用 `index` 分桶而不是用 `id`？因为 `id` 可能在某个 chunk 里还没到（流式顺序抖动），但 `index` 是协议保证的：同一个 tool_call 的所有碎片都会带相同的 index。

**第二层：追加式拼接（L345-L351）**

```python
    if tc_delta.id:
        tc_map[idx]["id"] = tc_delta.id          # id 只赋值一次
    if tc_delta.function:
        if tc_delta.function.name:
            tc_map[idx]["name"] = tc_delta.name   # name 只赋值一次
        if tc_delta.function.arguments:
            tc_map[idx]["args"] += tc_delta.function.arguments  # ← 关键：+= 追加！
```

`id` 和 `name` 在一个 tool_call 里只会出现一次（流式里它们是完整的字符串，不会被拆），所以用 `=` 覆盖就行。但 `arguments` 是长 JSON 字符串，会被拆成 3-10 个碎片，必须用 `+=` 拼回去。

刚才真实跑的：
```
chunk 0: args = '{"command"'
chunk 1: args = '{"command":"ls -la'
chunk 2: args = '{"command":"ls -la /tmp"}'  ← 完整 JSON
```

**第三层：统一解析 + 兜底（L354-L361）**

```python
parsed: list[ToolCall] = []
for idx in sorted(tc_map):
    raw = tc_map[idx]
    try:
        args = json.loads(raw["args"])       # 拼完了才 parse
    except (json.JSONDecodeError, KeyError):
        args = {}                            # 兜底：给空 dict
    parsed.append(ToolCall(id=raw["id"], name=raw["name"], arguments=args))
```

为什么统一在 stream 结束后 parse？因为在 stream 中间 parse 时 JSON 还不完整。

兜底 `args = {}` 的效果：空 dict 传给 `_exec_tool` 时，`inspect.signature().bind(**{})` 会返回明确的"缺参数"错误 → Agent 自愈。不会崩整个 Agent 循环。

### 效果

| 指标 | 数值 |
|---|---|
| 处理逻辑代码量 | ~20 行（L340-L361） |
| 对不完整 args 的容错 | fallback args={} → Agent 自愈 |
| 真实 stream 碎片场景下 | 100% 能完整拼接（只要 stream 正常结束） |
| 流式中途断开怎么办 | 那是 `_chat` 层的事（mid-stream retry），`_drain` 只管消费已收到的 chunk |

---

## 难题 2：Provider 400 自适应

### 背景

LLM provider 的参数命名不统一。最糟糕的是**新老模型差异**：

| 参数 | GPT-4o / DeepSeek / Kimi | GPT-5 / o-series |
|---|---|---|
| `max_tokens` | ✅ 接受 | ❌ 400 拒绝（只认 `max_completion_tokens`） |
| `temperature: 0.0` | ✅ 接受 | ❌ 400 拒绝（不支持可调节 temperature） |
| `temperature: 0.7` | ✅ 接受 | ❌ 400 拒绝 |

用户用 `CORECODER_MODEL=gpt-5.5` 启动，CoreCoder 发了 `max_tokens=4096, temperature=0.0`，Provider 直接 400：
```
Unsupported parameter: 'max_tokens'
```

如果不处理，这就是一个"换个模型就完全不能用"的问题。

### 动机

CoreCoder 的定位是"写一次、能跑在任何 OpenAI 兼容端点上"。如果让用户手动调 env（`CORECODER_MODEL=gpt-5.5` 时还要手动删掉 `max_tokens` 或改名），体验极差。

### 做法

[llm.py L127-L143](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/llm.py#L127-L143) 的 `_adapt_rejected_param`：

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

**三步走**：
1. 从 400 错误消息里 grep 出被拒的参数名（用单引号 `'max_tokens'` 精确匹配，避免 `max_completion_tokens` 里的子串）
2. 自动改名或删除参数
3. 返回 True 表示"我改了，再试一次"

**调用链**：`_create_stream` 的 `while True` 循环（L210-L218）：
```python
while True:
    try:
        return self._call_with_retry(params)
    except BadRequestError as e:
        if _adapt_rejected_param(params, e):
            continue        # 改了参数 → 再试
        if "stream_options" not in params:
            raise           # 也没 stream_options → 真不知道怎么修
        params.pop("stream_options")   # 最后一招：删掉 SDK 默认加的 stream_options
```

### 效果

刚才真实跑的：
```
场景 1: gpt-5.5 拒绝 max_tokens
  原 params: {'model': 'gpt-5.5', 'max_tokens': 4096, 'temperature': 0.0}
  → 改了 → {'model': 'gpt-5.5', 'temperature': 0.0, 'max_completion_tokens': 4096}

场景 2: gpt-5.5 拒绝 temperature  
  原 params: {'model': 'gpt-5.5', 'temperature': 0.7}
  → 改了 → {'model': 'gpt-5.5'}  ← temperature 被删
```

| 指标 | 数值 |
|---|---|
| 自适应代码量 | 17 行（函数本身）+ 10 行（_create_stream while 循环） |
| 覆盖的参数 | 2 个：`max_tokens` → `max_completion_tokens`、`temperature` 删除 |
| 改不了了怎么办 | 删掉 `stream_options` 再试一次（有些旧 provider 不认这个） |
| 还不行 | raise BadRequestError 冒泡 → 上层 fallback |

**局限性**：只覆盖了 CoreCoder 实际遇到过的两个 400 场景。如果新模型有新参数名差异，需要用户在 `_adapt_rejected_param` 里加判断。但改动点很小（加一个 if 就行）。

---

## 难题 3：三级重试 + fallback

### 背景

LLM API 调用的失败点分三类：

| 位置 | 失败类型 | 例子 |
|---|---|---|
| **创建请求时** | 网络连接失败、DNS 解析失败 | `APIConnectionError`、`APITimeoutError` |
| **创建请求时** | Provider 限流 | `RateLimitError`（429） |
| **流式中途** | 流已开始输出但中途断了 | `APIConnectionError`、`APITimeoutError`、5xx |

重试策略**不能一刀切**——不同位置的失败，是否能重试、能 fallback 到其他模型，都不一样。

### 动机

如果重试策略错了，会出现：
- **无限重试**：同一个 BadRequestError（参数错了）重试 100 次 → 浪费时间 + 浪费用户的 API 额度
- **不该 fallback 时 fallback**：流已经开始输出了 2 秒才断 → fallback 到另一个模型 → 从头生成 → 用户看到"旧模型 2 秒 + 新模型完整回答" = 重复 + 双重计费
- **应该 fallback 时没 fallback**：主模型 API 挂了 → 重试 3 次也不行 → 用户等半天得到错误

### 做法

三级重试 + 一级 fallback，严格按分层边界执行：

```
_chat() 主循环
  │
  ├── 外层 for model in models (fallback 层)
  │     └── _create_stream(params) —— 创建时
  │           ├── while True:
  │           │     _call_with_retry(params, max_retries=3)  ← 第一级：连接级 3 次
  │           │           │
  │           │           ├── RateLimit / Timeout / ConnectionError → 重试
  │           │           ├── 5xx → 重试
  │           │           └── BadRequest → 400 自适应 → continue 或 raise
  │           │
  │           ├── 成功 → return stream
  │           └── 失败且是 transient error + 还有 fallback → continue 外层 for
  │
  └── 内层 for attempt in range(3) —— 流式中途
        └── _drain(stream, ...)
              │
              ├── RateLimit / Timeout / ConnectionError → retry 同模型
              ├── 5xx → retry 同模型
              ├── 4xx → raise（重试没用，客户端错误）
              └── 还能 retry? sleep(2**attempt) → 重新 _create_stream 同一个模型
```

**关键边界条件**：

| 边界 | 做法 | 为什么 |
|---|---|---|
| 创建时失败 + transient + 有 fallback | fallback 到下一个模型 | stream 还没创建，安全重开 |
| 创建时失败 + transient + 无 fallback | raise last_err | 没人可切，让上层处理 |
| 创建时失败 + 非 transient | raise last_err | 4xx 重试没用 |
| **流式中途失败** | 只 retry 同一个模型，**不 fallback** | 流已经开始输出了，切模型会 replay 已显示内容 |

### 效果

刚才真实跑的场景分析：

```
场景 A（创建时超时）：
  _call_with_retry 3 次都 APIConnectionError
  → _create_stream raise
  → _chat 外层 for: model_index=0, 还有 fallback=True, transient=True
  → continue → 切到 model_index=1（deepseek-chat）
  → ✅ 用户几乎感觉不到

场景 B（流式中途 timeout）：
  stream 已创建 → 流式输出了 2 秒 → 第 11 chunk timeout
  → _drain raise APITimeoutError
  → _chat 内层 for: attempt=0, sleep(1), _create_stream 同一个模型
  → attempt=1, sleep(2), 重试
  → attempt=2, sleep(4), 最后一次
  → 还是失败 → raise 到外层 for
  → 外层 for 看到 mid-stream 失败也可能 fallback？不，只看 transient + 还有 fallback
  → 但注意 _create_stream 会被同一个 params 调用（model 没变）
  → 如果 create 成功但 drain 还是断 → 下一轮 attempt 继续
  → ✅ 用户看到的是：2 秒输出 → 短暂等待 → 继续输出（或报错）
```

| 指标 | 数值 |
|---|---|
| 第一级（创建时）重试次数 | 3 次，指数退避 |
| 第二级（流式中途）重试次数 | 3 次，指数退避 |
| fallback 触发条件 | 只有创建时失败 + transient + 有下一个模型 |
| 不 replay 已流式输出 | 是（反直觉但正确的设计决策） |

---

## 难题 4：预算控制 + RLock 并发安全

### 背景

CoreCoder 支持子代理：`AgentTool` 启动的子代理会**复用父代理的同一个 LLM 实例**（不是新建）。多个子代理并行时，可能同时做：

```
Thread A (子代理 1):  chat() → _check_budget() → _chat() → 记账
Thread B (子代理 2):  chat() → _check_budget() → _chat() → 记账
```

如果不加锁：
- Thread A 和 B 同时检查预算 → 都觉得还够 → 同时发起请求 → 同时花钱 → 预算可能被双双突破

### 动机

预算检查 + 发请求 + 记账 三步必须是**原子操作**——要么三步都成功，要么三步都不开始。在多线程环境下，必须用锁保护这个临界区。

但锁还要处理一个额外复杂性：`estimated_cost` property 里也要加锁（要读 `_usage_by_model`）。如果用普通 `Lock`，`chat() → _check_budget() → estimated_cost()` 三层嵌套加锁会**死锁**（同一个线程第二次 `Lock.acquire()` 会卡住）。

### 做法

**第一步：RLock 选对**

```python
self._budget_lock = threading.RLock()
# RLock: 可重入锁，同一线程可以 acquire N 次，需要 N 次 release
# Lock: 普通锁，同一线程 acquire 两次会死锁
```

**第二步：预算检查 + 请求 + 记账 三步包在同一个 lock 里**

[llm.py L228-L237](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/llm.py#L228-L237)：

```python
def chat(self, messages, tools=None, on_token=None, on_reasoning=None):
    if getattr(self, "max_cost_usd", None) is None:
        return self._chat(...)     # 没配预算 → 0 额外开销，直接跑
    
    lock = getattr(self, "_budget_lock", None)
    if lock is None:
        lock = self._budget_lock = threading.RLock()   # 懒初始化
    
    with lock:                     # 加锁
        self._check_budget()       # Step 1: 检查（内部又要加 usage_lock —— RLock 允许嵌套）
        return self._chat(...)     # Step 2+3: 发请求 + drain 里记账
```

**第三步：_drain 里记账也加锁**

[llm.py L363-L369](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/llm.py#L363-L369)：

```python
with self._usage_lock:
    self.total_prompt_tokens += prompt_tok
    self.total_completion_tokens += completion_tok
    ...
```

**为什么用 RLock 而不是 Lock**：

```
执行链（有预算 + 子代理并发）:

Thread A:  chat()
  RLock.acquire()    ← 第 1 层拿 _budget_lock
    _check_budget()
      estimated_cost()
        usage = _usage_by_model  ← 读 _usage_by_model
        （这里用的是 _usage_lock，不是 _budget_lock → 用 Lock 也没事）
    _chat() → _drain()
      RLock 不用于 usage_lock...  ← usage_lock 和 budget_lock 是两个独立的锁

但如果有人以后想把 usage_lock 也换成 budget_lock（代码改动）:
  Lock.acquire()     ← 第 1 层拿
    Lock.acquire()   ← 第 2 层，同线程 → 死锁！

  RLock.acquire()    ← 第 1 层
    RLock.acquire()  ← 第 2 层，同线程 → OK（计数 +1，release 时 -1）
```

### 效果

| 场景 | 行为 |
|---|---|
| 没配预算 | `chat()` 直接调 `_chat()`，0 锁开销 |
| 配了预算，单线程 | 正常走 RLock 包裹的三步 |
| 配了预算，多线程子代理并发 | 三个线程排着队进入 budget_lock → 各自 check → 各自发请求 → 各自记账 |
| 预算刚好差一点 | 先进入的线程 check 后还够 → 发起请求；后进入的线程 check 时已经超了 → `BudgetExceededError` |
| 三层嵌套加锁（budget → check → cost） | RLock 允许，Lock 会死锁 |

---

## 难题 5：Think 模型的 reasoning_content

### 背景

深度思考模型（deepseek-reasoner、kimi-k3）在流式输出时返回**两种 delta**：

```python
# chunk 1（CoT 思考链）
delta.reasoning_content = "让我想想...先看看有几个文件..."
delta.content = None
delta.tool_calls = None

# chunk 2（还是 CoT）
delta.reasoning_content = "然后用 edit_file 改它"
delta.content = None
delta.tool_calls = None

# chunk 3（最终答案）
delta.content = "好的，我来帮你改"
delta.reasoning_content = None
delta.tool_calls = None

# chunk 4（tool_call）
delta.content = ""
delta.tool_calls = [{"index": 0, "id": "call_1", ...}]
delta.reasoning_content = None
```

CoT（Chain-of-Thought）是模型的思考过程，不是最终答案。

### 动机

**两个问题必须区分**：

| 场景 | 如果混进 content | 如果单独收集 |
|---|---|---|
| **纯答案轮次**（LLM 给最终回答，无 tool_calls） | CoT 文本被塞进 assistant.content → 污染 messages 历史 → 下一轮 LLM 困惑 | CoT 只在 UI 上 dim 显示，content 还是最终答案 → 历史干净 ✅ |
| **tool_call 轮次** | content 本来就是空的（tool_call 轮次 LLM 通常不给纯文本）→ 但如果协议要求 reasoning_content 必须带回下一次请求，混了就搞不清了 | reasoning_content 单独存 → message property 里 tool_call 轮次自动带回 ✅ |

**协议层面的硬约束**：deepseek-reasoner 和 kimi-k3 协议要求——**tool_call 轮次的 reasoning_content 必须在下一次 API 请求里带回**，否则模型会困惑自己上一轮怎么想的。

### 做法

**reasoning_content 单独收集 + 单独显示 + 条件性带回**：

```python
# L324-L331: 单独收集
reasoning_content = getattr(delta, "reasoning_content", None)
if reasoning_content is not None:
    if reasoning_parts is None:
        reasoning_parts = []
    reasoning_parts.append(reasoning_content)

# 兼容两种协议
reasoning = reasoning_content or getattr(delta, "reasoning", None)
if reasoning and on_reasoning:
    on_reasoning(reasoning)    # UI 层 dim 显示给用户

# L371-L378: 最终入 LLMResponse
LLMResponse(
    content="".join(content_parts),
    reasoning_content=(
        "".join(reasoning_parts) if reasoning_parts is not None else None
    ),
)

# L44-L57: message property 里条件性带回
if self.tool_calls:
    ...  # 加 tool_calls 字段
    if self.reasoning_content is not None:
        msg["reasoning_content"] = self.reasoning_content  # ← 只在 tool_call 轮次加
```

**纯答案轮次 vs tool_call 轮次的不同处理**：

|  | 纯答案轮次（tool_calls 为空） | tool_call 轮次（tool_calls 非空） |
|---|---|---|
| reasoning_content 收集 | ✅ 收集 | ✅ 收集 |
| on_reasoning 显示给用户 | ✅ dim 显示 | ✅ dim 显示 |
| reasoning_content 进 LLMResponse | ✅ 存 | ✅ 存 |
| reasoning_content 进 message property | ❌ 不加（不污染历史） | ✅ 加上（协议要求） |

### 效果

| 指标 | 数值 |
|---|---|
| 支持的协议 | DeepSeek 原生 `reasoning_content` + OpenRouter 标准 `reasoning` |
| 对纯答案轮次的影响 | reasoning_content 只显示、不进 messages 历史 → 干净 |
| 对 tool_call 轮次的影响 | reasoning_content 自动带出下一次请求 → 模型连贯 |
| 不支持 think 模型时 | reasoning_parts 始终为 None → 零开销 |

---

## 附加：定价表 + 用户 pricing.json 覆盖

### 背景

`estimate_cost_for_usage` 要根据模型计算美元费用。但模型单价会变：
- Provider 调价（deepseek-chat 从 $0.14 涨到 $0.27）
- 新模型上线（o4-mini 刚出来，CoreCoder 还没发新版本）
- 用户可能部署自己的私有模型（Ollama、vLLM）

### 动机

如果价格表写死在代码里，每次 Provider 调价都要等 CoreCoder 发新版本。用户自己部署的私有模型根本没法定价。

### 做法

三层叠加：

```
PRICING_FILE = Path.home() / ".corecoder" / "pricing.json"

def _load_pricing() -> dict:
    pricing = dict(_PRICING)           # 复制内置表（不修改原始）
    try:
        overrides = json.loads(PRICING_FILE.read_text())
        pricing.update(overrides)       # dict.update：同名 key 覆盖
    except (OSError, ValueError, ...):
        pass                            # 文件不存在/格式错 → 跳过
    return pricing
```

**内置表 → 用户覆盖 的 dict.update 语义**：
- dict.update 对**已存在的 key**：后者覆盖前者
- dict.update 对**新 key**：追加到 dict 里

```python
# 内置表
_PRICING = {"deepseek-chat": (0.27, 1.10), "gpt-4o": (2.50, 10.00)}

# 用户 pricing.json
{"deepseek-chat": (0.30, 1.20), "my-ollama": (0.10, 0.50)}

# 最终 pricing
pricing = {"deepseek-chat": (0.30, 1.20),  # 被用户覆盖
           "gpt-4o": (2.50, 10.00),        # 保留内置
           "my-ollama": (0.10, 0.50)}      # 新增的私有模型
```

### 效果

刚才真实跑的：
```
内置表: 21 个模型
  deepseek-chat: input=$0.27/M  output=$1.10/M
  gpt-5.5:       input=$5.00/M  output=$30.00/M

加载后: 21 个模型（用户没写 pricing.json → 纯内置）
如果写了 → 同名 key 覆盖 + 新增 key 追加
```

| 指标 | 数值 |
|---|---|
| 内置维护成本 | 一次 Release 更新一批模型价格 |
| 用户更新成本 | 写 ~/.corecoder/pricing.json，零代码改动 |
| 容错 | 文件不存在/格式错 → 静默跳过继续用内置 |
| 计价精度 | 分模型分维度（input/output 分别乘单价） |

---

## 六个难题的共同设计原则

所有难题的解法都遵循同一种模式：**遇到边界条件不崩溃，而是返回明确的错误文本让 Agent 循环自愈**。

| 难题 | 崩溃场景 | 自愈方式 |
|---|---|---|
| 碎片拼接 | args JSON 不完整 → JSONDecodeError | catch → args={} → Agent 调 _exec_tool 报"缺参数" |
| 400 自适应 | 参数名不对 → BadRequestError | grep 错误消息 → 改名/删除 → continue 重试 |
| 重试 | 3 次还是超时 | raise last_err → 外层 fallback 或最终报错 |
| 预算 | 预算耗尽 → BudgetExceededError | Agent 捕获 → return "(reached budget limit)" |
| reasoning_content | 混进 content → 历史污染 | 单独存 + 只在 tool_call 轮次带回 |
| 定价表 | 没定价 → estimate_cost_for_usage 返回 None | 预算检查里特殊处理（有消费但算不出价 → 拒绝） |
