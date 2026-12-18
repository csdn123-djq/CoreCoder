# CoreCoder 全库深度分析 + 学习路径

> 源码版本：CoreCoder v0.41.0（4,897 行物理代码，28 个 Python 文件）
> 本文面向想**从源码彻底搞懂 AI Coding Agent 工作原理**的读者。读完它，你不仅能跑起来 CoreCoder，还能 fork 并写出自己的 agent。

---

## 目录

- [一、它是什么](#一它是什么)
- [二、架构全景图](#二架构全景图)
- [三、模块深度剖析](#三模块深度剖析)
  - [3.1 Agent 循环（心脏）](#31-agent-循环心脏)
  - [3.2 LLM 层（最脏的工程）](#32-llm-层最脏的工程)
  - [3.3 Context 三层压缩](#33-context-三层压缩)
  - [3.4 工具系统](#34-工具系统)
  - [3.5 会话持久化](#35-会话持久化)
  - [3.6 扩展机制：三层闸门](#36-扩展机制三层闸门)
  - [3.7 MCP 桥接](#37-mcp-桥接)
  - [3.8 Checkpoints（/undo）](#38-checkpointsundo)
  - [3.9 CLI 启动流程](#39-cli-启动流程)
- [四、设计哲学](#四设计哲学)
- [五、学习路径](#五学习路径)
  - [阶段一：不熟 → 跑起来](#阶段一不熟--跑起来)
  - [阶段二：学习](#阶段二学习)
  - [阶段三：掌握](#阶段三掌握)
  - [阶段四：精通](#阶段四精通)
- [六、快速索引表](#六快速索引表)
- [七、配套材料](#七配套材料)

---

## 一、它是什么

**CoreCoder = coding agent 界的 nanoGPT。**

这不是一个产品，而是一份**可运行、可断调、可改写**的最小 AI 编码代理教学样本。它的定位和 nanoGPT 一样：**让你在一个下午内完整读懂核心引擎，然后 fork 出自己的版本**。

| 维度 | 数据 |
|---|---|
| 包总大小 | 28 个 Python 文件，**4,897 行物理代码** |
| Engine 核心（loop + LLM + context + 权限） | **~1,294 行** |
| 8 个内置工具 | **~946 行** |
| 作者定位 | *understand one, then fork your own* |

依赖极薄：`openai` SDK（任何 OpenAI 兼容端点）、`rich`（终端 UI 颜色）、`prompt_toolkit`（多行输入）、`python-dotenv`（.env 加载）。没有 LangChain/LlamaIndex，没有 FastAPI 服务，没有数据库。

对比参考（来自 README）：

| | CoreCoder | Claude Code | aider | nanoGPT |
|---|---|---|---|---|
| 代码量 | ~2,165 engine / 4,897 total | 数十万行（闭源） | 数万行 Python | ~600 行（两个文件） |
| 读完它的时间 | 一个下午 | 读不到（闭源） | 几天啃完 | 一个下午 |
| 可断点改完重跑 | ✅ 每一行 | ❌ | ✅，但量很大 | ✅ |

---

## 二、架构全景图

```
                      ┌─────────────────────┐
                      │   corecoder.cli     │  ← 用户入口 (argparse + REPL)
                      │      901 lines      │
                      └──────────┬──────────┘
                                 │ 组装 Config / LLM / Permission / Agent
                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                         corecoder.Agent                                 │
│              (corecoder/agent.py, 241 lines)  ← 心脏所在                │
│                                                                         │
│   chat(user_input)                                                      │
│     │                                                                   │
│     ├── self.messages.append(user_input)                                │
│     ├── context.maybe_compress(messages, llm)  ← 三级压缩              │
│     │                                                                   │
│     └── for round in range(max_rounds):  ← 受限循环                    │
│           │                                                             │
│           ├── llm.chat(messages, tools)   ← 流式 + 工具调用解析         │
│           │                                                             │
│           ├── if no tool_calls → return text (任务完成)                │
│           │                                                             │
│           ├── pre_hooks → plan_mode 拦截 → permission → exec_tools      │
│           │         ↑ 三层闸门，任一返回字符串即拒绝                    │
│           │                                                             │
│           ├── if 1 tool  → 串行执行                                     │
│           ├── if N tools  → ThreadPoolExecutor 并行                     │
│           │                                                             │
│           ├── context.maybe_compress()   ← 工具输出可能很大             │
│           └── loop again                                                │
└─────────────────────────────────────────────────────────────────────────┘
       │                  │                  │                  │
       ▼                  ▼                  ▼                  ▼
┌──────────┐        ┌──────────┐       ┌──────────┐        ┌──────────┐
│   LLM    │        │ Context  │       │  Tools   │        │ Session  │
│ 464 LoC  │        │ 288 LoC  │       │ 8 个内置 │        │ 657 LoC  │
└──────────┘        └──────────┘       └──────────┘        └──────────┘
       │                  │                  │                  │
       ▼                  ▼                  ▼                  ▼
 流式解析 +          三级压缩：             bash / edit /      JSON dump +
 指数退避重试        snip → summarize / glob / grep /       原子写入 +
 token/cost 计费        → hard collapse   read / write /     fork / pin
 预算控制 / fallback                    todo / agent(子代理)
                                         │
                                         ▼
                              PreHook / Permission / PlanMode
                                         │
                                         ▼
                              hooks.json + mcp.json + skills
```

---

## 三、模块深度剖析

### 3.1 Agent 循环（心脏）

**源码位置**：[corecoder/agent.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/agent.py#L71-L125)，241 行

Agent 的核心循环骨架只有 ~30 行，README 里给了一个简化版：

```python
def chat(self, user_input):
    self.messages.append(user_input)
    for _ in range(self.max_rounds):                   # bounded, so it can't run away
        reply = self.llm.chat(self.messages, self.tools)   # ask the model what to do next
        if not reply.tool_calls:                       # model wants no more tools
            return reply.text                          #   -> done, hand the answer back
        results = run_parallel(reply.tool_calls)       # tools requested -> run in parallel
        self.messages += results                       # feed results back, loop again
    return "(hit the round limit)"
```

真实实现在 [agent.py:71-125](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/agent.py#L71-L125)，增加了压缩、并行、闸门、中断恢复等工程细节。

三个"非显而易见"的设计决定：

**① `_full_messages()` 每次重新注入 system prompt 和 task list**

源码位置：[agent.py:54-66](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/agent.py#L54-L66)

```python
def _full_messages(self) -> list[dict]:
    system = self._system
    if self.plan_mode:                                     # ← plan 模式切换立即生效
        system += "\n\n" + PLAN_MODE_PROMPT
    if self._todo is not None:
        rendered = self._todo.render()
        if rendered:                                       # ← task list 每轮都是最新状态
            system += "\n\n# Current task list\n" + rendered
    return [{"role": "system", "content": system}] + self.messages
```

不是把 plan mode 写进 `self._system` 然后缓存，而是每次重建——这样用户中途切换 `/plan`，下一轮 LLM 就能立即看到。TodoWriteTool 的清单同理，永远是模型最近一次写的版本，不会被埋在旧的 tool result 里。

**② 并行执行前在主线程先跑完 hooks + permission**

源码位置：[agent.py:171-216](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/agent.py#L171-L216)

```python
# hooks 和 consent 在主线程里先结算一遍，再丢进 ThreadPool：
# 否则并发 prompt 会在终端交错。
results = [self._pre_hooks(tc) or self._permit(tc) for tc in tool_calls]
```

这是一个典型的"线程安全不是靠锁就行"的场景——permission 回调会向终端询问用户，多个线程并发询问会把终端弄乱。解决方案是**主线程先串行问完、把决策写进 results 数组，再让 ThreadPool 去执行那些已放行的调用**。

**③ Ctrl+C 中断后补 `[interrupted]` 回复**

源码位置：[agent.py:218-232](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/agent.py#L218-L232)

```python
except KeyboardInterrupt:
    self._answer_pending_tool_calls(resp.tool_calls)  # ← 补回复
    raise
```

OpenAI 兼容 API 有一个硬性约束：如果 assistant 消息包含 `tool_calls`，历史里必须有对应的 `role=tool` 回复，否则下一个请求会被拒绝。中断可能让一半 tool call 有回复、一半没有，所以必须把缺失的全部补成 `[interrupted]`。

**三个闸门的执行顺序**（在 `chat()` 循环里）：

```
PreToolUse Hook  →  PlanMode 检查  →  Permission.check  →  exec_tool  →  PostToolUse Hook
     (shell)           (plan=True)        (只读过/总是过/ask)
```

任意一关返回字符串，就把这个字符串当作 tool result 塞回消息历史，让 LLM 自行路由。

---

### 3.2 LLM 层（最脏的工程）

**源码位置**：[corecoder/llm.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/llm.py)，464 行

README 说得准："最难看透的不是 loop，是让一个流式请求穿过真实世界的那堆琐事"。LLM 层几乎占到 Engine 核心代码的 **36%**，因为它要处理以下每一个协议层面的问题。

#### 难题 1：stream 把 tool_call 的 JSON 拆成碎片

源码位置：[llm.py:298-379](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/llm.py#L298-L379) `_drain()`

```python
tc_map: dict[int, dict] = {}  # index -> {id, name, arguments_str}

for chunk in stream:
    # ... 其他 delta 处理 ...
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
                    tc_map[idx]["args"] += tc_delta.function.arguments  # ← 碎片拼接

# stream 结束后一次性 parse：
parsed: list[ToolCall] = []
for idx in sorted(tc_map):
    raw = tc_map[idx]
    try:
        args = json.loads(raw["args"])
    except (json.JSONDecodeError, KeyError):
        args = {}                                                       # ← parse 失败给空 dict
    parsed.append(ToolCall(id=raw["id"], name=raw["name"], arguments=args))
```

为什么是碎片？因为 provider 的流式响应可能这样分段：
- chunk 1: `tool_calls[0].function.name = "edit_file"`
- chunk 2: `tool_calls[0].function.arguments = '{"file_`
- chunk 3: `tool_calls[0].function.arguments = 'path": "a.py", "old_`
- chunk 4: `tool_calls[0].function.arguments = 'string": "..." }'`

#### 难题 2：Provider 400 自适应（不同 provider 对参数的态度不一样）

源码位置：[llm.py:127-143](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/llm.py#L127-L143)

```python
@staticmethod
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

新一代 OpenAI 模型（gpt-5、o-series）只接受 `max_completion_tokens` 而且没有可调 temperature。Kimi 甚至会直接 400 拒绝 temperature 参数。CoreCoder 的策略：**遇到 400 就从错误消息里 grep 出被拒的参数名，做一次自适应再重试**，而不是让用户手动调 env。

#### 难题 3：三级重试（指数退避）

源码位置：[llm.py:239-296](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/llm.py#L239-L296)

```
_create_stream(params)          ← 创建时遇到 400 可自愈（改参数）
    │
    ├── _call_with_retry(3次)   ← 连接级重试：RateLimit / Timeout / 5xx
    │
    └── _chat() 内的 mid-stream 重试（2次）
                                ← 流已开始但中途挂了：Timeou/Connection/5xx

以上全部失败 → fallback_models 链（只用在请求尚未开始流式时）
```

**重要约束**：fallback 只在**请求尚未开始流式**时生效。如果流已经启动了 2 秒才挂，切到另一个模型会重复计费而且输出已经展示过了，所以 CoreCoder 选择不 replay——这是一个反直觉但正确的决策。

#### 难题 4：预算控制 + 并发安全

源码位置：[llm.py:220-237](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/llm.py#L220-L237)

```python
def chat(self, messages, tools, ...):
    if getattr(self, "max_cost_usd", None) is None:
        return self._chat(messages, tools, on_token, on_reasoning)
    lock = getattr(self, "_budget_lock", None)
    if lock is None:
        lock = self._budget_lock = threading.RLock()
    with lock:
        self._check_budget()               # check
        return self._chat(messages, tools, on_token, on_reasoning)  # request + usage 记账
```

为什么用 `RLock` 而不是普通 `Lock`？因为 LLM 对象会被多个子代理共享（AgentTool 让子代理复用父 LLM），而子代理内部可能再次调用 `budget_lock`——`RLock` 允许同一线程多次 acquire。

#### 难题 5：Think 模型的 reasoning_content

源码位置：[llm.py:320-331](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/llm.py#L320-L331)

```python
# thinking models stream their chain-of-thought separately
reasoning_content = getattr(delta, "reasoning_content", None)
if reasoning_content is not None:
    if reasoning_parts is None:
        reasoning_parts = []
    reasoning_parts.append(reasoning_content)
reasoning = reasoning_content or getattr(delta, "reasoning", None)
if reasoning and on_reasoning:
    on_reasoning(reasoning)                 # ← dim 显示给用户
```

规则：
- **纯答案**：reasoning 只显示不进历史（避免污染上下文）
- **tool_call 轮次**：reasoning_content 必须保留到下一个请求里（Kimi/DeepSeek 的协议要求）

#### 定价表

源码位置：[llm.py:64-93](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/llm.py#L64-L93) `_PRICING`，每百万 token 的 (input, output) 美元。用户可以在 `~/.corecoder/pricing.json` 里覆盖任意一条，不用等 release 才支持新模型。

---

### 3.3 Context 三层压缩

**源码位置**：[corecoder/context.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/context.py)，288 行

当对话无限延长时，context window（通常 128K tokens）会溢出。CoreCoder 采用三层渐进式压缩策略：

| 阈值 | 层级 | 方法 | 代价 | 保留内容 |
|---|---|---|---|---|
| 50% | Layer 1 `_snip_tool_outputs` | 超长 tool 输出截断为前3行+后3行 | 无（纯文本） | 全部对话 + 摘要 |
| 70% | Layer 2 `_summarize_old` | LLM 把老对话压成一段摘要 | 一次模型调用 | 最近 8 条完整 + 摘要 |
| 90% | Layer 3 `_hard_collapse` | 只留最后 4 条 + 最紧的摘要 | 最大信息损失 | 最近 4 条 + 摘要 |

入口函数：[context.py:79-99](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/context.py#L79-L99)

```python
def maybe_compress(self, messages, llm=None, *, force=False):
    current = estimate_tokens(messages)
    compressed = False

    # Layer 1: snip
    if (force or current > self._snip_at) and self._snip_tool_outputs(messages):
        compressed = True; current = estimate_tokens(messages)

    # Layer 2: summarize
    if current > self._summarize_at or (force and len(messages) > 10):
        if len(messages) > 10 and self._summarize_old(messages, llm, keep_recent=8):
            compressed = True; current = estimate_tokens(messages)

    # Layer 3: hard collapse
    if current > self._collapse_at and len(messages) > 4:
        self._hard_collapse(messages, llm); compressed = True

    return compressed
```

两个精巧设计：

**① `_safe_split`——永远不要把 tool 消息和对应的 assistant.tool_calls 拆开**

源码位置：[context.py:129-139](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/context.py#L129-L139)

```python
@staticmethod
def _safe_split(messages: list[dict], keep_recent: int) -> int:
    split = max(0, len(messages) - keep_recent)
    while split > 0 and messages[split].get("role") == "tool":
        split -= 1   # ← 回退，不把 tool 消息切到保留区外
    return split
```

为什么？OpenAI 兼容 API 的规则：`role=tool` 消息前面必须有一个 `role=assistant` 消息带着 `tool_calls`，且 `tool_call_id` 必须匹配。如果压缩切分时把 tool 消息留在旧区、assistant 消息留在新区，新区就成了孤儿——整个请求会被 API 拒绝。

**② `_split_prior_summary`——不做摘要的摘要**

源码位置：[context.py:159-176](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/context.py#L159-L176)

```python
prior, fresh = self._split_prior_summary(old)
if prior and not fresh:
    return False                                   # 没有新内容就不动
summary = self._get_summary(fresh, llm)            # 只总结新增对话
if prior:
    summary = f"{prior}\n{summary}"                 # 老摘要原样携带
```

如果每一轮压缩都把之前的摘要也丢给 LLM 再总结一次，N 轮下来早期事实会被慢慢磨平。CoreCoder 的做法是：**把之前的摘要原封不动携带，只总结自上次压缩以来新增的对话**——最后把两段拼接。

#### token 估算方法

源码位置：[context.py:28-45](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/context.py#L28-L45)

```python
def _approx_tokens(text: str) -> int:
    cjk = len(_CJK_RE.findall(text))          # 中文字符
    rest = len(text) - cjk
    dense = rest > 0 and len(_SYMBOL_RE.findall(text)) / len(text) > 0.25
    return math.ceil(cjk / 1.5) + int(rest / (2.8 if dense else 3.4))
```

CJK ~1.5 chars/token，符号密集代码 ~2.8，普通 prose ~3.4。flat 3-chars 会把中文密集对话估成实际的一半，导致压缩触发太晚。

#### 压缩后消息历史的结构

```
messages[0] = {"role": "user",    "content": "[Context compressed - conversation summary]\n<摘要文本>"}
messages[1] = {"role": "assistant","content": "Got it, I have the context from our earlier conversation."}
messages[2..N] = 保留的最近对话原文（含 tool call 对）
```

`has_summary_prefix()` 就是靠检测前两条消息的 marker 来判断历史是否被压缩过。

---

### 3.4 工具系统

#### Tool 基类

**源码位置**：[corecoder/tools/base.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/tools/base.py)，32 行

```python
class Tool(ABC):
    name: str                                    # 函数名（LLM 调用时用）
    description: str                             # 描述（system prompt 里列出来）
    parameters: dict                             # JSON Schema
    @abstractmethod
    def execute(self, **kwargs) -> str: ...      # ← 返回值是 str！
    def schema(self) -> dict: ...                # ← OpenAI function-calling 格式
```

**关键约定**：`execute` 永远返回字符串（包括错误），**从不抛异常**。Agent 循环会 catch 所有异常并包装成 `f"Error executing {tc.name}: {e}"`。LLM 收到这个格式能读懂并自救。

#### 8 个内置工具

源码位置：[corecoder/tools/__init__.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/tools/__init__.py)

| 工具 | 文件 | 行数 | 类型 | 设计意图 |
|---|---|---|---|---|
| `bash` | [bash.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/tools/bash.py) | 203 | 可变 | thread-local cwd + 正则危险命令黑名单 |
| `read_file` | [read.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/tools/read.py) | 56 | 只读 | |
| `write_file` | [write.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/tools/write.py) | 48 | 可变 | edit 失败时的兜底 |
| `edit_file` | [edit.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/tools/edit.py) | 117 | 可变 | **唯一匹配**，失败时回传文件开头让 LLM 重新锚定 |
| `glob` | [glob_tool.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/tools/glob_tool.py) | 52 | 只读 | |
| `grep` | [grep.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/tools/grep.py) | 93 | 只读 | |
| `todo_write` | [todo.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/tools/todo.py) | 79 | 只读 | Agent 每轮注入到 system prompt |
| `agent` | [agent.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/tools/agent.py) | 244 | 可变 | 子代理 + 多 worker 团队 + 依赖波次 |

注册顺序在 [\_\_init\_\_.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/tools/__init__.py#L12-L21) 的 `ALL_TOOLS` 列表里。

#### edit_file：唯一匹配设计

源码位置：[edit.py:48-101](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/tools/edit.py#L48-L101)

```python
occurrences = content.count(old_string)

if occurrences == 0:
    preview = content[:500] + ("..." if len(content) > 500 else "")
    return f"Error: old_string not found in {file_path}.\nFile starts with:\n{preview}"

if occurrences > 1:
    return (
        f"Error: old_string appears {occurrences} times in {file_path}. "
        f"Include more surrounding lines to make it unique."
    )
```

为什么不用行号？行号偏移一位就会改错地方。唯一匹配失败时，要么回文件开头让 LLM 重新锚定，要么要求更多上下文。两种情况**都不抛异常**，让 LLM 自行修正——这是"拒绝优先于重试"哲学的又一例证。

#### BashTool 的 thread-local cwd

源码位置：[bash.py:19-36](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/tools/bash.py#L19-L36)

```python
_local = threading.local()

def get_tracked_cwd() -> str | None:
    return getattr(_local, "cwd", None)

def set_tracked_cwd(path: str | None) -> None:
    ...
```

为什么？`ThreadPoolExecutor` 里每个 worker 线程都有自己的 cwd 上下文，不能让一个线程的 `cd /tmp` 影响另一个。Agent 在并行执行前会把**主线程的 session cwd** 传进 pool，每个 worker 继承这个起点但互不干扰。

#### AgentTool：用"不给工具"约束子代理

源码位置：[tools/agent.py:81-106](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/tools/agent.py#L81-L106)

```python
def _new_subagent(self, mode="coder"):
    parent = self._parent_agent
    tools = []
    for original in parent.tools:
        if original.name == "agent":
            continue                                    # ← 禁止递归
        if mode == "research" and original.name not in Permission.READ_ONLY:
            continue                                    # ← 只读模式直接丢工具
        tool = copy.copy(original)
        ...
    return Agent(llm=parent.llm, tools=tools, ...)
```

**比 prompt 写规则可靠 10 倍**。research 模式下 tool 列表里根本没有 `edit_file`、`bash`、`write_file`——LLM 想调用也会收到 "unknown tool"，而不是靠 prompt 里的"你是个研究员，不要编辑"这种它可能忽略的文字。

#### 多 worker 团队 + 依赖波次

源码位置：[tools/agent.py:108-244](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/tools/agent.py#L108-L244)

```python
def _dependency_waves(self, work: list[dict]) -> list[list[dict]]:
    # 拓扑排序：先跑无依赖的，再跑依赖全部完成的
    waves = []
    while pending:
        ready = [item for item in pending if all(name in completed for name in item["depends_on"])]
        if not ready:
            raise ValueError("worker dependency cycle detected")
        waves.append(ready)
        completed.update(...)
        pending = [item for item in pending if item["name"] not in ready_names]
    return waves
```

依赖失败时，只跳过依赖它的 worker——其他 worker 继续跑。每个 worker 最多产出 5000 字符（截断），报告按**输入顺序**返回（不是完成顺序）。

#### FILE_MUTATION_LOCK

源码位置：[base.py:6-8](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/tools/base.py#L6-L8)

```python
FILE_MUTATION_LOCK = threading.Lock()
```

edit_file 和 write_file 在修改文件前都会 `with FILE_MUTATION_LOCK:`——防止并行执行时两个 worker 同时对同一个文件做 read-modify-write，互相覆盖。

---

### 3.5 会话持久化

**源码位置**：[corecoder/session.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/session.py)，657 行

一个 JSON dump + 两个原子写入技巧。

#### 原子保存

源码位置：[session.py:209-231](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/session.py#L209-L231)

```python
staged = None
try:
    with NamedTemporaryFile(..., prefix=".session-", suffix=".tmp", delete=False) as handle:
        staged = Path(handle.name)
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())           # ← 强制刷盘
    if create_only:
        os.link(staged, path)               # ← hard link，不替换已存在的
    else:
        staged.replace(path)                # ← 原子 rename
        staged = None
finally:
    if staged is not None:
        staged.unlink(missing_ok=True)
```

两个不同的写入策略：
- **`save_session`**（覆盖更新）：写临时文件 → `os.replace` 原子替换目标路径。原来的文件如果存在，会被原子替换。进程中途崩溃不会留下半写的文件。
- **`fork_session`**（创建新分支）：写临时文件 → `os.link`（hard link）。原文件完全不动，新文件只是指向相同的 inode，不占用额外的磁盘空间。

#### 会话 ID 安全

源码位置：[session.py:36-56](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/session.py#L36-L56)

```python
def _normalize_session_id(session_id: str | None) -> str:
    ...
    name = _SAFE_SESSION_RE.sub("-", name).strip(".-_")
    ...

def _session_path(session_id: str) -> Path:
    path = (SESSIONS_DIR / f"{_normalize_session_id(session_id)}.json").resolve()
    root = SESSIONS_DIR.resolve()
    if root != path.parent:
        raise ValueError("Invalid session id")   # ← 防路径穿越
    return path
```

session 文件名通过 resolve 后检查 parent 是否仍是 `~/.corecoder/sessions`，防止 `session_id = "../../etc/passwd"` 这种路径穿越。

#### 离线查询（不需要 API key）

源码位置：`list_sessions` / `file_activity` / `tool_activity` / `tool_failures`

所有这些功能都是纯 JSON 解析：
- `corecoder --list-sessions`
- `corecoder --inspect-session ID --file-activity --json`
- `corecoder --usage-report --here`
- `corecoder --fork-session ID --before-turn 3`
- `corecoder --compare-sessions LEFT RIGHT`

---

### 3.6 扩展机制：三层闸门

源码位置：[agent.py:139-152](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/agent.py#L139-L152) `_permit`

```
PreToolUse Hook (shell 命令, exit code 2 = veto)
        │
        ▼
PlanMode 检查 (非只读工具一律拒绝，返回拒绝消息)
        │
        ▼
Permission.check (只读工具直接过 / always-allow 直接过 / 其他 ask 用户)
        │
        ▼
exec_tool
        │
        ▼
PostToolUse Hook (只观察，不能 veto)
```

#### Hooks

**源码位置**：[corecoder/hooks.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/hooks.py)，87 行

配置文件 `~/.corecoder/hooks.json`：

```json
{
  "PreToolUse":  [{"matcher": "bash", "command": "cat >> ~/.corecoder/audit.jsonl"}],
  "PostToolUse": [{"matcher": "*",    "command": "cat >> ~/.corecoder/trace.jsonl"}]
}
```

- `matcher`：精确工具名或 `"*"`（全部）
- Pre hook：exit code 2 = veto，stderr 作为拒绝理由传回 LLM
- Post hook：只观察，永不 veto
- 超时 10 秒的 hook 自动跳过（**hooks 辅助 loop，永远不能 kill loop**）
- 工具输入通过 **stdin** 传 JSON（`tool_name`, `tool_input`, post hook 再加 `tool_response`）

两个实用示例：

```bash
# Lint gate：每次 edit/write 后自动跑 ruff，LLM 同一轮就能看到输出并自修复
{
  "PostToolUse": [{
    "matcher": "edit_file",
    "command": "f=$(jq -r .tool_input.file_path); ruff check \"$f\" 2>&1 | head -20"
  }]
}

# Write protect：禁止编辑敏感路径
{
  "PreToolUse": [{
    "matcher": "edit_file",
    "command": "case \"$(jq -r .tool_input.file_path)\" in .env*|*/secrets/*|*.pem) echo 'off-limits' >&2; exit 2;; esac"
  }]
}
```

#### Permission

**源码位置**：[corecoder/permissions.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/permissions.py)，83 行

```python
class Permission:
    READ_ONLY = frozenset({"read_file", "glob", "grep", "todo_write"})

    def _check(self, tool_name, arguments):
        if tool_name in self.READ_ONLY or self.allow_all or tool_name in self._always:
            return None
        if self.ask is None:
            return f"Permission denied: ... (non-interactive)"
        verdict = self.ask(tool_name, arguments)
        if verdict == "always":
            self._always.add(tool_name); self._save(); return None
        if verdict == "once":
            return None
        return f"Permission denied: the user refused ..."
```

三种运行模式的区别：

| 模式 | allow_all | ask | 持久化 |
|---|---|---|---|
| `corecoder`（REPL） | False | `_ask_permission` 回调（终端 y/a/n） | ✅ `always` 写入 `~/.corecoder/permissions.json` |
| `corecoder -p "..."`（one-shot） | False | None | ❌ 直接拒绝所有可变工具（除非 `--yes`） |
| `corecoder --yes -p "..."` | True | None | ❌ 全部放行 |

**重要**：Permission 是 per-tool 而不是 per-command——一个已批准的 bash 前缀 `git status` 对下一个 `git push` 没有任何保护意义，所以干脆不在 command 级别做 grant。

#### Plan Mode

源码位置：[prompt.py:9-14](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/prompt.py#L9-L14)，闸门在 [agent.py:143-149](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/agent.py#L143-L149)

```python
if self.plan_mode and tc.name not in Permission.READ_ONLY:
    return (
        "Plan mode is on, so this call was refused: ..."
        "Do not retry it. Keep investigating with the "
        "read-only tools, then present the plan and stop."
    )
```

Plan mode 是**最轻量**的扩展：Agent 上一个 boolean 标志 + 一个拒绝分支。没有 plan file，没有持久化，没有中间状态——切换 `/plan` 就生效，`approve` 或再敲 `/plan` 就退出。

---

### 3.7 MCP 桥接

**源码位置**：[corecoder/mcp.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/mcp.py) + [mcp_http.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/mcp_http.py)，合计 663 行

CoreCoder 实现了一个完整的 MCP（Model Context Protocol）JSON-RPC 2.0 客户端：

| 组件 | 源码位置 | 功能 |
|---|---|---|
| `MCPClient` | [mcp.py:42-248](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/mcp.py#L42-L248) | stdio 子进程客户端 |
| `_read_loop` | [mcp.py:226-248](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/mcp.py#L226-L248) | 守护线程读 stdout，Condition 等待回复 |
| `HTTPMCPClient` | mcp_http.py | Streamable HTTP 客户端 |
| `MCPTool` | [mcp.py:251-265](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/mcp.py#L251-L265) | 把 server 的一个 tool 包装成 `mcp__<server>__<tool>` |
| `MCPResourceTool` | [mcp.py:268-324](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/mcp.py#L268-L324) | `mcp__<server>__resources`：list/templates/read |
| `MCPPromptTool` | [mcp.py:327-397](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/mcp.py#L327-L397) | `mcp__<server>__prompts`：list/get |
| `load_mcp_tools` | [mcp.py:403-428](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/mcp.py#L403-L428) | 读 `~/.corecoder/mcp.json`，启动所有 server |

#### MCPClient 的并发模型

源码位置：[mcp.py:179-225](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/mcp.py#L179-L225)

```python
def _request(self, method, params, timeout):
    with self._cond:
        req_id = ++id
        self._pending.add(req_id)
    # 写请求（write_lock 防止两个线程交错 stdin）
    self._write({"jsonrpc": "2.0", "id": req_id, ...})
    # Condition 等待守护线程的回复
    with self._cond:
        while req_id not in self._responses:
            if self._dead: raise ...
            if deadline 超时: break
            self._cond.wait(left)
        msg = self._responses.pop(req_id)
    ...
```

守护线程 `_read_loop` 逐行读 stdout，收到 JSON-RPC 回复后按 `msg["id"]` 分发进 `self._responses` 字典并 `notify_all()`。请求-回复用 `Condition` + `pending` 集合关联，多个线程的并发请求安全隔离。

#### 安全策略

- **每个 MCP 工具名都是 `mcp__<server>__<tool>`**：绝对不会和内置工具重名
- **超时取消但不 replay**：请求超时后发 `notifications/cancelled`，然后丢弃这条请求。网络边界上"至少一次"是危险的——server 可能已经执行了
- **非 MCP 只读**：CoreCoder 不知道一个 remote tool 是不是只读，所以它**总是走 Permission consent gate**，和 edit_file/bash 同级
- **/mcp reconnect**：替换 MCPClient 对象。已在 agent tools 列表里的 MCPTool 自动指向新 client

#### mcp.json 示例

```json
{
  "mcpServers": {
    "filesystem": {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"]},
    "remote": {"url": "https://your-mcp-server.example/mcp", "headers": {"Authorization": "Bearer TOKEN"}}
  }
}
```

---

### 3.8 Checkpoints（/undo）

**源码位置**：[corecoder/checkpoints.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/checkpoints.py)，125 行

edit_file 和 write_file 在改文件前调用 `record(path)` 保存 prior bytes，写后调用 `wrote(path, content)` 保存 after bytes。全部 base64 编码持久化在 `~/.corecoder/checkpoints.json`。

一个小心思：

源码位置：[checkpoints.py:91-96](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/checkpoints.py#L91-L96)

```python
current = p.read_bytes() if p.exists() else None
if checkpoint.after is not None and p.exists() and current != checkpoint.after:
    return (
        f"Skipped {path_str}: the file changed after the edit. "
        "The checkpoint was kept; review the file before undoing it."
    )
```

如果 agent 改了 `config.py`，然后你手工又加了一行注释，此时 `/undo` 会检测到 `current != after`（after 是 agent 写的版本，current 多了你的注释），就**跳过恢复**，不帮你丢掉手工劳动。栈里 checkpoint 依然保留，等你 review 后自己决定。

---

### 3.9 CLI 启动流程

**源码位置**：[corecoder/cli.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/cli.py)，901 行

主函数 `main()` 的执行顺序：

```
_parse_args()                        # argparse 参数 + 互斥组检查
   │
   ├── 离线命令（不需要 API key）
   │     ├── --rename-session / --pin-session / --unpin-session
   │     ├── --list-sessions / --inspect-session / --usage-report
   │     ├── --export-session / --export-all-sessions
   │     ├── --fork-session / --compare-sessions
   │     └── exit（返回）
   │
   ├── --demo                        # corecoder/demo.py（离线可跑）
   │
   ├── 组装运行对象
   │     ├── Config.from_env()       # 读环境变量 + .env
   │     ├── LLM or LiteLLM          # 根据 CORECODER_PROVIDER
   │     ├── Permission              # ask / allow_all / 默认拒绝
   │     ├── Agent                    # 注入 tools + hooks + mcp + project_instructions
   │     └── 恢复已保存 session（如 -r）
   │
   ├── -p（one-shot）                # _run_once(agent, args.prompt)
   │
   └── 默认                          # _repl(agent, config)
```

REPL 交互逻辑在 [cli.py:593-797](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/cli.py#L593-L797)。`prompt_toolkit` 实现多行输入（Enter 提交、Esc+Enter 换行），`rich` 做彩色 banner 和 panel。

---

## 四、设计哲学

通读完全库，CoreCoder 坚持了一套非常一致的极简原则。理解这些原则比理解任何单个模块更重要——因为你在 fork 时会反复遇到"应该这样做还是那样做"的抉择，而答案就藏在这些原则里。

### 原则 1：循环是公开的，魔法是可定位的

Agent 的核心循环只有 241 行，每个 bug 都能设断点追到根因。整个 Engine 核心 1,294 行，读完不超过一个下午。这和 Claude Code 的"数十万行 + 闭源"形成对照——CoreCoder 的目标用户不是"想跑起来就能用"的开发者，而是"想从头理解 agent 如何工作"的学习者。

### 原则 2：拒绝优先于重试

`edit_file` 唯一匹配失败 → 返回错误消息让 LLM 自行修正。`Permission` 拒绝 → 返回"用户拒绝了"让 LLM 路由。`plan_mode` 拒绝 → 明确告诉它"不要重试，去调研"。整个系统里你找不到"重试 3 次然后放弃"的循环（除了网络层的 transient retry）。每一个失败都是**可恢复的文本消息**，传递给 LLM 让它决定下一步。

### 原则 3：所有错误都是文本，永不抛栈

`Tool.execute` 任何异常被 Agent 循环 catch 后包装成 `f"Error executing {tc.name}: {e}"`。MCP call 失败返回 `f"MCP server {name!r} gave no answer"`。Permission 拒绝返回 `f"Permission denied: ..."`。**整个 tool call 协议就是"返回一个字符串"**，异常不存在于这个协议里。这让 LLM 能读懂错误格式并自救。

### 原则 4：Thread pool 而非 asyncio

工具执行是 IO 密集型的（bash 启动子进程、MCP 写 stdin 读 stdout、read_file 打开文件）。`ThreadPoolExecutor` 足够且更直观。MCP client 用 `Condition` + 守护线程读取 stdout，而不是复杂的 asyncio 上下文管理。选择 thread pool 而非 asyncio 的**真正原因**是让 hook 命令、permission prompt 这些同步阻塞调用能在同一模型里自然工作。

### 原则 5："最小心智负担"胜过"最全功能"

- 没有 scheduler，没有 message bus，没有递归子代理
- 靠**tool 列表裁剪**（research 模式）而非 prompt 里写规则
- 子代理团队是**单次 tool call**（阻塞），不是后台 orchestration service
- 预算控制**不做预请求成本保留**，只是事后 estimated
- MCP 不做 resource subscription（按需 fetch），不做 RAG

---

## 五、学习路径

### 阶段一：不熟 → 跑起来（预计 1 天）

**目标：建立直观感受，不读源码**

| 步骤 | 内容 |
|---|---|
| 1 | `pip install -e .`，配一个 API key，跑 `corecoder -p "hello world"` |
| 2 | 进 REPL 问它一个你自己项目里的 bug，观察它如何 `read → edit → bash → report` |
| 3 | 敲 `/context`、`/tokens`、`/diff`、`/undo`、`/plan`、`/save`、`/sessions`，把所有交互命令摸一遍 |
| 4 | 跑离线 demo：`corecoder --demo` 和 `python examples/multi_agent_demo.py`（不需要 API key） |
| 5 | 切换 provider：试 `OPENAI_BASE_URL=https://api.deepseek.com` + `CORECODER_MODEL=deepseek-chat`，或 Ollama 本地端点 |

**检验标准**：你能在 5 分钟内让它修一个真实文件的 bug，并解释 `/plan` 做了什么（"拒绝所有可变工具调用，让它调研后只给一个计划"）。

---

### 阶段二：学习（预计 3-5 天，每天 1-2 小时）

**目标：读懂核心循环，按顺序啃 6 大支柱**

严格按这个顺序读（前一个是后一个的前置）：

| 顺序 | 模块 | 源码路径 | 为什么是这个顺序 |
|---|---|---|---|
| ① | Agent 循环 | [agent.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/agent.py) | 241 行，先理解 `chat()` 里那个 `for _ in range(max_rounds)` 循环——这是整个 agent 的骨架 |
| ② | Tool 基类 + edit + bash | [tools/base.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/tools/base.py) + [edit.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/tools/edit.py) + [bash.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/tools/bash.py) | 最容易理解的工具，看完就明白 Tool 接口和 edit 的唯一性设计 |
| ③ | LLM 层 | [llm.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/llm.py) | 重点是 `_drain()` 如何拼 tool_call JSON 碎片、`_chat()` 的 fallback + retry 链 |
| ④ | Context 压缩 | [context.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/context.py) | 重点是三层阈值、`_safe_split` 不拆 tool/assistant 对、`_split_prior_summary` 不做摘要的摘要 |
| ⑤ | Permission + Hooks | [permissions.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/permissions.py) + [hooks.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/hooks.py) | 两层闸门，代码短但设计巧 |
| ⑥ | Session 持久化 | [session.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/session.py) | 原子写入、fork、pin 持久化 |
| ⑦ | MCP 桥接 | [mcp.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/mcp.py) | JSON-RPC 2.0 + Condition 等待模型 |

**辅助材料**（仓库自带 8 篇双语源码精读）：`article/` 下 01→02→03→04→05→06→07→08 正好覆盖上面的模块顺序。

**动手练习**（边读边练）：

| # | 练习 | 对应模块 |
|---|---|---|
| 1 | 在 `agent.chat()` 循环里加 `print(f"[round {round}] messages={len(self.messages)}")` 观察实际轮数 | agent |
| 2 | 把 `BashTool._DANGEROUS_PATTERNS` 里某条正则注释掉，故意触发危险命令，看 permission + hook + 正则三道闸哪道先拦 | bash |
| 3 | 手动把 `ContextManager._summarize_at` 改成 1000 tokens，跑一次长任务，看摘要长什么样 | context |
| 4 | 临时删掉 `Agent._permit` 里的 plan_mode 检查，看看模型会不会在 plan mode 下偷偷编辑 | agent + permission |
| 5 | 为你自己的一个小项目写一个 hooks.json（lint gate 或 write protect） | hooks |

**检验标准**：你能画出"架构全景图"并逐个解释每个框的输入输出。

---

### 阶段三：掌握（预计 1-2 周）

**目标：fork 并改造，写出自己的 agent 变体**

**改造练习**（由浅入深）：

| 难度 | 任务 | 改哪些文件 |
|---|---|---|
| ★ | 换模型 | 只需改 `Config.from_env` 的默认值，或直接设环境变量 |
| ★ | 改 system prompt | `prompt.py` 只改几行就能看到 agent 性格变化 |
| ★★ | 加一个新工具 | 复制 `tools/grep.py` 的骨架，写一个 `tools/web_fetch.py` 或 `tools/lsp.py` |
| ★★ | 改压缩策略 | `context.py` 里调阈值或加第四层 |
| ★★ | 自定义 Permission 逻辑 | 比如允许某些路径读写、强制某些命令必须在 approval 后执行 |
| ★★★ | 加一种新的 message role 或 tool 调度模式 | `agent.py` 的 chat 循环里插逻辑 |
| ★★★ | 用 asyncio 重写并行执行 | 替换 `ThreadPoolExecutor`，涉及 LLM stream 同步 → 异步 |
| ★★★ | 加 RAG / retrieval 工具 | MCP 或内置 tool，外加索引构建 |
| ★★★★ | 实现真正的后台多 agent orchestration | 当前 `agent` tool 是阻塞的 |

**测试覆盖**：`tests/` 里每个模块都有对应测试：
- `test_core.py` — Agent 主循环
- `test_context_rolling_summary.py` — Context 摘要保留
- `test_multi_agent.py` — AgentTool 多 worker 团队
- `test_plan_mode.py` — Plan mode
- `test_budget.py` — 预算控制
- `test_hooks.py` / `test_permissions.py` — 闸门
- `test_mcp.py` / `test_mcp_http.py` — MCP
- `test_repl.py` — REPL 交互
- `test_session*.py` — 会话持久化

**真正的 fork**：`pip install -e .` 后，把仓库复制到新目录（改 `pyproject.toml` 的 name），在那里自由试验——因为 Engine 只有 2,165 行，你随时能完整理解改动的影响面。

**检验标准**：你能新增一个工具 + 新增一种压缩策略 + 新增一个 hook 机制，全部有测试覆盖，并解释为什么这样改而不是那样改。

---

### 阶段四：精通（持续进化）

**目标：从"看懂"到"设计"——你能从头写出另一个 agent**

**深入领域**：
1. **Provider 差异与兼容**：跑一遍 `test_litellm.py`、`test_budget.py`、`test_plan_mode.py`，理解为什么 CoreCoder 在 provider 差异上花了这么多代码——这是最容易低估的工程量
2. **并发正确性**：`agent._exec_tools_parallel` 的 thread-local cwd 合并、`MCPClient` 的 `Condition` 等待模型、`Permission` 的 threading lock——这些是工程正确性的关键，不是语法
3. **工具调用协议**：重新读 `Llm._drain()` 里 stream 解析的完整逻辑，理解 JSON-RPC 2.0 tool calling 的协议层面陷阱
4. **Context 压缩的信息论**：为什么 Layer 2 用 LLM 摘要而不用 extractive？为什么 `_split_prior_summary` 不做摘要的摘要？压缩阈值 50%/70%/90% 是怎么选出来的？
5. **子代理的隔离边界**：AgentTool 的"不给工具"约束 vs prompt 写规则的区别、子代理的 budget / hook / permission 是继承还是独立

**进阶方向**（CoreCoder 故意不做，等你做）：
- 安全沙箱（seccomp / 容器）替代 bash 的 regex blacklist
- 异步后台 agent 团队（当前 `agent` tool 是阻塞的）
- RAG / retrieval index
- tool streaming（当前是一次性返回完整结果）
- 自动 plan 执行（plan mode 目前要用户手动 approve 才继续）
- 多模态输入处理

**精通的标志**：CoreCoder 的每个设计决策你都能说出 **三个替代方案** 以及 **为什么没选它们**。你不再"读代码"，而是"审设计"。

---

## 六、快速索引表

| 想看什么 | 源码路径 | 关键行号范围 |
|---|---|---|
| Agent 循环骨架 | [agent.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/agent.py#L71-L125) | 71-125 |
| system prompt / task list 每轮重建 | [agent.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/agent.py#L54-L66) | 54-66 |
| 三层闸门执行顺序 | [agent.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/agent.py#L127-L169) | 127-169 |
| Tool 基类 + schema 格式 | [tools/base.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/tools/base.py) | 全文 32 行 |
| edit_file 唯一匹配 + 差分输出 | [tools/edit.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/tools/edit.py#L48-L101) | 48-101 |
| Bash 危险命令检测 + cd 追踪 | [tools/bash.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/tools/bash.py#L121-L203) | 121-203 |
| 并行工具执行 + 主线程闸门 | [agent.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/agent.py#L171-L216) | 171-216 |
| 子代理 + 多 worker 团队 | [tools/agent.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/tools/agent.py#L108-L244) | 108-244 |
| LLM stream → tool_call JSON 碎片拼接 | [llm.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/llm.py#L298-L379) | 298-379 |
| Provider 400 自适应（max_tokens → max_completion_tokens） | [llm.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/llm.py#L127-L143) | 127-143 |
| 三级重试 + fallback 链 | [llm.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/llm.py#L239-L296) | 239-296 |
| 预算控制 + 并发安全（RLock） | [llm.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/llm.py#L220-L237) | 220-237 |
| Think 模型 reasoning_content | [llm.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/llm.py#L320-L331) | 320-331 |
| 定价表 + pricing.json 覆盖 | [llm.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/llm.py#L64-L124) | 64-124 |
| Context 三层压缩入口 | [context.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/context.py#L79-L99) | 79-99 |
| Layer 1 snip tool 输出 | [context.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/context.py#L101-L127) | 101-127 |
| Layer 2 LLM 摘要 + 不拆 tool/assistant 对 | [context.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/context.py#L129-L205) | 129-205 |
| 不做摘要的摘要（prior 携带） | [context.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/context.py#L159-L176) | 159-176 |
| Layer 3 hard collapse | [context.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/context.py#L207-L226) | 207-226 |
| 中文 / 代码专用 token 估算 | [context.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/context.py#L28-L45) | 28-45 |
| Session 原子写入 + hard link fork | [session.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/session.py#L168-L231) | 168-231 |
| Session ID 路径穿越防御 | [session.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/session.py#L36-L56) | 36-56 |
| Hooks 加载 + shell 执行 | [hooks.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/hooks.py#L27-L103) | 27-103 |
| Permission 三种运行模式 | [permissions.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/permissions.py#L30-L83) | 30-83 |
| Plan Mode prompt + 闸门 | [prompt.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/prompt.py#L9-L14) + [agent.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/agent.py#L143-L149) | |
| Checkpoints /undo（含文件变更检测） | [checkpoints.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/checkpoints.py#L67-L125) | 67-125 |
| MCP MCPClient JSON-RPC + Condition | [mcp.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/mcp.py#L42-L248) | 42-248 |
| MCP stdio read_loop（守护线程） | [mcp.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/mcp.py#L226-L248) | 226-248 |
| MCPTool / MCPResourceTool / MCPPromptTool | [mcp.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/mcp.py#L251-L397) | 251-397 |
| CLI main() 组装顺序 | [cli.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/cli.py#L318-L547) | 318-547 |
| REPL 交互 + /plan + /undo + /save | [cli.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/cli.py#L593-L797) | 593-797 |
| Config env + .env 加载 | [config.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/config.py) | 全文 77 行 |
| 系统 prompt 构造 | [prompt.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/prompt.py#L17-L54) | 17-54 |

---

## 七、配套材料

**仓库自带源码精读系列**（`article/` 目录，8 篇中英双语）：

| 编号 | 文章 | 对应模块 |
|---|---|---|
| Intro | Read Claude Code through CoreCoder, then build your own | 总览 |
| 01 | An agent, at its core, is a `while` loop | Agent 循环 |
| 02 | The tool system: letting the model act, safely | Tools + Bash 安全 |
| 03 | Plug in any LLM, and keep the bill honest | LLM 层 + 成本 |
| 04 | Surviving a long task on a finite window | Context 压缩 |
| 05 | Parallel execution and sub-agents | 并行 + AgentTool |
| 06 | Turning it into a real command-line tool | Session + CLI |
| 07 | Fork CoreCoder into your own coding agent | Fork 指南 |
| 08 | Three ways to extend without touching the loop | MCP + Hooks + Plan Mode |

**tests/ 目录**：42 个测试文件，覆盖所有模块。先写失败测试再改代码，是在这个项目里最舒适的开发节奏。

---

*CoreCoder 最值得学的**不是**"如何写一个 agent"，而是**"如何在保持心智负担不变的前提下，让一个 agent 在真实世界里活下去"**。每个模块都是对一种具体混乱的克制：流式 JSON 碎片、provider 奇怪的 400、tool 输出爆炸、Ctrl+C 中断、MCP server 挂了、budget 到了……这些是教程不会教的东西，但它们才是把 demo 变成工具的那 80%。*
