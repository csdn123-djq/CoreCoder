# agent.py 逐行精读

> 目标文件：[agent.py](file:///Users/dujiaqi/Desktop/CoreCoder/corecoder/agent.py)（248 行）
> 阅读方式：Trae 左侧大纲直接跳函数 / 行号链接点即定位源码 / 代码块带行号
> 每一行 = **语法含义 → 设计意图 → 上下文关联**

---

## 目录

- [L1-L10 文件头 docstring](#l1-l10-文件头-docstring)
- [L12-L22 import 区](#l12-l22-import-区)
- [L25-L52 Agent.__init__ 构造函数](#l25-l52-agent__init__-构造函数)
- [L54-L66 _full_messages 组装请求消息](#l54-l66-_full_messages-组装请求消息)
- [L68-L69 _tool_schemas 组装工具 JSON Schema](#l68-l69-_tool_schemas-组装工具-json-schema)
- [L71-L131 chat 核心循环](#l71-l131-chat-核心循环)
  - [L73-L76 进入循环前的预处理](#l73-l76-进入循环前的预处理)
  - [L82-L88 循环体：调 LLM](#l82-l88-循环体调-llm)
  - [L90-L93 唯一分叉点：LLM 认为任务完成](#l90-l93-唯一分叉点llm-认为任务完成)
  - [L95-L97 LLM 请求了工具：先塞 assistant 消息](#l95-l97-llm-请求了工具先塞-assistant-消息)
  - [L99 Ctrl+C 保护 try 块](#l99-ctrlc-保护-try-块)
  - [L100-L112 单个 tool call 串行执行](#l100-l112-单个-tool-call-串行执行)
  - [L113-L121 多个 tool call 并行执行](#l113-l121-多个-tool-call-并行执行)
  - [L122-L126 Ctrl+C 中断保护](#l122-l126-ctrlc-中断保护)
  - [L128-L129 循环尾部再压缩](#l128-l129-循环尾部再压缩)
  - [L131 循环耗尽兜底](#l131-循环耗尽兜底)
- [L133-L138 _pre_hooks 第一层闸门](#l133-l138-_pre_hooks-第一层闸门)
- [L140-L143 _post_hooks 后置观察](#l140-l143-_post_hooks-后置观察)
- [L145-L158 _permit 第二层闸门](#l145-l158-_permit-第二层闸门)
- [L160-L175 _exec_tool 实际执行单个工具](#l160-l175-_exec_tool-实际执行单个工具)
- [L177-L222 _exec_tools_parallel 并行执行](#l177-l222-_exec_tools_parallel-并行执行)
- [L224-L238 _answer_pending_tool_calls 协议修复](#l224-l238-_answer_pending_tool_calls-协议修复)
- [L240-L248 reset 重置会话](#l240-l248-reset-重置会话)

---

## L1-L10 文件头 docstring

```python
[L1]  """Core agent loop.
[L2]  
[L3]  This is the heart of CoreCoder.  The pattern is simple:
[L4]  
[L5]      user message -> LLM (with tools) -> tool calls? -> execute -> loop
[L6]                                        -> text reply? -> return to user
[L7]  
[L8]  It keeps looping until the LLM responds with plain text (no tool calls),
[L9]  which means it's done working and ready to report back.
[L10] """
```

| 行 | 语法含义 | 设计意图 |
|---|---|---|
| L1 | 模块 docstring 开始 | 文件定位说明："核心 agent 循环" |
| L2 | docstring 内空行 | 为了可读性 |
| L3 | 继续 docstring | 强调这是 CoreCoder 的心脏 |
| L4-L6 | ASCII 流程图 | **这是整个文件的灵魂**——两条路径：工具调用→执行→再循环；纯文本→直接返回 |
| L8-L9 | 终止条件解释 | 循环终止的唯一信号是 `tool_calls` 为空，不是"我觉得做完了" |
| L10 | docstring 结束 | — |

---

## L12-L22 import 区

```python
[L12] import concurrent.futures
[L13] import inspect
[L14] 
[L15] from .context import ContextManager
[L16] from .llm import LLM
[L17] from .permissions import Permission
[L18] from .prompt import PLAN_MODE_PROMPT, system_prompt
[L19] from .tools import ALL_TOOLS
[L20] from .tools.agent import AgentTool
[L21] from .tools.base import Tool
[L22] from .tools.todo import TodoWriteTool
```

| 行 | 含义 | 在哪用 |
|---|---|---|
| L12 | ThreadPoolExecutor | `_exec_tools_parallel()` 并行执行多工具 |
| L13 | signature() | `_exec_tool()` 静态校验 LLM 返回的参数 |
| L15 | ContextManager | 消息历史三级压缩 |
| L16 | LLM | API 调用 / 流式解析 / budget / fallback |
| L17 | Permission | 权限确认，拒绝可变工具 |
| L18 | system_prompt / PLAN_MODE_PROMPT | 构造 system prompt + plan mode 追加段 |
| L19 | ALL_TOOLS | 默认 8 个内置工具 |
| L20 | AgentTool | 子代理工具，需要反向注入 parent_agent |
| L21 | Tool | 所有工具的抽象基类（类型注解用） |
| L22 | TodoWriteTool | 任务清单工具，每轮重建 system prompt 时用到 |

---

## L25-L52 Agent.__init__ 构造函数

```python
[L25] class Agent:
[L26]     def __init__(
[L27]         self,
[L28]         llm: LLM,
[L29]         tools: list[Tool] | None = None,
[L30]         max_context_tokens: int = 128_000,
[L31]         max_rounds: int = 50,
[L32]         permission=None,
[L33]         hooks=None,
[L34]         project_instructions: str | None = None,
[L35]     ):
[L36]         self.llm = llm
[L37]         self.tools = tools if tools is not None else ALL_TOOLS
[L38]         self.permission = permission
[L39]         self.hooks = hooks
[L40]         self._tool_by_name = {t.name: t for t in self.tools}
[L41]         self.messages: list[dict] = []
[L42]         self.context = ContextManager(max_tokens=max_context_tokens)
[L43]         self.max_rounds = max_rounds
[L44]         self._system = system_prompt(self.tools, project_instructions=project_instructions)
[L45]         self.plan_mode = False
[L46] 
[L47]         # wire up sub-agent capability
[L48]         for t in self.tools:
[L49]             if isinstance(t, AgentTool):
[L50]                 t._parent_agent = self
[L51] 
[L52]         self._todo = next((t for t in self.tools if isinstance(t, TodoWriteTool)), None)
```

### L26-L35 参数列表

| 参数 | 必填 | 默认 | 说明 |
|---|---|---|---|
| `llm` | ✅ | — | Agent 的"大脑"，循环里唯一的决策来源 |
| `tools` | ❌ | `ALL_TOOLS` | 工具列表。CLI 会传入 `内置 + MCP` |
| `max_context_tokens` | ❌ | 128_000 | Context window 上限。deepseek-chat = 128K |
| `max_rounds` | ❌ | 50 | 循环上限。正常任务 2-10 轮够了 |
| `permission` | ❌ | None | Permission 实例，None = 不做权限确认 |
| `hooks` | ❌ | None | Hooks 管理器，None = 不跑 hooks |
| `project_instructions` | ❌ | None | 来自 `CORECODER.md` 的项目指令文本 |

### L36-L45 核心属性初始化

| 行 | 代码 | 设计意图 |
|---|---|---|
| L36 | `self.llm = llm` | 唯一的决策来源，循环里 L83 用到 |
| L37 | `self.tools = tools if ... else ALL_TOOLS` | CLI 可传入自定义工具集（含 MCP）；没传就用 8 个内置 |
| L40 | `self._tool_by_name = {t.name: t for t in self.tools}` | **O(1) 工具查找字典**，`_exec_tool()` L162 用到 |
| L41 | `self.messages: list[dict] = []` | 消息历史累积器。初始为空 |
| L42 | `self.context = ContextManager(...)` | 压缩器实例，L76/L129 循环前后都调 |
| L44 | `self._system = system_prompt(...)` | **每轮循环都重建的 system 消息基底**。一次性构造 + 每轮追加动态内容（plan mode、todo 清单） |
| L45 | `self.plan_mode = False` | 用户用 `/plan` toggle。开启后所有可变工具被 `_permit()` 拒绝 |

### L47-L52 子代理和 Todo 绑定

| 行 | 代码 | 设计意图 |
|---|---|---|
| L48-L50 | `for t in self.tools: if isinstance(t, AgentTool): t._parent_agent = self` | AgentTool 启动子代理时需要 LLM/权限/配置的引用。反向注入 parent |
| L52 | `self._todo = next((...), None)` | 保存 TodoWriteTool 引用，L63 每轮循环渲染清单进 system prompt |

---

## L54-L66 _full_messages 组装请求消息

```python
[L54]     def _full_messages(self) -> list[dict]:
[L55]         system = self._system
[L56]         # re-injected every round, like the task list below, so a toggle made
[L57]         # between turns takes effect on the very next request
[L58]         if self.plan_mode:
[L59]             system += "\n\n" + PLAN_MODE_PROMPT
[L60]         # the task list is re-injected every round, so the model always sees the
[L61]         # current state rather than a stale copy buried in old tool results
[L62]         if self._todo is not None:
[L63]             rendered = self._todo.render()
[L64]             if rendered:
[L65]                 system += "\n\n# Current task list\n" + rendered
[L66]         return [{"role": "system", "content": system}] + self.messages
```

**这个方法每轮循环都调（L84），构造发给 LLM 的完整 messages。** 核心设计：**每轮重建 system 消息**——因为 plan_mode 和 todo 可能在两轮之间变了（REPL 交互、LLM 用 todo_write 更新）。

### 逐行

| 行 | 代码 | 为什么这样 |
|---|---|---|
| L55 | `system = self._system` | 拷贝到局部变量，避免污染基底 |
| L58-L59 | `if self.plan_mode: system += PLAN_MODE_PROMPT` | 模式切换即时生效 |
| L62-L65 | `if self._todo is not None: ... system += rendered` | 任务清单实时同步。如果 LLM Round 1 更新了 todo，Round 2 必须看到 |
| L66 | `return [{"role":"system",...}] + self.messages` | **最终组装**。第一个元素是本轮重建的 system，后面拼接累积的 user/assistant/tool 历史 |

---

## L68-L69 _tool_schemas 组装工具 JSON Schema

```python
[L68]     def _tool_schemas(self) -> list[dict]:
[L69]         return [t.schema() for t in self.tools]
```

**一行代码**。把 `[BashTool(), ReadFileTool(), ...]` 变成 function calling 格式：
```json
{"type":"function", "function":{"name":"bash", "description":"...", "parameters":{...}}}
```
循环里 L85 作为 `tools` 参数传给 LLM。

---

## L71-L131 chat 核心循环

### L73-L76 进入循环前的预处理

```python
[L73]         #将用户的input追加到 历史对话中
[L74]         self.messages.append({"role": "user", "content": user_input})
[L75]         # 窗口快 满时 ，上下文执行压缩的动作
[L76]         self.context.maybe_compress(self.messages, self.llm)
```

| 行 | 含义 |
|---|---|
| L74 | 把当前用户输入塞进历史。循环从此启动 |
| L76 | **循环前先压一次**。第一次 chat() 可能不触发；REPL 第二次对话（有历史）可能触发 |

### L82-L88 循环体：调 LLM

```python
[L82]         for _ in range(self.max_rounds):
[L83]             resp = self.llm.chat(
[L84]                 messages=self._full_messages(),
[L85]                 tools=self._tool_schemas(),
[L86]                 on_token=on_token,
[L87]                 on_reasoning=on_reasoning,
[L88]             )
```

| 行 | 含义 |
|---|---|
| L82 | `for _ in range(50)` — `_` 是 Python 惯例，计数器不用 |
| L83-L88 | 三个动态输入 + 两个回调 |

**resp** 是 `LLMResponse` 对象，有两个关键字段：
- `resp.content: str` — 纯文本回复
- `resp.tool_calls: list[ToolCall]` — 工具调用列表

### L90-L93 唯一分叉点：LLM 认为任务完成

```python
[L90]             # no tool calls -> LLM is done, return text
[L91]             if not resp.tool_calls:
[L92]                 self.messages.append(resp.message)
[L93]                 return resp.content
```

**整个文件唯一的语义决策**。空列表是 falsy → LLM 没请求工具 → 任务完成。

| 行 | 为什么要这么做 |
|---|---|
| L92 | **即使不调工具也要 append assistant 消息**，这样下一轮对话时 LLM 能看到自己说过什么 |
| L93 | Agent.chat() 的唯一正常退出点 |

### L95-L97 LLM 请求了工具：先塞 assistant 消息

```python
[L95]             # tool calls -> execute (parallel when multiple, like Claude Code's
[L96]             # StreamingToolExecutor which runs independent tools concurrently)
[L97]             self.messages.append(resp.message)
```

**顺序关键**：assistant 消息（带 tool_calls）**必须先** append，然后才能 append tool reply。协议层要求 `tool_call_id` 匹配且顺序正确。

### L99 Ctrl+C 保护 try 块

```python
[L99]             try:
```

保护范围覆盖 L100-L121 的整个工具执行过程。原因见 L122-L126。

### L100-L112 单个 tool call 串行执行

```python
[L100]                 if len(resp.tool_calls) == 1:
[L101]                     tc = resp.tool_calls[0]
[L102]                     if on_tool:
[L103]                         on_tool(tc.name, tc.arguments)
[L104]                     result = self._pre_hooks(tc) or self._permit(tc)
[L105]                     if result is None:
[L106]                         result = self._exec_tool(tc)
[L107]                         self._post_hooks(tc, result)
[L108]                     self.messages.append({
[L109]                         "role": "tool",
[L110]                         "tool_call_id": tc.id,
[L111]                         "content": result,
[L112]                     })
```

**执行顺序**：

```
on_tool 通知 UI → Pre hooks → Permission → 放行 → _exec_tool → Post hooks
                                          ↓ 拒绝
                                       直接用拒绝字符串当 result
```

**`result` 可能是三种东西**：

| result 来源 | 值类型 | 示例 |
|---|---|---|
| Pre hooks 拒绝 | str | `"PreToolUse hook blocked: disallowed command"` |
| Permission 拒绝（plan mode） | str | `"Plan mode is on, so this call was refused..."` |
| Permission 拒绝（用户选 deny） | str | `"Permission denied by user"` |
| _exec_tool 成功 | str | `"Wrote 1 lines to /tmp/x.py"` |
| _exec_tool 工具自身返回错误 | str | `"Error: old_string not found in file"` |
| _exec_tool 捕获异常 | str | `"Error executing bash: timed out after 120s"` |

### L113-L121 多个 tool call 并行执行

```python
[L113]                 else:
[L114]                     # parallel execution for multiple tool calls
[L115]                     results = self._exec_tools_parallel(resp.tool_calls, on_tool)
[L116]                     for tc, result in zip(resp.tool_calls, results):
[L117]                         self.messages.append({
[L118]                             "role": "tool",
[L119]                             "tool_call_id": tc.id,
[L120]                             "content": result,
[L121]                         })
```

并行时 hooks + permission 在主线程先跑完（L192），再丢进线程池。**顺序保证**：ThreadPoolExecutor 用 `enumerate` 保序，所以 results 和 tool_calls 一一对应。

### L122-L126 Ctrl+C 中断保护

```python
[L122]             except KeyboardInterrupt:
[L123]                 # Ctrl+C mid-execution would leave the assistant tool_calls
[L124]                 # message without replies, poisoning the next request; backfill
[L125]                 self._answer_pending_tool_calls(resp.tool_calls)
[L126]                 raise
```

**为什么要补回填**：
1. 已经 append 了 assistant 消息（L97），里面有 `tool_calls: [call_1, call_2]`
2. Ctrl+C 在"call_1 执行完但还没 append tool reply"时发生
3. messages 历史变成：assistant(tool_calls=[call_1, call_2]) → tool(reply for call_1) ❌ 缺 call_2 的 reply
4. OpenAI API 拒绝这种历史（400：assistant tool_calls 必须全部有 reply）
5. 所以给缺失的补一条 `content="[interrupted]"`

### L128-L129 循环尾部再压缩

```python
[L128]             # compress if tool outputs are big
[L129]             self.context.maybe_compress(self.messages, self.llm)
```

**为什么循环尾部还要再压一次**：L129 刚 append 了可能很大的 tool result（比如 bash 跑 `ls -laR /` 返回几万行），必须再检查一次 token 占用。和 L76（循环前压缩）对称。

### L131 循环耗尽兜底

```python
[L131]         return "(reached maximum tool-call rounds)"
```

如果 LLM 在 50 轮里一直返回 tool_calls 不返回纯文本——可能是死循环、可能是理解不了任务——循环退出后返回这条提示。用户会看到这句话，可以重新对话或用 `/reset` 清空历史。

---

## L133-L138 _pre_hooks 第一层闸门

```python
[L133]     def _pre_hooks(self, tc) -> str | None:
[L134]         """PreToolUse hooks, fired before consent. A string return blocks the
[L135]         call and becomes the tool result the model sees; None lets it through."""
[L136]         if self.hooks is None:
[L137]             return None
[L138]         return self.hooks.run_pre(tc.name, tc.arguments)
```

三层闸门顺序：`_pre_hooks → _permit(plan mode) → _permit(permission)`。任何一层返回 str = 拒绝，短路后续层。

**hooks 能做什么**（来自 hooks.json）：
- shell 命令 hook：禁止某些 git 命令、禁止 rm -rf /tmp
- lint gate hook：写文件前跑 lint，lint 失败就拒绝
- API 速率 hook：超过阈值就拒绝

---

## L140-L143 _post_hooks 后置观察

```python
[L140]     def _post_hooks(self, tc, result: str):
[L141]         """PostToolUse hooks observe a finished call; they can never block."""
[L142]         if self.hooks is not None:
[L143]             self.hooks.run_post(tc.name, tc.arguments, result)
```

**和 Pre hooks 的关键区别**：Post 不能 veto。只能观察、记录、通知。

---

## L145-L158 _permit 第二层闸门

```python
[L145]     def _permit(self, tc) -> str | None:
[L146]         """Consent check for one call. None means go ahead; a string is the
[L147]         refusal, returned as the tool result instead of executing."""
[L148]         # plan mode outranks consent, even --yes: while it's on nothing mutates
[L149]         if self.plan_mode and tc.name not in Permission.READ_ONLY:
[L150]             return (
[L151]                 "Plan mode is on, so this call was refused: plan mode is "
[L152]                 "read-only. Do not retry it. Keep investigating with the "
[L153]                 "read-only tools, then present the plan and stop. The user can "
[L154]                 'approve it by typing "approve", or exit plan mode with /plan.'
[L155]             )
[L156]         if self.permission is None:
[L157]             return None
[L158]         return self.permission.check(tc.name, tc.arguments)
```

**三层闸门的优先级**：

```
┌──────────────────────────────────────────────────────────────┐
│ 层 1: Pre hooks          shell/lint 自定义 hook 拒绝        │
├──────────────────────────────────────────────────────────────┤
│ 层 2: Plan mode          用户声明模式 >> 工具可变性          │
│   （Even --yes 也没用）                                       │
├──────────────────────────────────────────────────────────────┤
│ 层 3: Permission 实例     用户交互确认（REPL 弹对话框）       │
└──────────────────────────────────────────────────────────────┘
```

**拒绝说明里自带下一步指令**："Do not retry it. Keep investigating with read-only tools..." 让 LLM 自己知道该换方向。

---

## L160-L175 _exec_tool 实际执行单个工具

```python
[L160]     def _exec_tool(self, tc) -> str:
[L161]         """Execute a single tool call, returning the result string."""
[L162]         tool = self._tool_by_name.get(tc.name)
[L163]         if tool is None:
[L164]             return f"Error: unknown tool '{tc.name}'"
[L165]         # validate arguments first so a TypeError raised *inside* the tool isn't
[L166]         # mislabelled as a bad-arguments error from the caller
[L167]         try:
[L168]             inspect.signature(tool.execute).bind(**tc.arguments)
[L169]         except TypeError as e:
[L170]             return f"Error: bad arguments for {tc.name}: {e}"
[L171]         # a tool that blows up gets reported back as text, never kills the loop
[L172]         try:
[L173]             return tool.execute(**tc.arguments)
[L174]         except Exception as e:  # noqa: BLE001
[L175]             return f"Error executing {tc.name}: {e}"
```

**三重保护**：

| 阶段 | 机制 | 错误处理 |
|---|---|---|
| 查找工具 | `self._tool_by_name.get(tc.name)` | 未知工具 → "Error: unknown tool" |
| 参数校验 | `inspect.signature().bind(**kwargs)` | 静态校验，不执行工具 | TypeError → "Error: bad arguments" |
| 实际执行 | `tool.execute(**kwargs)` | 捕获所有 Exception | 异常 → "Error executing {tool}: {e}" |

**核心设计原则**：**工具的任何运行时异常都不能杀掉 agent 循环**。异常被包成文本反馈给 LLM 自愈。

---

## L177-L222 _exec_tools_parallel 并行执行

```python
[L177]     def _exec_tools_parallel(self, tool_calls, on_tool=None) -> list[str]:
[L178]         """Run multiple tool calls concurrently using threads."""
[L184]         from .tools.bash import get_tracked_cwd, set_tracked_cwd
[L186]         for tc in tool_calls:
[L187]             if on_tool:
[L188]                 on_tool(tc.name, tc.arguments)
[L190]         # hooks and consent are settled up front on this thread
[L191]         # prompting from pool workers would interleave several prompts
[L192]         results = [self._pre_hooks(tc) or self._permit(tc) for tc in tool_calls]
[L196]         session_cwd = get_tracked_cwd()
[L197]         with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
[L198]             def run(i, tc, base_cwd):
[L199]                 is_bash = tc.name == "bash"
[L200]                 if is_bash and base_cwd is not None:
[L201]                     set_tracked_cwd(base_cwd)
[L202]                 out = self._exec_tool(tc)
[L203]                 if not is_bash:
[L204]                     return i, out, None
[L205]                 cwd_after = get_tracked_cwd()
[L206]                 return i, out, cwd_after if cwd_after != base_cwd else None
[L210]             futures = {
[L211]                 i: pool.submit(run, i, tc, session_cwd)
[L212]                 for i, tc in enumerate(tool_calls)
[L213]                 if results[i] is None
[L214]             }
[L215]             for i, future in futures.items():
[L216]                 i, results[i], worker_cwd = future.result()
[L217]                 if worker_cwd is not None:
[L218]                     session_cwd = worker_cwd
[L219]                     set_tracked_cwd(worker_cwd)
[L220]         for i in futures:
[L221]             self._post_hooks(tool_calls[i], results[i])
[L222]         return results
```

### 设计拆解

**Phase 1 — 主线程串行完成所有不适合并发的事**：
- L186-L188：逐个通知 UI（否则多 worker 并发 print 会交错）
- L192：串行跑 hooks + permission（否则多 worker 并发弹权限对话框）

**Phase 2 — ThreadPoolExecutor 并行执行**：
- L197：最多 8 worker
- L198-L208：`run` 闭包处理 thread-local cwd 继承 + 执行 + cwd 变化上报
- L210-L214：只 submit 闸门放行的（`results[i] is None`），拒绝的 results 位置已占位
- L215-L219：串行收结果 + 合并 cwd 回主线程

**Phase 3 — 主线程串行完成 post hooks**：
- L220-L221：串行跑 Post hooks（同理避免并发）

### thread-local cwd 的问题

```
主线程 cwd = /Users/dujiaqi/CoreCoder
  │
  ├── Thread A: bash("cd /tmp && ls")    → cwd_after = /tmp
  └── Thread B: bash("pwd")              → base_cwd = /Users/dujiaqi/CoreCoder
              （如果不传递 base_cwd → Thread B cwd=None → pwd 输出不确定）
```

解决：主线程 `session_cwd = get_tracked_cwd()` → 传给每个 worker → worker 执行前 `set_tracked_cwd(base_cwd)` → worker 如果改了 cwd 就上报 → 主线程合并。

---

## L224-L238 _answer_pending_tool_calls 协议修复

```python
[L224]     def _answer_pending_tool_calls(self, tool_calls):
[L231]         answered = {m.get("tool_call_id") for m in self.messages if m.get("role") == "tool"}
[L232]         for tc in tool_calls:
[L233]             if tc.id not in answered:
[L234]                 self.messages.append({
[L235]                     "role": "tool",
[L236]                     "tool_call_id": tc.id,
[L237]                     "content": "[interrupted]",
[L238]                 })
```

**为什么需要这个方法**：
OpenAI 协议要求 assistant 消息里的每个 `tool_calls[i].id` 必须有一个对应的 `role=tool` 消息带相同的 `tool_call_id`。Ctrl+C 中断可能导致"assistant 已 append 但 tool reply 还没 append"。这个方法补齐所有缺失的 tool reply，content 统一是 `"[interrupted]"`。

---

## L240-L248 reset 重置会话

```python
[L240]     def reset(self):
[L241]         """Clear conversation history."""
[L242]         self.messages.clear()
[L245]         todo = self._tool_by_name.get("todo_write")
[L246]         if isinstance(todo, TodoWriteTool):
[L247]             todo._tasks = []
```

**两个清理动作**：
| 清什么 | 为什么还要额外清 todo |
|---|---|
| L242：`messages.clear()` | 清空对话历史 |
| L247：`todo._tasks = []` | 防止上一个会话的任务清单泄露进新会话的 system prompt（L63 每轮渲染） |

---

## 一句话总结

248 行，**循环本身只有 L82-L131 那 50 行**。剩下 198 行全是让循环在真实世界跑起来的基础设施：Tool 查找字典、静态参数校验 + 运行时异常双保险、并行执行 + thread-local cwd 追踪、Pre/Hook/Permission 三层闸门、Ctrl+C 中断后的协议修复、每轮重建 system prompt（动态注入 plan mode 和 todo）、循环前后双阶段压缩、reset 状态清理。Agent 自己不做任何语义决策——它只做：**组装 messages → 调 LLM → 看 `tool_calls` 空不空 → 执行或 return → 塞回历史 → 循环**。
