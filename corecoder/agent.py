"""Core agent loop.

This is the heart of CoreCoder.  The pattern is simple:

    user message -> LLM (with tools) -> tool calls? -> execute -> loop
                                      -> text reply? -> return to user

It keeps looping until the LLM responds with plain text (no tool calls),
which means it's done working and ready to report back.
"""

import concurrent.futures
import inspect

from .context import ContextManager
from .llm import LLM
from .permissions import Permission
from .prompt import PLAN_MODE_PROMPT, system_prompt
from .tools import ALL_TOOLS
from .tools.agent import AgentTool
from .tools.base import Tool
from .tools.todo import TodoWriteTool


class Agent:
    def __init__(
        self,
        llm: LLM,
        tools: list[Tool] | None = None,
        max_context_tokens: int = 128_000,
        max_rounds: int = 50,
        permission=None,
        hooks=None,
        project_instructions: str | None = None,
    ):
        self.llm = llm
        # 如果调用方传了 tools 就用传入的，否则用默认全量工具集
        if tools is not None:
            self.tools = tools
        else:
            self.tools = ALL_TOOLS
        self.permission = permission
        self.hooks = hooks
        # 建立 name -> Tool 的映射表，方便按名字查找
        self._tool_by_name = {}
        for t in self.tools:
            self._tool_by_name[t.name] = t
        self.messages: list[dict] = []
        self.context = ContextManager(max_tokens=max_context_tokens)
        self.max_rounds = max_rounds
        self._system = system_prompt(self.tools, project_instructions=project_instructions)
        # plan_mode 的动机是"给用户一个先审后改的安全闸门"： 当用户重新审视ok后，在plant_mode=false 允许Agent修改
        # ——当你让 agent 做高风险操作（重构、删文件、改 schema）时，你想先看它打算怎么干，确认没问题再让它动手。
        self.plan_mode = False  # toggled by /plan; while on, mutating tools are refused

        # wire up sub-agent capability
        for t in self.tools:
      # 遍历自己的工具列表，找到`AgentTool` 实例，把`self` （当前主 agent）赋值给它的`_parent_agent` 属性。
      # 因为 AgentTool 是个普通工具 ，主 agent 循环里调用工具的流程对它没有任何特殊处理
            if isinstance(t, AgentTool):
                t._parent_agent = self

        # 查找 TodoWriteTool 实例（可能不存在）
        self._todo = None
        for t in self.tools:
            if isinstance(t, TodoWriteTool):
                self._todo = t
                break

    def _full_messages(self) -> list[dict]:
        system = self._system
        # re-injected every round, like the task list below, so a toggle made
        # between turns takes effect on the very next request
        if self.plan_mode:
            system += "\n\n" + PLAN_MODE_PROMPT
        # the task list is re-injected every round, so the model always sees the
        # current state rather than a stale copy buried in old tool results
        if self._todo is not None:
            rendered = self._todo.render()
            if rendered:
                system += "\n\n# Current task list\n" + rendered
        # 组装最终消息列表: system prompt + 历史消息
        messages = [{"role": "system", "content": system}]
        messages.extend(self.messages)
        return messages

    def _tool_schemas(self) -> list[dict]:
        schemas = []
        for t in self.tools:
            schemas.append(t.schema())
        return schemas

    def chat(self, user_input: str, on_token=None, on_tool=None, on_reasoning=None) -> str:
        """Process one user message. May involve multiple LLM/tool rounds."""
        print(f"\n{'='*60}")
        print(f"[Agent.chat] 开始处理用户输入: {user_input!r:.80}")
        print(f"[Agent.chat] plan_mode={self.plan_mode}  max_rounds={self.max_rounds}  当前消息数={len(self.messages)}")
        #将用户的input追加到 历史对话中
        self.messages.append({"role": "user", "content": user_input})
        print(f"[Agent.chat] 追加 user 消息后: {len(self.messages)} 条")
        # 窗口快 满时 ，上下文执行压缩的动作
        print(f"[Agent.chat] --- 循环前压缩 ---")
        self.context.maybe_compress(self.messages, self.llm)
        print(f"[Agent.chat] 循环前压缩后: {len(self.messages)} 条")
        """
        1.  核心代码!!: Agent = 执行器，LLM = 决策指挥中心
        2. LLM 给工具 -> Agent 执行 -> 把结果塞回历史 -> 再问 LLM
        3. LLM 不给工具 -> Agent 直接 return
        """
        for round_num in range(self.max_rounds):
            print(f"\n{'─'*50}")
            print(f"[Agent.chat] === 第 {round_num+1}/{self.max_rounds} 轮 ===")
            resp = self.llm.chat(
                messages=self._full_messages(),
                tools=self._tool_schemas(),
                on_token=on_token,
                on_reasoning=on_reasoning,
            )

            # no tool calls -> LLM is done, return text
            if not resp.tool_calls:
                print(f"[Agent.chat] LLM 无 tool_calls, 返回文本")
                print(f"[Agent.chat]   content: {resp.content!r:.100}")
                print(f"[Agent.chat]   prompt_tokens={resp.prompt_tokens}  completion_tokens={resp.completion_tokens}")
                self.messages.append(resp.message)
                print(f"[Agent.chat] 结束, 返回 content (消息数={len(self.messages)})")
                return resp.content

            # tool calls -> execute (parallel when multiple, like Claude Code's
            # StreamingToolExecutor which runs independent tools concurrently)
            print(f"[Agent.chat] LLM 返回 {len(resp.tool_calls)} 个 tool_calls:")
            for i, tc in enumerate(resp.tool_calls):
                print(f"  [{i}] id={tc.id}  name={tc.name}  args={tc.arguments}")
            self.messages.append(resp.message)
            print(f"[Agent.chat] 追加 assistant 消息后: {len(self.messages)} 条")

            try:
                if len(resp.tool_calls) == 1:
                    tc = resp.tool_calls[0]
                    print(f"[Agent.chat] --- 单工具执行: {tc.name} ---")
                    if on_tool:
                        on_tool(tc.name, tc.arguments)
                        #对tool进行前置处理，根据结果是否阻断： hook.py的returnCode=2时，进行阻断
                    result = self._pre_hooks(tc)
                    """hook 与 permission 的差异区别
- Hook = 用户自己插的一段 外部脚本 ，在工具执行前后跑，能拦住（pre）或只看看（post）， 无状态、每次独立: 适用于团队规则 / 自动化否决 / 红线要求
- Permission = 内置的 人机交互闸门 ，决定写操作要不要停下来问用户，有 内存 + 磁盘两层记忆 ，记住用户说过的 always： 适用于"这次操作我点头才算数"的事
                                       LLM 发起 tool_call
                         │
              ┌──────────▼──────────┐
              │  PreToolUse Hook     │  ← 团队规则 / 自动化否决
              │  (exit 2 = 拦住)     │     无状态、不问人
              └──────────┬──────────┘
                    放行 │
              ┌──────────▼──────────┐
              │  Permission          │  ← 个人授权 / 记忆
              │  (问人 once/always)   │     有状态、记磁盘
              └──────────┬──────────┘
                    放行 │
              ┌──────────▼──────────┐
              │   执行工具           │
              └──────────┬──────────┘
                         │
              ┌──────────▼──────────┐
              │  PostToolUse Hook    │  ← 副作用 / 审计 / 通知
              │  (输出丢弃)          │     不影响 LLM
              └─────────────────────┘
                    """
                    if result is None:
                        # pre_hooks 没拦截，再走 permission 审批
                        result = self._permit(tc)
                    if result is None:
                        print(f"[Agent.chat] pre_hooks/permit 放行, 执行工具")
                        result = self._exec_tool(tc)
                        self._post_hooks(tc, result)
                        print(f"[Agent.chat] 工具执行完成, 结果长度={len(result)}")
                    else:
                        print(f"[Agent.chat] pre_hooks/permit 拦截, 结果长度={len(result)},拦截详情: {result}")
                        # self.messages是字典dict模式的 List集合
                    self.messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": result,
                    })
                    print(f"[Agent.chat] 追加 tool 消息后: {len(self.messages)} 条")
                else:
                    # parallel execution for multiple tool calls
                    print(f"[Agent.chat] --- 并行执行 {len(resp.tool_calls)} 个工具 ---")
                    results = self._exec_tools_parallel(resp.tool_calls, on_tool)
                    for i, (tc, result) in enumerate(zip(resp.tool_calls, results)):
                        print(f"  [{i}] {tc.name} 结果长度={len(result)}")
                        self.messages.append({
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": result,
                        })
                    print(f"[Agent.chat] 追加 {len(results)} 条 tool 消息后: {len(self.messages)} 条")
            except KeyboardInterrupt:
                # Ctrl+C mid-execution would leave the assistant tool_calls
                # message without replies, poisoning the next request; backfill
                print(f"[Agent.chat] !!! KeyboardInterrupt, 回填 pending tool_calls")
                self._answer_pending_tool_calls(resp.tool_calls)
                raise

            # compress if tool outputs are big
            print(f"[Agent.chat] --- 第 {round_num+1} 轮后压缩 ---")
            self.context.maybe_compress(self.messages, self.llm)
            print(f"[Agent.chat] 第 {round_num+1} 轮后压缩: {len(self.messages)} 条")

        print(f"[Agent.chat] 达到最大轮数 {self.max_rounds}, 退出")
        return "(reached maximum tool-call rounds)"

    def _pre_hooks(self, tc) -> str | None:
        """PreToolUse hooks, fired before consent. A string return blocks the
        call and becomes the tool result the model sees; None lets it through."""
        if self.hooks is None:
            return None
        return self.hooks.run_pre(tc.name, tc.arguments)

    def _post_hooks(self, tc, result: str):
        """PostToolUse hooks observe a finished call; they can never block."""
        if self.hooks is not None:
            self.hooks.run_post(tc.name, tc.arguments, result)

    def _permit(self, tc) -> str | None:
        """Consent check for one call. None means go ahead; a string is the
        refusal, returned as the tool result instead of executing."""
        # plan mode outranks consent, even --yes: while it's on nothing mutates
        if self.plan_mode and tc.name not in Permission.READ_ONLY:
            print(f"  [Agent._permit] plan_mode=True, 工具={tc.name} 不在 READ_ONLY 中{Permission.READ_ONLY}, 拒绝")
            return (
                "Plan mode is on, so this call was refused: plan mode is "
                "read-only. Do not retry it. Keep investigating with the "
                "read-only tools, then present the plan and stop. The user can "
                'approve it by typing "approve", or exit plan mode with /plan.'
            )
        if self.permission is None:
            print(f"  [Agent._permit] plan_mode={self.plan_mode}  permission=None, 放行工具={tc.name}")
            return None
        result = self.permission.check(tc.name, tc.arguments)
        print(f"  [Agent._permit] permission.check({tc.name}) = {result!r:.80}")
        return result

    def _exec_tool(self, tc) -> str:
        """Execute a single tool call, returning the result string."""
        tool = self._tool_by_name.get(tc.name)
        if tool is None:
            print(f"  [Agent._exec_tool] 未知工具: {tc.name}")
            return f"Error: unknown tool '{tc.name}'"
        # validate arguments first so a TypeError raised *inside* the tool isn't
        # mislabelled as a bad-arguments error from the caller
        try:
            inspect.signature(tool.execute).bind(**tc.arguments)
            print(f"  [Agent._exec_tool] {tc.name} 参数校验通过")
        except TypeError as e:
            print(f"  [Agent._exec_tool] {tc.name} 参数校验失败: {e}")
            return f"Error: bad arguments for {tc.name}: {e}"
        # a tool that blows up gets reported back as text, never kills the loop
        try:
            result = tool.execute(**tc.arguments)
            print(f"  [Agent._exec_tool] {tc.name} 执行成功, 结果长度={len(result)}")
            return result
        except Exception as e:  # noqa: BLE001
            print(f"  [Agent._exec_tool] {tc.name} 执行异常: {type(e).__name__}: {e}")
            return f"Error executing {tc.name}: {e}"

    def _exec_tools_parallel(self, tool_calls, on_tool=None) -> list[str]:
        """Run multiple tool calls concurrently using threads.

        This is inspired by Claude Code's StreamingToolExecutor which starts
        executing tools while the model is still generating.  We simplify to:
        when the model returns N tool calls at once, run them in parallel.
        """
        from .tools.bash import get_tracked_cwd, set_tracked_cwd

        for tc in tool_calls:
            if on_tool:
                on_tool(tc.name, tc.arguments)

        # hooks and consent are settled up front on this thread: prompting
        # from pool workers would interleave several prompts on one terminal
        # 逐个工具跑 pre_hooks，如果没拦截再走 permit 审批
        results = []
        for tc in tool_calls:
            gate_result = self._pre_hooks(tc)
            if gate_result is None:
                gate_result = self._permit(tc)
            results.append(gate_result)

        # the tracked cwd is thread-local, so pool workers would otherwise
        # start from the launch directory: hand the session cwd in, and merge
        # any cd back in call order so the batch behaves like a sequence
        session_cwd = get_tracked_cwd()
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            def run(i, tc, base_cwd):
                is_bash = tc.name == "bash"
                if is_bash and base_cwd is not None:
                    set_tracked_cwd(base_cwd)
                out = self._exec_tool(tc)
                if not is_bash:
                    return i, out, None
                cwd_after = get_tracked_cwd()
                # only a worker that actually moved the dir reports back; a
                # sibling that merely inherited the base must not revert a cd
                if cwd_after != base_cwd:
                    return i, out, cwd_after
                else:
                    return i, out, None

            # 只提交没被拦截的工具到线程池
            futures = {}
            for i, tc in enumerate(tool_calls):
                if results[i] is None:
                    futures[i] = pool.submit(run, i, tc, session_cwd)

            # ── 去糖前: for i, future in futures.items():
            # ── 去糖后: 显式遍历字典项，手动取 key 和 value
            for item in futures.items():
                submitted_index = item[0]  # key: 提交时的索引（0,1,2...）
                future = item[1]  # value: 对应的 future 对象

                # ── 去糖前: i, results[i], worker_cwd = future.result()
                # ── 去糖后: 显式接住 worker 返回的三元组，不隐式解包
                result_tuple = future.result()  # worker 的返回值，是一个三元组
                returned_index = result_tuple[0]  # 第 1 项: worker 启动时传入的 i
                tool_output = result_tuple[1]  # 第 2 项: 工具的实际执行结果
                worker_cwd = result_tuple[2]  # 第 3 项: bash 执行后的新 cwd（可能为 None）

                # 显式赋值，不依赖解包
                results[submitted_index] = tool_output

                # 防御性校验: worker 汇报的索引必须等于提交时的索引
                # （原代码靠解包覆盖隐式校验，这里显式检查）
                if returned_index != submitted_index:
                    raise RuntimeError(
                        f"worker 返回索引不一致: 提交时={submitted_index}, 返回={returned_index}"
                    )

                # ── 去糖前: if worker_cwd is not None:
                # ── 去糖后: 显式分支分离
                if worker_cwd is None:
                    # 分支 A: bash 没改目录（或根本不是 bash 工具），不更新 session_cwd
                    # 必须跳过 set_tracked_cwd，否则会把别的 worker 的 cd 效果覆盖掉
                    continue

                # 分支 B: bash 确实改了目录，把新 cwd 回流到主线程
                session_cwd = worker_cwd
                set_tracked_cwd(worker_cwd)

        for i in futures:
            self._post_hooks(tool_calls[i], results[i])
        return results

    def _answer_pending_tool_calls(self, tool_calls):
        """Backfill a tool reply for every call that didn't get one.

        OpenAI-compatible APIs reject a request where an assistant message has
        tool_calls without a matching tool reply for each id, so this keeps the
        history valid when execution is interrupted partway through.
        """
        # 收集所有已经有回复的 tool_call_id
        answered = set()
        for m in self.messages:
            if m.get("role") == "tool":
                answered.add(m.get("tool_call_id"))
        for tc in tool_calls:
            if tc.id not in answered:
                self.messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": "[interrupted]",
                })

    def reset(self):
        """Clear conversation history."""
        self.messages.clear()
        # a user-visible reset must not leak the dead conversation's checklist
        # into the next system prompt
        todo = self._tool_by_name.get("todo_write")
        if isinstance(todo, TodoWriteTool):
            todo._tasks = []
