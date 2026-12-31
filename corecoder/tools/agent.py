"""Sub-agent spawning (inspired by Claude Code's AgentTool, 1397 lines).

The idea: for complex sub-tasks, spawn an independent agent with its own
conversation history and tool access. This lets the main agent delegate
work like "go research this codebase and report back" without polluting
its own context window.

A named task list fans out a small team concurrently without sharing
message history or checklist state between its workers.
"""

import concurrent.futures
import copy
from typing import ClassVar

from .base import Tool

_MAX_TEAM_SIZE = 8


class AgentTool(Tool):
    name = "agent"
    description = (
        "Spawn a sub-agent to handle a complex sub-task independently. "
        "The sub-agent has its own context and tool access. Use this for: "
        "researching a codebase, implementing a multi-step change in isolation, "
        "or any task that would benefit from a fresh context window. "
        "For independent work, pass named tasks to run a small team concurrently."
    )
    parameters: ClassVar[dict] = {
        "type": "object",
        "properties": {
            "task": {
                "type": "string",
                "description": "What one sub-agent should accomplish",
            },
            "mode": {
                "type": "string",
                "description": "Default worker capabilities: coder keeps the parent tools, research allows only read-only tools",
                "enum": ["coder", "research"],
                "default": "coder",
            },
            "tasks": {
                "type": "array",
                "description": "Independent tasks to run concurrently and report in input order",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {
                            "type": "string",
                            "description": "Worker role shown in the combined report",
                        },
                        "task": {
                            "type": "string",
                            "description": "What this worker should accomplish",
                        },
                        "mode": {
                            "type": "string",
                            "description": "Worker capabilities, overriding the team default",
                            "enum": ["coder", "research"],
                        },
                        "depends_on": {
                            "type": "array",
                            "description": "Worker names that must finish successfully before this worker starts",
                            "items": {"type": "string"},
                        },
                    },
                    "required": ["task"],
                },
                "minItems": 1,
                "maxItems": _MAX_TEAM_SIZE,
            },
        },
        "required": [],
        "anyOf": [{"required": ["task"]}, {"required": ["tasks"]}],
    }

    # set by Agent.__init__ after construction
    _parent_agent = None

    def _new_subagent(self, mode="coder"):
        # import here to avoid circular dep
        from ..agent import Agent
        from ..permissions import Permission
        from .todo import TodoWriteTool

        parent = self._parent_agent
        tools = []
        for original in parent.tools:
            if original.name == "agent":
                continue  #  子 agent 构造时，工具列表里没有 AgentTool，这段循环空转，子 agent 永远拿不到"开分身"的入口。
            if mode == "research" and original.name not in Permission.READ_ONLY:
                continue
            tool = copy.copy(original)
            if isinstance(tool, TodoWriteTool):
                tool._tasks = []
            tools.append(tool)
        return Agent(
            llm=parent.llm,
            tools=tools,
            max_context_tokens=parent.context.max_tokens,
            max_rounds=20,
            # the sub-agent answers to the same consent layer and hooks as the parent
            permission=parent.permission,
            hooks=parent.hooks,
        )

    def _dependency_waves(self, work: list[dict]) -> list[list[dict]]:
        print(f"  [Agent._dependency_waves] 拆波入参: {[item['name'] for item in work]}")
        by_name = {}
        for item in work:
            name = item["name"]
            if name in by_name:
                raise ValueError(f"duplicate worker name {name!r}")
            by_name[name] = item
        for item in work:
            #dependencies 不一定合法：故会有下面的校验
            dependencies = item.get("depends_on", [])
            # 验证 dependencies 列表：每个元素必须是非空字符串
            valid_deps = []
            if isinstance(dependencies, list):
                for dependency in dependencies:
                    if not isinstance(dependency, str):
                        raise ValueError(f"worker {item['name']!r} has an invalid depends_on list")
                    if not dependency.strip():
                        raise ValueError(f"worker {item['name']!r} has an invalid depends_on list")
                    valid_deps.append(dependency.strip())
            else:
                raise ValueError(f"worker {item['name']!r} has an invalid depends_on list")
            # 将已经校验ok的dependency_on重新赋值，确保是合法的
            item["depends_on"] = valid_deps
            for dependency in item["depends_on"]:
                if dependency == item["name"]:
                    raise ValueError(f"worker {item['name']!r} depends on itself")
                if dependency not in by_name:
                # 名字 str在字典能通过？
                    raise ValueError(f"worker {item['name']!r} depends on unknown worker {dependency!r}")

        pending = work[:]
        completed = set()
        waves = []  # 输出：分好的波次
        while pending:
            # 找出所有依赖已完成 /  上游无依赖的的 worker
            ready = []
            for item in pending:
                all_deps_done = True
                # `depends_on = []` → 循环执行 0 次，于是直接进入：第152行
                for name in item["depends_on"]:
                    if name not in completed:
                        all_deps_done = False
                        break
                if all_deps_done:
                    ready.append(item)
                # 检测循环依赖
            if not ready:
                # 如果某一轮`ready` 为空，意味着worker 至少出现互相依赖——你依赖我、我依赖你，谁都等不到对方先完成，形成闭环。
                #如果无环，ready 必非空；现在 ready 空了，所以一定有环
                raise ValueError("worker dependency cycle detected")
            waves.append(ready)

            for item in ready:
                completed.add(item["name"])

            ready_names = set()
            for item in ready:
                ready_names.add(item["name"])
            new_pending = []
            for item in pending:
                if item["name"] not in ready_names:
                    new_pending.append(item)
            pending = new_pending
        print(f"  [Agent._dependency_waves] 拆波完成: {len(waves)} 波, 每波={[[i['name'] for i in w] for w in waves]}")
        return waves

    def _run_one(self, item: dict, cwd: str | None, dependency_reports: dict | None = None) -> str:
        # Each worker gets the session cwd without leaking its own cd back.
        from .bash import get_tracked_cwd, set_tracked_cwd

        print(f"  [Agent._run_one] worker={item.get('name')}  cwd={cwd}  mode={item.get('mode', 'coder')}")
        previous = get_tracked_cwd()
        print(f"  [Agent._run_one] 线程原 cwd={previous!r}, 注入会话 cwd={cwd!r}")
        try:
            set_tracked_cwd(cwd)
            name = item.get("name")
            # 如果有名字就加身份前缀，否则直接用任务文本
            if name is None:
                prompt = item["task"]
            else:
                prompt = f"You are {name}.\n\n{item['task']}"
            if dependency_reports:
                # 把上游 worker 的报告拼进 prompt
                upstream_parts = []
                for dependency, report in dependency_reports.items():
                    upstream_parts.append(f"### {dependency}\n{report}")
                prompt += "\n\nCompleted upstream reports:\n" + "\n\n".join(upstream_parts)
            print(f"  [Agent._run_one] prompt 长度={len(prompt)}, 前80字符={prompt!r:.80}")

            result = self._new_subagent(item.get("mode", "coder")).chat(prompt)
            print(f"  [Agent._run_one] 子 agent 返回结果长度={len(result)}")
            if len(result) > 5000:
                result = result[:4500] + "\n... (sub-agent output truncated)"
                print(f"  [Agent._run_one] 结果超 5000 字, 截断为 4500 字 + 提示语")
            return result
        except Exception as e:  # noqa: BLE001
            print(f"  [Agent._run_one] worker={item.get('name')} 异常: {type(e).__name__}: {e}")
            return f"Sub-agent error: {e}"
        finally:
            set_tracked_cwd(previous)
            print(f"  [Agent._run_one] 恢复线程原 cwd={previous!r}")

    def execute(self, task: str | None = None, tasks: list[dict] | None = None, mode: str = "coder") -> str:
        print(f"  [Agent.execute] 入参: task={task!r:.60}  tasks={tasks!r:.600}\n mode={mode}")
        if self._parent_agent is None:
            print(f"  [Agent.execute] _parent_agent is None, 返回错误")
            return "Error: agent tool not initialized (no parent agent)"

        # task 和 tasks 必须且只能给一个：两者都为 None，或两者都不为 None，都是非法
        task_is_none = task is None
        tasks_is_none = tasks is None
        if task_is_none == tasks_is_none:
            print(f"  [Agent.execute] task/tasks 二选一校验失败: task_is_none={task_is_none} tasks_is_none={tasks_is_none}")
            return "Error: provide exactly one of 'task' or 'tasks'"

        if not isinstance(mode, str):
            print(f"  [Agent.execute] mode 不是字符串: {mode!r}")
            return f"Error: invalid mode {mode!r}; expected 'coder' or 'research'"
        if mode not in {"coder", "research"}:
            print(f"  [Agent.execute] mode 非法: {mode!r}")
            return f"Error: invalid mode {mode!r}; expected 'coder' or 'research'"

        if task is not None:
            if not isinstance(task, str):
                print(f"  [Agent.execute] task 不是字符串: {type(task).__name__}")
                return "Error: task must be a non-empty string"
            if not task.strip():
                print(f"  [Agent.execute] task 是空字符串")
                return "Error: task must be a non-empty string"
            work = [{"task": task, "mode": mode}]
        else:
            if not isinstance(tasks, list):
                print(f"  [Agent.execute] tasks 不是列表: {type(tasks).__name__}")
                return f"Error: tasks must contain 1 to {_MAX_TEAM_SIZE} workers"
            if len(tasks) < 1:
                print(f"  [Agent.execute] tasks 列表为空")
                return f"Error: tasks must contain 1 to {_MAX_TEAM_SIZE} workers"
            if len(tasks) > _MAX_TEAM_SIZE:
                print(f"  [Agent.execute] tasks 超过上限: {len(tasks)} > {_MAX_TEAM_SIZE}")
                return f"Error: tasks must contain 1 to {_MAX_TEAM_SIZE} workers"
            work = []
            for i, item in enumerate(tasks, 1):
                # 如果 item 不是 dict 就当 None 处理
                if isinstance(item, dict):
                    prompt = item.get("task")
                    name = item.get("name")
                    worker_mode = item.get("mode", mode)
                else:
                    prompt = None
                    name = None
                    worker_mode = None
                if not isinstance(prompt, str):
                    print(f"  [Agent.execute] task {i} 的 task 不是字符串: {type(prompt).__name__}")
                    return f"Error: task {i} needs a non-empty 'task' string"
                if not prompt.strip():
                    print(f"  [Agent.execute] task {i} 的 task 是空字符串")
                    return f"Error: task {i} needs a non-empty 'task' string"
                if name is not None:
                    if not isinstance(name, str):
                        print(f"  [Agent.execute] task {i} 的 name 不是字符串: {type(name).__name__}")
                        return f"Error: task {i} needs a non-empty 'name' when provided"
                    if not name.strip():
                        print(f"  [Agent.execute] task {i} 的 name 是空字符串")
                        return f"Error: task {i} needs a non-empty 'name' when provided"
                if not isinstance(worker_mode, str):
                    print(f"  [Agent.execute] task {i} 的 mode 不是字符串: {type(worker_mode).__name__}")
                    return f"Error: task {i} has invalid mode {worker_mode!r}; expected 'coder' or 'research'"
                if worker_mode not in {"coder", "research"}:
                    print(f"  [Agent.execute] task {i} 的 mode 非法: {worker_mode!r}")
                    return f"Error: task {i} has invalid mode {worker_mode!r}; expected 'coder' or 'research'"
                # 如果没给名字就自动编号
                if name is not None:
                    final_name = name.strip()
                else:
                    final_name = f"agent-{i}"
                work.append(
                    {
                        "task": prompt,
                        "name": final_name,
                        "depends_on": item.get("depends_on", []),
                        "mode": worker_mode,
                    }
                )

        from .bash import get_tracked_cwd

        cwd = get_tracked_cwd()
        print(f"  [Agent.execute] 会话 cwd={cwd!r}, 准备启动 {len(work)} 个 worker")

        if task is not None:
            result = self._run_one(work[0], cwd)
            if result.startswith("Sub-agent error:"):
                print(f"  [Agent.execute] 单 worker 失败, 直接返回错误")
                return result
            print(f"  [Agent.execute] 单 worker 成功, 返回 [Sub-agent completed] 包装结果")
            return f"[Sub-agent completed]\n{result}"

        try:
            waves = self._dependency_waves(work)
        except ValueError as e:
            print(f"  [Agent.execute] 依赖拆波失败: {e}")
            return f"Error: {e}"

        results = {}
        for wave in waves:
            print(f"  [Agent.execute] 当前波: {[item['name'] for item in wave]}")
            ready = []
            for item in wave:
                # 检查是否有上游 worker 失败了
                failed_dependency = None
                for dependency in item["depends_on"]:
                    dep_result = results[dependency]
                    if dep_result.startswith("Sub-agent error:"):
                        failed_dependency = dependency
                        break
                    if dep_result.startswith("Sub-agent skipped:"):
                        failed_dependency = dependency
                        break
                if failed_dependency is not None:
                    print(f"  [Agent.execute] worker={item['name']} 上游 {failed_dependency!r} 失败, 跳过")
                    results[item["name"]] = f"Sub-agent skipped: dependency {failed_dependency!r} failed"
                else:
                    ready.append(item)
            if not ready:
                print(f"  [Agent.execute] 当前波没有可执行 worker, 继续下一波")
                continue

            # 把每个 worker 的上游报告准备好
            def run_worker(item):
                upstream_reports = {}
                for dependency in item["depends_on"]:
                    upstream_reports[dependency] = results[dependency]
                return self._run_one(item, cwd, upstream_reports)

            max_workers = min(4, len(ready))
            print(f"  [Agent.execute] 并行执行 {len(ready)} 个 worker, max_workers={max_workers}")
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
                completed = list(pool.map(run_worker, ready))

            # 按名字存结果
            for item, result in zip(ready, completed):
                results[item["name"]] = result
                print(f"  [Agent.execute] worker={item['name']} 完成, 结果长度={len(result)}")

        # 生成汇总报告
        reports = []
        for item in work:
            reports.append(f"### {item['name']}\n{results[item['name']]}")
        final_report = f"[Sub-agent team: {len(work)} reports]\n\n" + "\n\n".join(reports)
        print(f"  [Agent.execute] 汇总报告长度={len(final_report)}, 返回父上下文")
        return final_report
