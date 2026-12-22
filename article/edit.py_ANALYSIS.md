# edit.py 逐行代码详解

**源文件**：`corecoder/tools/edit.py`
**总行数**：117 行
**职责**：通过"精确字符串唯一匹配"实现安全的文件编辑（Claude Code 的核心创新）

---

## 目录

- [文件头 docstring（L1-L7）](#文件头-docstringl1-l7)
- [Imports（L9-L16）](#importsl9-l16)
- [模块级变量（L19）](#模块级变量l19)
- [EditFileTool 类属性（L22-L46）](#editfiletool-类属性l22-l46)
- [execute() 方法逐行解析（L48-L101）](#execute-方法逐行解析l48-l101)
- [_unified_diff() 辅助函数（L104-L117）](#_unified_diff-辅助函数l104-l117)
- [整体执行流程时序图](#整体执行流程时序图)
- [关键设计决策总结](#关键设计决策总结)

---

## 文件头 docstring（L1-L7）

### L1

```python
"""Search-and-replace file editing (Claude Code's key innovation).
```

多行注释（docstring）开始。CoreCoder 继承了 Claude Code 的关键设计：**用字符串替换代替行号 patch**。

### L2

```python

```

docstring 内的空行。

### L3-L6

```python
The core idea: instead of sending whole-file rewrites or line-number patches,
the LLM specifies an *exact* substring to find and its replacement. The
substring must appear exactly once in the file, which eliminates ambiguity
and makes edits safe and reviewable.
```

**设计动机**对比：

| 旧方案 | 问题 |
|---|---|
| LLM 重写整个文件 | 容易改错其他地方（比如缩进、import 顺序） |
| 行号 patch（"改第 42 行"） | LLM 数错行号就全错；文件变动后行号漂移 |

**edit_file 的方案**：
- LLM 给一段**精确的 old_string**（比如包含上下 3 行）
- 再给 **new_string**
- Agent 检查 old_string 在文件里**必须只出现一次** → 替换 → 生成 diff

### L7

```python
"""
```

docstring 结束。

---

## Imports（L9-L16）

### L9

```python
import difflib
```

**Python 标准库**。提供 `unified_diff()` 函数，用于生成类似 `git diff` 的统一格式补丁。最终 `edit_file` 会把这个 diff 返回给 LLM 和用户。

### L10

```python
import os
```

**Python 标准库**。跨平台文件路径处理。这里用来获取系统默认换行符（`os.linesep`）。

### L11

```python
from pathlib import Path
```

**Python 标准库**（Python 3.4+）。面向对象的路径处理类。比 `os.path.join("/tmp", x)` 更优雅——支持链式调用、路径解析、文件操作等。

### L12

```python
from typing import ClassVar
```

**Python 标准库**（Python 3.5+）。类型注解专用。`ClassVar[T]` 表示这个属性是**类级别共享的**，不是实例的。用于区分"所有实例都用同一份 JSON Schema"（类属性）和"每个实例有自己独立状态"（实例属性）。

**语法解释**：

```python
# 有 ClassVar —— 这个 dict 是类共享的，修改会影响所有实例
parameters: ClassVar[dict] = {"type": "object", ...}

# 没有 ClassVar —— 每次 __init__ 都会创建新的 dict
self.parameters: dict = {"type": "object", ...}
```

### L14-L15

```python
from ..checkpoints import record as _record_checkpoint
from ..checkpoints import wrote as _record_write
```

**相对导入**。`..` 表示**上一级包**（`corecoder.checkpoints`），因为 edit.py 在 `corecoder/tools/` 子目录下。导入了两个函数并重命名（`as` 别名）：
- `record` → `_record_checkpoint`：写入前保存文件原始字节（供 /undo 使用）
- `wrote` → `_record_write`：写入后保存新内容的字节

**语法解释**：下划线前缀 `_` 是 Python 私有惯例——表示这些函数只在本文件内部使用，不打算暴露给外部 API。

### L16

```python
from .base import Tool
```

**相对导入**。`.` 表示**当前包**（`corecoder.tools.base`）。导入了 Tool 抽象基类——EditFileTool 继承它。

---

## 模块级变量（L19）

### L18-L19

```python
# track files changed this session for /diff
_changed_files: set[str] = set()
```

**全局（模块级）变量**，一个集合。记录当前会话中所有被 edit_file 修改过的文件绝对路径。供 CLI 里的 `/diff` 命令使用——知道"改了哪些文件"才能显示 diff。

**语法解释**：
- `set[str]` 是 Python 3.9+ 的泛型集合写法，表示"元素都是 str 的 set"
- 这是**模块级变量**——整个 Python 进程里只有一份。多次调用 `edit_file` 都往同一个 set 里 add
- 这个 set 同时也被 `write_file` 修改（write.py 里也会 add 到 `_changed_files`）

---

## EditFileTool 类属性（L22-L46）

### L22

```python
class EditFileTool(Tool):
```

定义 EditFileTool 类，继承自 Tool 抽象基类（`base.py`）。继承 Tool 的好处：
- 自动获得 `schema()` 方法（把 name/description/parameters 拼成 function calling JSON）
- 继承 `execute()` 抽象方法签名，`inspect.signature().bind()` 参数校验能正常工作

### L23

```python
    name = "edit_file"
```

**类属性**。工具的唯一标识符。Agent 循环里通过 `self._tool_by_name["edit_file"]` O(1) 查找实例。必须和 LLM function calling schema 里的 `name` 完全一致。

### L24-L28

```python
    description = (
        "Edit a file by replacing an exact string match. "
        "old_string must appear exactly once in the file for safety. "
        "Include enough surrounding context to ensure uniqueness."
    )
```

**类属性**。告诉 LLM 这个工具是干嘛的。LLM 调 function calling 前会读到所有工具的 description，用来决定"我现在该调哪个工具"。

**括号里的多行字符串**：Python 允许在括号里写多行字符串自动拼接——不用加 `+` 或反斜杠续行。等价于：

```python
description = "Edit a file by replacing an exact string match. old_string must appear exactly once in the file for safety. Include enough surrounding context to ensure uniqueness."
```

### L29-L46

```python
    parameters: ClassVar[dict] = {
        "type": "object",
        "properties": {
            "file_path": {
                "type": "string",
                "description": "Path to the file to edit",
            },
            "old_string": {
                "type": "string",
                "description": "Exact text to find (must be unique in file)",
            },
            "new_string": {
                "type": "string",
                "description": "Replacement text",
            },
        },
        "required": ["file_path", "old_string", "new_string"],
    }
```

**类属性 + ClassVar 类型注解**。这是 **JSON Schema 格式**——function calling 协议要求 LLM 严格按这个 schema 生成 tool call 参数。

**schema 结构**：

```
parameters = {
    "type": "object",              ← 整体是个对象（dict）
    "properties": {               ← 对象的每个字段
        "file_path": {"type": "string", ...},
        "old_string": {"type": "string", ...},
        "new_string": {"type": "string", ...},
    },
    "required": ["file_path", "old_string", "new_string"],  ← 三个都是必填
}
```

**为什么用 ClassVar**？因为 schema 是静态定义——所有 EditFileTool 实例共享同一份 parameters dict，不需要每个实例独立创建。

---

## execute() 方法逐行解析（L48-L101）

这是 edit.py 的核心——64 行完成：读取 → 换行符归一化 → 唯一性检查 → checkpoint → 写回 → 生成 diff。

### L48

```python
    def execute(self, file_path: str, old_string: str, new_string: str) -> str:
```

方法定义。三个参数都是 `str` 类型，返回 `str`（要么是 `"Edited xxx\n<diff>"`，要么是 `"Error: xxx"`）。

### L49

```python
        from .base import FILE_MUTATION_LOCK
```

**函数内延迟 import**。从 `tools/base.py` 导入一个 threading.Lock 对象。放在函数内部而不是模块开头，因为只有 execute() 需要它——避免循环 import 或让不关心锁的代码也依赖它。

### L51-L52

```python
        try:
            with FILE_MUTATION_LOCK:
```

开始 try 块 + 进入上下文管理器。`FILE_MUTATION_LOCK` 是一个 `threading.Lock`，用来保证**同一时间只有一个线程在改文件**（线程安全）。

**语法解释 —— with 语句（上下文管理器）**：

```python
with FILE_MUTATION_LOCK:
    # ... 执行文件操作 ...
```

等价于：

```python
FILE_MUTATION_LOCK.acquire()    # 加锁，其他线程在这等待
try:
    # ... 执行文件操作 ...
finally:
    FILE_MUTATION_LOCK.release()   # 无论成功还是异常都释放锁
```

多 tool call 并行执行时（`_exec_tools_parallel`），多个 bash/edit/write 可能同时想改文件。这个锁确保不会出现"两个线程同时写同一个文件导致内容损坏"。

### L53

```python
                p = Path(file_path).expanduser().resolve()
```

**Path 对象链式调用**。三步：

1. `Path(file_path)` — 把字符串路径转成 Path 对象
2. `.expanduser()` — 把 `~` 展开成 `/Users/dujiaqi`（绝对路径）
3. `.resolve()` — 解析符号链接（symlink），拿到真正的物理路径

**例子**：

```python
Path("~/Desktop/../etc/passwd").expanduser().resolve()
# → Path("/Users/dujiaqi/etc/passwd")  （~ → /Users/dujiaqi，../ → 回溯）
```

### L54-L55

```python
                if not p.exists():
                    return f"Error: {file_path} not found"
```

路径不存在 → 直接返回错误字符串（L160 层的"工具自己返回错误"模式，不抛异常）。`p.exists()` 是 Path 对象的方法。

### L57-L62

```python
                try:
                    # newline="" reads the file's own line endings, untranslated
                    with p.open(encoding="utf-8", newline="") as f:
                        raw = f.read()
                except UnicodeDecodeError:
                    return f"Error: {file_path} is not a UTF-8 text file (edit_file only edits text files)"
```

**打开文件 + 处理编码错误**：

- `p.open(encoding="utf-8")` — 以 UTF-8 编码打开。非 UTF-8 文件（图片、二进制）会触发 UnicodeDecodeError
- `newline=""` — 关键参数！让 Python **不要**自动把 `\r\n` 转成 `\n`。保留文件原始换行符，后面自己处理
- `f.read()` — 一次性读完整文件（edit_file 假设文件不大——几 KB 到几 MB 都行）
- 外层 try-except 捕获 UnicodeDecodeError → 返回友好错误

### L63-L64

```python
                # match on LF text, as read_file shows it, then write back the
                # file's most common line ending instead of the platform's
```

注释。解释接下来的换行符处理策略：**匹配时统一成 `\n`，写回时恢复原文件最常用的换行符**。

### L65

```python
                crlf = raw.count("\r\n")
```

统计 CRLF（Windows 换行符）出现次数。`raw` 是原始字节字符串，还没做任何换行符处理。

### L66

```python
                counts = {"\n": raw.count("\n") - crlf, "\r\n": crlf, "\r": raw.count("\r") - crlf}
```

构建一个字典，分别统计三种换行符的**真实**出现次数：

| key | 计算方式 | 含义 |
|---|---|---|
| `"\n"` | `raw.count("\n") - crlf` | 单独的 LF 次数。总 `\n` 里减去 CRLF 里的（因为 CRLF 里的 `\n` 也会被 `count("\n")` 算进去） |
| `"\r\n"` | `crlf` | CRLF 次数 |
| `"\r"` | `raw.count("\r") - crlf` | 单独的 CR 次数（Mac 经典换行，现在很少见） |

### L67

```python
                eol = max(counts, key=counts.get) if any(counts.values()) else os.linesep
```

**找出最常用的换行符**。

`max(counts, key=counts.get)` — 这是 Python 的经典写法：
- `counts` 是 `{"\n": 42, "\r\n": 0, "\r": 0}` 这样的字典
- `counts.get` 是一个方法引用（callable）
- `max(dict, key=dict.get)` 等价于"找字典里 value 最大的那个 key"

```python
# 例子
counts = {"\n": 42, "\r\n": 0, "\r": 1}
max(counts, key=counts.get)  # → "\n"（42 最大）
```

`if any(counts.values())` — 边界检查。如果文件是单行（0 个换行符），counts 全是 0 → 用系统默认 `os.linesep`。

### L68-L70

```python
                content = raw.replace("\r\n", "\n").replace("\r", "\n")
                old_string = old_string.replace("\r\n", "\n")
                new_string = new_string.replace("\r\n", "\n")
```

**三行统一换行符到 LF**：
- 文件内容 `raw` 统一成 `content`（只含 `\n`）
- LLM 传入的 `old_string` 和 `new_string` 也统一成 `\n`
- 这样无论文件原本用什么换行符，匹配时都不会因为 `\r\n` vs `\n` 而失败

### L71

```python
                occurrences = content.count(old_string)
```

**核心检查**：old_string 在 content 里出现了几次？`.count()` 返回非负整数。

### L73-L78

```python
                if occurrences == 0:
                    preview = content[:500] + ("..." if len(content) > 500 else "")
                    return (
                        f"Error: old_string not found in {file_path}.\n"
                        f"File starts with:\n{preview}"
                    )
```

**case 1：没找到** → 返回错误 + 文件开头 500 字预览。

**复杂语法** — `("..." if len(content) > 500 else "")`：

Python 三元表达式（也叫条件表达式）：`A if 条件 else B`。等价于其他语言的 `条件 ? A : B`。

```python
# 如果 content 超过 500 字，preview 后面加 "..."
# 否则不加
preview = content[:500] + ("..." if len(content) > 500 else "")
```

f-string 里的 `\n` — 在 f-string 中直接写 `\n` 会被解释成换行符（Python 3.12+），旧版本需要用 `chr(10)` 或 `"""..."""` 多行字符串。CoreCoder 依赖 Python 3.11+，直接用 `\n`。

### L79-L83

```python
                if occurrences > 1:
                    return (
                        f"Error: old_string appears {occurrences} times in {file_path}. "
                        f"Include more surrounding lines to make it unique."
                    )
```

**case 2：找到了多次** → 拒绝并提示"多给点上下文让它唯一"。

这就是 edit_file 的核心安全机制——**唯一性检查**。返回的错误文本告诉 LLM "old_string 在文件里出现了 N 次，加点周围行让它独一无二"。LLM 读到后应该重新 read_file 拿到更长的上下文，再 edit。

### L85

```python
                new_content = content.replace(old_string, new_string, 1)
```

**case 3：唯一性通过** → 执行替换。`.replace(old, new, 1)` 的第三个参数 `1` 是最大替换次数——即使 count 里明明只有 1 次，写 1 也是防御性编程，避免未来改了唯一性检查但忘了限制 replace 次数。

### L86-L89

```python
                if "\n" in old_string + new_string:
                    out = new_content.replace("\n", eol)
                else:  # one-line edit: every other byte stays as it was
                    out = raw.replace(old_string, new_string, 1)
```

**换行符恢复的精妙逻辑**：

| old/new 情况 | 用哪种内容 | 原因 |
|---|---|---|
| old 或 new 里有 `\n`（多行编辑） | `new_content` 先统一 LF，再 `.replace("\n", eol)` 恢复原文件最常用换行符 | 多行编辑后换行符对齐原文件 |
| old 和 new 都没有 `\n`（单行编辑） | 直接 `raw.replace(old_string, new_string, 1)` 用原始字节替换 | 单行替换不动换行符，其他字节保持原样 |

### L90

```python
                _record_checkpoint(p)
```

**写入前保存 checkpoint**。调 checkpoints.py 的 `record()` 函数——把文件的当前字节备份到内存。供 `/undo` 恢复原始内容。

### L91-L92

```python
                with p.open("w", encoding="utf-8", newline="") as f:
                    f.write(out)
```

**写回文件**。
- `"w"` — 写模式（清空后重写）
- `encoding="utf-8"` — 用 UTF-8 编码
- `newline=""` — 不做自动换行符转换，原样写入 `out` 里的 `\r\n` 或 `\r`

### L93

```python
                _record_write(p, p.read_bytes())
```

**写入后保存 checkpoint**。调 `wrote()` — 记录"文件变成了什么"，供 `/undo` 检测"文件内容是否与上次 edit 一致（可能被用户手动改过）"。

### L94

```python
                _changed_files.add(str(p))
```

把这个文件的路径（str 形式）加到模块级 `_changed_files` set 里。

### L96-L98

```python
            # generate a unified diff so the user/LLM can see exactly what changed
            diff = _unified_diff(content, new_content, str(p))
            return f"Edited {file_path}\n{diff}"
```

**生成 diff 并返回**。注意这两行在 `with FILE_MUTATION_LOCK:` 的上下文**外面**——锁释放后才生成 diff（不阻塞其他线程）。

返回格式：

```
Edited corecoder/agent.py
--- a/corecoder/agent.py
+++ b/corecoder/agent.py
@@ -42,7 +42,7 @@ class Agent:
-        self.max_rounds = 50
+        self.max_rounds = 100
```

### L99-L101

```python
        except Exception as e:  # noqa: BLE001
            # boundary: the agent gets an error string, not a traceback
            return f"Error: {e}"
```

**最外层 try-except**。捕获所有没被内部 try-except 处理的异常（比如 `PermissionError`、`IsADirectoryError`）。# noqa: BLE001 是 ruff lint 注释，抑制"不要用宽泛 Exception"的警告——因为 edit_file 被要求永远返回字符串，不能抛异常到 Agent 循环里。

---

## _unified_diff 辅助函数（L104-L117）

### L104

```python
def _unified_diff(old: str, new: str, filename: str, context: int = 3) -> str:
```

辅助函数。私有惯例（下划线开头）。参数类型注解：old 和 new 是修改前后的文件内容字符串，filename 用来标 diff 头部，context 是统一 diff 的上下文行数（默认 3）。

### L105

```python
    """Generate a compact unified diff between old and new file content."""
```

docstring。

### L106-L107

```python
    old_lines = old.splitlines(keepends=True)
    new_lines = new.splitlines(keepends=True)
```

**把字符串按行切成列表**。`keepends=True` 是关键参数——保留每行末尾的换行符（`\n` 或 `\r\n`）。这样 difflib 才能正确检测哪些行变了。

```python
# 例子
"hello\nworld\n".splitlines(keepends=True)
# → ["hello\n", "world\n"]
"hello\nworld\n".splitlines(keepends=False)
# → ["hello", "world"]  丢失了换行符信息
```

### L108-L112

```python
    diff = difflib.unified_diff(
        old_lines, new_lines,
        fromfile=f"a/{filename}", tofile=f"b/{filename}",
        n=context,
    )
```

调用标准库生成统一 diff。参数：
- `old_lines, new_lines` — 两个行列表
- `fromfile, tofile` — diff 头部显示的文件名（Git diff 风格：a/ 和 b/ 前缀）
- `n=3` — 每个修改块前后显示 3 行上下文

返回的 `diff` 是一个**生成器对象**（lazy），还没计算实际内容。

### L113

```python
    result = "".join(diff)
```

**把生成器消耗成一个完整字符串**。`"".join(generator)` 是 Python 的高效字符串拼接方式。

### L114-L116

```python
    # truncate enormous diffs
    if len(result) > 3000:
        result = result[:2500] + "\n... (diff truncated)\n"
```

**diff 截断**。如果 diff 超过 3000 字符（意味着大文件被大幅改动），截到 2500 字符后加省略号。防止 LLM 收到巨大 diff 占满 context window。

### L117

```python
    return result
```

返回最终 diff 字符串。

---

## 整体执行流程时序图

```
Agent 循环调 edit_file.execute(file_path, old_string, new_string)
    │
    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ FILE_MUTATION_LOCK.acquire()  加锁                                       │
│     │                                                                    │
│     ├─ Path(file_path).expanduser().resolve()  路径解析                  │
│     ├─ p.exists()  存在？ ──否──→ return "Error: not found"              │
│     │                                                                    │
│     ├─ p.open(encoding="utf-8", newline="")  读文件                      │
│     │     │                                                              │
│     │     └─ UnicodeDecodeError? ──是──→ return "Error: not UTF-8"       │
│     │                                                                    │
│     ├─ 换行符检测 + 统一到 LF                                            │
│     │     crlf = raw.count("\r\n")                                       │
│     │     counts = {LF, CRLF, CR}                                        │
│     │     eol = max(counts, key=counts.get)  原文件最常用换行             │
│     │     content = raw.replace("\r\n", "\n").replace("\r", "\n")        │
│     │                                                                    │
│     ├─ old_string 在 content 里出现几次？                                │
│     │     occurrences = 0 ──→ return "Error: not found + 预览"           │
│     │     occurrences > 1 ──→ return "Error: appears N times"             │
│     │                                                                    │
│     ├─ 唯一性通过 → content.replace(old_string, new_string, 1)           │
│     │                                                                    │
│     ├─ 换行符恢复                                                        │
│     │     old/new 有 \n → new_content 统一 LF 后 replace("\n", eol)      │
│     │     单行替换       → raw.replace(old_string, new_string, 1)        │
│     │                                                                    │
│     ├─ _record_checkpoint(p)  保存原始字节（供 /undo）                   │
│     ├─ p.open("w").write(out)  写回文件                                  │
│     ├─ _record_write(p, p.read_bytes())  保存新字节（供 /undo 检测）     │
│     ├─ _changed_files.add(str(p))  记录修改                              │
│     │                                                                    │
│ FILE_MUTATION_LOCK.release()  释放锁                                     │
│     │                                                                    │
│     ├─ _unified_diff(content, new_content, filename)  生成 diff          │
│     │     splitlines(keepends=True) → difflib.unified_diff → join        │
│     │     diff > 3000 字符？ → 截断到 2500                              │
│     │                                                                    │
│     └─ return f"Edited {file_path}\n{diff}"                              │
│                                                                          │
│ （最外层 except Exception）                                             │
│     └─ return f"Error: {e}"  兜底                                        │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 关键设计决策总结

| # | 决策 | 源码位置 | 为什么这么做 |
|---|---|---|---|
| 1 | 唯一性检查（必须出现 1 次） | L71-L83 | 行号会漂移、整文件重写会引入无关改动。字符串匹配 + 唯一性 = 最安全 |
| 2 | 换行符保留原文件格式 | L65-L89 | 避免把 Windows CRLF 项目的文件误改成 LF（CI 可能会 complain） |
| 3 | FILE_MUTATION_LOCK | L49/L52 | 多 tool call 并行时的线程安全。一个线程在写文件，其他线程等锁 |
| 4 | checkpoint 前后双写 | L90/L93 | 写入前备份原始内容，写入后记录新内容。/undo 能检测"文件是否被手动改过" |
| 5 | diff 截断 | L115-L116 | 大 diff 会占满 context window，LLM 没法继续推理 |
| 6 | 最外层宽泛 Exception | L99 | 契约：edit_file 永远返回字符串。让 Agent 循环能把任何错误当 text 反馈给 LLM |
| 7 | 函数内延迟 import FILE_MUTATION_LOCK | L49 | 避免循环 import，让不关心锁的模块也能 import EditFileTool |

---

## 语法小抄（本文件出现的高级 Python）

| 语法 | 位置 | 含义 |
|---|---|---|
| `ClassVar[T]` | L29 | 类型注解：这是类级别共享属性，不是实例的 |
| `with ...:` | L52, L59, L91 | 上下文管理器，自动 acquire/release 锁或 open/close 文件 |
| `Path(x).expanduser().resolve()` | L53 | Path 链式调用：展开 `~` + 解析符号链接拿真实路径 |
| `max(dict, key=dict.get)` | L67 | 找字典里 value 最大的 key |
| `A if cond else B` | L74, L115 | Python 三元表达式 |
| `"".join(generator)` | L113 | 把生成器消耗成一个字符串，高效拼接 |
| `.splitlines(keepends=True)` | L106 | 按行切分字符串，保留换行符 |
| `.replace(old, new, 1)` | L85 | 第三个参数是最大替换次数（可选，默认全部） |
| `f"..." + f"..."` | L75-L78 | 两个 f-string 自动拼接（括号内隐式拼接） |
