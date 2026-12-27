import errno
import json
import signal
from types import SimpleNamespace

import pytest

from corecoder import session as session_module
from corecoder.session import load_session, save_session


def test_default_session_ids_do_not_collide(tmp_path, monkeypatch):
    monkeypatch.setattr(session_module, "SESSIONS_DIR", tmp_path)

    first_id = save_session([{"role": "user", "content": "first"}], "model-a")
    print(f"\n[测试1] 第一次存盘 → id={first_id!r}")
    second_id = save_session([{"role": "user", "content": "second"}], "model-b")
    print(f"[测试1] 第二次存盘 → id={second_id!r}")

    assert first_id != second_id
    loaded1 = load_session(first_id)
    print(f"[测试1] load({first_id!r}) → model={loaded1[1]!r}, 消息数={len(loaded1[0])}")
    loaded2 = load_session(second_id)
    print(f"[测试1] load({second_id!r}) → model={loaded2[1]!r}, 消息数={len(loaded2[0])}")
    assert load_session(first_id) == (
        [{"role": "user", "content": "first"}],
        "model-a",
    )
    assert load_session(second_id) == (
        [{"role": "user", "content": "second"}],
        "model-b",
    )


def test_failed_save_preserves_the_last_complete_session(tmp_path, monkeypatch):
    resource = pytest.importorskip("resource")
    monkeypatch.setattr(session_module, "SESSIONS_DIR", tmp_path)
    old_messages = [{"role": "user", "content": "previous conversation"}]
    sid = save_session(old_messages, "model-a", "keep")
    saved = tmp_path / f"{sid}.json"
    before = saved.read_bytes()
    print(f"\n[失败保存测试] 已写入基线快照 id={sid!r} 字节数={len(before)}")

    limits = resource.getrlimit(resource.RLIMIT_FSIZE)
    if limits[1] != resource.RLIM_INFINITY and limits[1] < 512:
        pytest.skip("hard file size limit is below the test threshold")
    handler = signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    try:
        resource.setrlimit(resource.RLIMIT_FSIZE, (512, limits[1]))
        with pytest.raises(OSError) as failed:
            save_session([{"role": "user", "content": "x" * 4096}], "model-b", sid)
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, limits)
        signal.signal(signal.SIGXFSZ, handler)

    assert failed.value.errno == errno.EFBIG
    print(f"[失败保存测试] 触发EFBIG({failed.value.errno}) 后，文件大小={len(saved.read_bytes())} (应仍={len(before)})")
    assert saved.read_bytes() == before
    assert load_session(sid) == (old_messages, "model-a")
    assert list(tmp_path.iterdir()) == [saved]


def test_successful_save_replaces_the_complete_session(tmp_path, monkeypatch):
    monkeypatch.setattr(session_module, "SESSIONS_DIR", tmp_path)
    sid = save_session([{"role": "user", "content": "before"}], "model-a", "keep")
    messages = [{"role": "user", "content": "第二次保存"}]
    print(f"\n[覆盖保存测试] 首次id={sid!r} 覆盖前文件数={len(list(tmp_path.iterdir()))}")
    assert save_session(messages, "model-b", sid) == sid
    print(f"[覆盖保存测试] 覆盖后load → model={load_session(sid)[1]!r} 文件数={len(list(tmp_path.iterdir()))}")
    assert load_session(sid) == (messages, "model-b")
    assert list(tmp_path.iterdir()) == [tmp_path / "keep.json"]


def test_session_id_path_traversal_is_neutralized(tmp_path, monkeypatch):
    monkeypatch.setattr(session_module, "SESSIONS_DIR", tmp_path)

    malicious = "../../etc/passwd"
    sid = save_session([{"role": "user", "content": "x"}], "m", malicious)
    print(f"\n[安全测试] 恶意输入={malicious!r} → 规范化后id={sid!r}")
    print(f"[安全测试] 实际落点={tmp_path / f'{sid}.json'}")

    assert sid == "passwd"
    assert (tmp_path / "passwd.json").exists()
    # the same traversal string round-trips through the parent-dir boundary check
    loaded = load_session(malicious)
    print(f"[安全测试] 再次用恶意字符串load({malicious!r}) → 成功读到model={loaded[1]!r}")
    assert load_session("../../etc/passwd") == ([{"role": "user", "content": "x"}], "m")


def test_session_id_absolute_path_is_stripped(tmp_path, monkeypatch):
    monkeypatch.setattr(session_module, "SESSIONS_DIR", tmp_path)

    sid = save_session([{"role": "user", "content": "x"}], "m", "/etc/shadow")
    print(f"\n[绝对路径测试] 输入='/etc/shadow' → 规范化id={sid!r}")
    assert sid == "shadow"
    assert (tmp_path / "shadow.json").exists()


def test_session_id_windows_backslash_is_stripped(tmp_path, monkeypatch):
    monkeypatch.setattr(session_module, "SESSIONS_DIR", tmp_path)

    sid = save_session([{"role": "user", "content": "x"}], "m", r"..\..\secret")
    print(f"\n[反斜杠测试] 输入='..\\..\\secret' → 规范化id={sid!r}")
    assert sid == "secret"


def test_session_id_length_is_capped(tmp_path, monkeypatch):
    monkeypatch.setattr(session_module, "SESSIONS_DIR", tmp_path)

    sid = save_session([{"role": "user", "content": "x"}], "m", "a" * 500)
    print(f"\n[长度截断测试] 输入500字符 → 截断后id长度={len(sid)} (上限100)")
    assert len(sid) <= 100
    assert (tmp_path / f"{sid}.json").exists()


def test_corrupt_session_file_returns_none(tmp_path, monkeypatch):
    monkeypatch.setattr(session_module, "SESSIONS_DIR", tmp_path)

    (tmp_path / "broken.json").write_text("{ not valid json", encoding="utf-8")
    print(f"\n[坏文件测试] 写入截断JSON: {{ not valid json")
    result = load_session("broken")
    print(f"[坏文件测试] load('broken') → {result!r}  (期望None=安静降级)")
    assert load_session("broken") is None


@pytest.mark.parametrize("record", ["[]", "null", "42", '\"hello\"'])
def test_non_object_session_file_returns_none(tmp_path, monkeypatch, record):
    monkeypatch.setattr(session_module, "SESSIONS_DIR", tmp_path)
    fixture = tmp_path / "not_a_session.json"
    fixture.write_text(record, encoding="utf-8")

    assert load_session("not_a_session") is None
    assert fixture.read_text(encoding="utf-8") == record


def test_session_roundtrips_unicode(tmp_path, monkeypatch):
    monkeypatch.setattr(session_module, "SESSIONS_DIR", tmp_path)

    msgs = [{"role": "user", "content": "请帮我修复这个 bug"}]
    sid = save_session(msgs, "model-zh")
    raw = (tmp_path / f"{sid}.json").read_bytes()
    print(f"\n[Unicode往返测试] 写入字节数={len(raw)} 含中文原文={'请帮我修复这个 bug'.encode() in raw}")
    assert "请帮我修复这个 bug".encode() in raw
    assert load_session(sid) == (msgs, "model-zh")


def test_invalid_utf8_session_file_returns_none(tmp_path, monkeypatch):
    monkeypatch.setattr(session_module, "SESSIONS_DIR", tmp_path)

    raw = b'{"id": "bad", "model": "m", "messages": [{"role": "user", "content": "\xe4\xb8'
    (tmp_path / "bad.json").write_bytes(raw)

    assert load_session("bad") is None


def test_invalid_utf8_session_is_skipped_in_listing(tmp_path, monkeypatch):
    monkeypatch.setattr(session_module, "SESSIONS_DIR", tmp_path)

    sid = save_session([{"role": "user", "content": "still here"}], "m")
    (tmp_path / "zz_corrupt.json").write_bytes(b'{"id": "\xff\xfe')

    ids = [s["id"] for s in session_module.list_sessions()]
    print(f"\n[坏文件列表过滤] 正常id={sid!r} 列表结果={ids} (应只保留1个)")
    assert sid in ids
    assert len(ids) == 1


@pytest.mark.parametrize("bad_fields", [
    {"messages": None},
    {"messages": [None]},
    {"messages": [{"content": "missing role"}]},
    {"model": 10},
    {"model": "  "},
])
def test_malformed_record_does_not_hide_valid_sessions(tmp_path, monkeypatch, bad_fields):
    monkeypatch.setattr(session_module, "SESSIONS_DIR", tmp_path)
    sid = save_session([{"role": "user", "content": "keep me"}], "m", "keep")
    broken = tmp_path / "zz_broken.json"
    original = json.dumps({"messages": [], "model": "m", **bad_fields})
    broken.write_text(original, encoding="utf-8")

    assert load_session("zz_broken") is None
    assert [s["id"] for s in session_module.list_sessions()] == [sid]
    assert broken.read_text(encoding="utf-8") == original


def test_catalog_uses_resumable_filename_not_old_embedded_id(tmp_path, monkeypatch):
    monkeypatch.setattr(session_module, "SESSIONS_DIR", tmp_path)
    (tmp_path / "renamed.json").write_text(json.dumps({
        "id": "old-name", "model": "m", "messages": [],
    }), encoding="utf-8")

    entry, = session_module.list_sessions()
    print(f"\n[目录名优先] 磁盘文件名=renamed.json → catalog id={entry['id']!r} (嵌入式id='old-name'被忽略)")
    assert entry["id"] == "renamed"
    assert load_session(entry["id"]) == ([], "m")


def test_session_usage_roundtrips_and_survives_metadata_updates(tmp_path, monkeypatch):
    monkeypatch.setattr(session_module, "SESSIONS_DIR", tmp_path)
    usage = session_module.SessionUsage(
        12, 5, {"gpt-4o-mini": (10, 4), "qwen3-max": (2, 1)},
    )

    sid = save_session([{"role": "user", "content": "hi"}], "gpt-4o-mini", "usage", usage=usage)
    saved = session_module.read_session(sid)
    assert saved.usage == usage
    raw = json.loads((tmp_path / "usage.json").read_text(encoding="utf-8"))
    assert raw["usage"] == {
        "prompt_tokens": 12,
        "completion_tokens": 5,
        "models": {
            "gpt-4o-mini": {"prompt_tokens": 10, "completion_tokens": 4},
            "qwen3-max": {"prompt_tokens": 2, "completion_tokens": 1},
        },
    }

    session_module.set_session_title(sid, "Cost review")
    session_module.set_session_pinned(sid, True)
    after = session_module.read_session(sid)
    print(f"\n[Usage往返] 设置title/pin后 usage={after.usage} title={after.title!r} pinned={after.pinned_at is not None}")
    assert after.usage == usage and after.title == "Cost review" and after.pinned_at


def test_malformed_or_missing_usage_does_not_break_reading(tmp_path, monkeypatch):
    monkeypatch.setattr(session_module, "SESSIONS_DIR", tmp_path)
    (tmp_path / "legacy.json").write_text(json.dumps({
        "model": "m", "messages": [{"role": "user", "content": "hi"}],
    }), encoding="utf-8")
    assert session_module.read_session("legacy").usage is None

    (tmp_path / "bad.json").write_text(json.dumps({
        "model": "m", "messages": [],
        "usage": {"prompt_tokens": True, "completion_tokens": 1},
    }), encoding="utf-8")
    assert session_module.read_session("bad").usage is None

    (tmp_path / "partial.json").write_text(json.dumps({
        "model": "m", "messages": [],
        "usage": {
            "prompt_tokens": 1, "completion_tokens": 2,
            "models": {"ok": {"prompt_tokens": 3, "completion_tokens": 4}, "bad": "x"},
        },
    }), encoding="utf-8")
    parsed = session_module.read_session("partial").usage
    print(f"\n[Usage降级] 部分坏数据 → 解析结果={parsed} (应丢弃bad模型，保留ok)")
    assert parsed == session_module.SessionUsage(3, 4, {"ok": (3, 4)})


def test_fork_session_does_not_copy_parent_usage(tmp_path, monkeypatch):
    monkeypatch.setattr(session_module, "SESSIONS_DIR", tmp_path)
    parent_id = save_session(
        [
            {"role": "user", "content": "one"}, {"role": "assistant", "content": "two"},
            {"role": "user", "content": "three"}, {"role": "assistant", "content": "four"},
        ],
        "m", "parent", usage=session_module.SessionUsage(9, 4, {"m": (9, 4)}),
    )
    parent = session_module.read_session(parent_id)
    child_id = session_module.fork_session(parent, 2)
    print(f"\n[Fork隔离] 父session={parent_id!r} usage={parent.usage} → 子session={child_id!r} usage={session_module.read_session(child_id).usage}")
    assert session_module.read_session(child_id).usage is None


def test_usage_snapshot_and_apply_restore_llm_counters():
    fake = SimpleNamespace(
        model="gpt-4o-mini",
        total_prompt_tokens=100,
        total_completion_tokens=40,
        _usage_by_model={"gpt-4o-mini": [80, 30], "deepseek-chat": [20, 10]},
    )

    snapshot = session_module.usage_snapshot(fake)
    assert snapshot == session_module.SessionUsage(
        100, 40, {"gpt-4o-mini": (80, 30), "deepseek-chat": (20, 10)},
    )
    restored = SimpleNamespace(model="other")
    session_module.apply_usage(restored, snapshot)
    print(f"\n[快照/恢复] 恢复后 prompt={restored.total_prompt_tokens} completion={restored.total_completion_tokens} models={restored._usage_by_model}")
    assert restored.total_prompt_tokens == 100
    assert restored.total_completion_tokens == 40
    assert restored._usage_by_model == {"gpt-4o-mini": [80, 30], "deepseek-chat": [20, 10]}

    class BareLLM:
        model = "fallback-model"
        total_prompt_tokens = 7
        total_completion_tokens = 3

    assert session_module.usage_snapshot(BareLLM()) == session_module.SessionUsage(
        7, 3, {"fallback-model": (7, 3)},
    )
