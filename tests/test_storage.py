import json
import os
import sqlite3
import subprocess

import pytest

from personal_agent.memory.knowledge import KnowledgeIndex
from personal_agent.memory.store import MemoryStore
from personal_agent.storage.db import Database, password_hash
from personal_agent.tools.filesystem import Workspace


@pytest.mark.parametrize(
    "path",
    [
        "../secret.txt",
        "..\\secret.txt",
        r"C:\Windows\test.txt",
        "C:relative",
        "/absolute",
        r"\\server\share",
        "NUL.txt",
        "notes/COM¹.md",
        "aux .txt",
        "note.txt:stream",
        "trailing.",
        "trailing ",
        ".trash/hidden.md",
        "nested/.agent-hidden",
        "invalid?\x00.txt",
    ],
)
def test_workspace_excludes_unsafe_paths(tmp_path, path):
    workspace = Workspace(tmp_path, 4096)
    with pytest.raises(ValueError):
        workspace.write_file(path, "bad")
    assert list(tmp_path.iterdir()) == []


def test_workspace_edit_range_and_trash(tmp_path):
    workspace = Workspace(tmp_path, 1024)
    workspace.write_file("notes\\plan.md", "first\nsecond\nthird")
    assert workspace.list_files()[0]["directory"]
    assert workspace.read_file("notes/plan.md", 2, 2) == "second\n"
    with pytest.raises(ValueError):
        workspace.edit_file("notes/plan.md", "absent", "")
    with pytest.raises(FileExistsError):
        workspace.write_file("notes/plan.md", "overwrite")
    workspace.edit_file("notes/plan.md", "second", "todo")
    assert workspace.search_files("TODO")[0]["line"] == 2
    with pytest.raises(ValueError):
        workspace.write_file("too_large.txt", "a" * 1025)
    workspace.delete_file("notes/plan.md")
    assert not (tmp_path / "notes" / "plan.md").exists()
    assert next((tmp_path / ".trash").glob("*/plan.md")).read_text() == "first\ntodo\nthird"


def test_workspace_refuses_link(tmp_path):
    target = tmp_path / "outside"
    target.mkdir()
    (target / "secret.txt").write_text("secret")
    root = tmp_path / "workspace"
    root.mkdir()
    link = root / "linked"
    if os.name == "nt":
        subprocess.run(
            ["cmd.exe", "/d", "/c", "mklink", "/J", str(link), str(target)],
            check=True,
            capture_output=True,
        )
    else:
        link.symlink_to(target, target_is_directory=True)
    workspace = Workspace(root, 1024)
    with pytest.raises(ValueError):
        workspace.read_file("linked/secret.txt")
    assert not workspace.list_files()


def test_storage_isolates_accounts_and_keeps_usage_after_deletion(tmp_path):
    db = Database(tmp_path)
    first = db.local_account()
    db.add_user("alice", "my-password")
    second = db.authenticate("alice", "my-password")
    assert second and not db.authenticate("alice", "wrong-password")
    token = db.new_session(second, 24)
    assert Database(tmp_path).session_account(token) == second
    a = db.new_conversation(first, "A")["id"]
    b = db.new_conversation(first, "B")["id"]
    db.append(a, {"role": "user", "content": "one"})
    assert db.conversation(second, a) is None
    assert db.messages(b) == []
    db.log_usage(
        first, a, {"prompt": 3, "completion": 2, "total": 5, "calls": 1, "estimated_calls": 0}
    )
    assert db.usage(first, a)["total"] == 5
    assert db.delete(first, a) and db.usage(first)["total"] == 5
    db.revoke_session(token)
    assert db.session_account(token) is None
    one, two = MemoryStore(db, first), MemoryStore(db, second)
    one.remember("语言", "使用中文")
    two.remember("语言", "Use English")
    assert one.recall("中文")[0]["value"] == "使用中文"
    assert two.recall()[0]["value"] == "Use English"
    assert one.forget("语言") and not one.recall()


def test_migrate_legacy_accounts_and_dialogue(tmp_path):
    path = tmp_path / "accounts.sqlite3"
    account = "f" * 32
    history = [
        {"role": "system", "content": "old instructions"},
        {"role": "user", "content": "old chat"},
    ]
    with sqlite3.connect(path) as old:
        old.execute("""CREATE TABLE accounts(id TEXT PRIMARY KEY, username TEXT, salt BLOB,
        password_hash BLOB, history TEXT, usage TEXT, turns INTEGER)""")
        old.execute(
            "INSERT INTO accounts VALUES (?,?,?,?,?,?,1)",
            (
                account,
                "legacy",
                b"salt",
                password_hash("legacy-password", b"salt"),
                json.dumps(history),
                '{"total":8,"prompt":5,"completion":3,"calls":1}',
            ),
        )
    existing_folder = tmp_path / "workspaces" / account
    existing_folder.mkdir(parents=True)
    (existing_folder / "note.md").write_text("existing")
    db = Database(tmp_path)
    assert db.authenticate("legacy", "legacy-password") == account
    conversation = db.conversations(account)[0]
    assert db.messages(conversation["id"])[0][1]["content"] == "old chat"
    assert db.usage(account)["total"] == 8
    assert db.workspace(account).joinpath("note.md").read_text() == "existing"
    assert len(Database(tmp_path).conversations(account)) == 1


def test_fts_updates_for_chinese_notes_and_only_current_account(tmp_path):
    db = Database(tmp_path)
    first = db.local_account()
    db.add_user("alice", "my-password")
    second = db.authenticate("alice", "my-password")
    a = Workspace(db.workspace(first), 1024)
    b = Workspace(db.workspace(second), 1024)
    index = KnowledgeIndex(db, False)
    a.write_file("笔记.md", "记录\n向量检索 中文搜索")
    b.write_file("private.txt", "向量检索")
    assert index.search(second, b, "向量检索", 5)[0]["path"] == "private.txt"
    assert [hit["path"] for hit in index.search(first, a, "向量检索", 5)] == ["笔记.md"]
    a.edit_file("笔记.md", "向量检索", "全文索引")
    assert not index.search(first, a, "向量检索", 5)
    assert index.search(first, a, "全文索引", 5)
    a.delete_file("笔记.md")
    assert not index.search(first, a, "全文索引", 5)
