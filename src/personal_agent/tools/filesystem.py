import os
import stat
from pathlib import Path, PureWindowsPath
from tempfile import NamedTemporaryFile
from threading import RLock
from uuid import uuid4

from .registry import ToolRegistry

WINDOWS_DEVICES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    "CONIN$",
    "CONOUT$",
    *(f"{kind}{n}" for kind in ("COM", "LPT") for n in "123456789¹²³"),
}
TEXT_EXTENSIONS = {".md", ".txt", ".csv", ".tsv", ".json", ".yaml", ".yml", ".log", ".rst"}
MAX_TEXT = 750_000
MODEL_TEXT = 12_000


def is_link(path: Path) -> bool:
    info = path.lstat()
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


class Workspace:
    def __init__(self, root: Path, max_bytes: int):
        self.root = root
        self.max_bytes = max_bytes
        self.lock = RLock()

    def path(self, name: str, *, root_ok: bool = False) -> Path:
        if name in {"", "."} and root_ok:
            return self.root
        relative = PureWindowsPath(name)
        if not relative.parts or relative.anchor or len(relative.parts) > 32 or len(name) > 512:
            raise ValueError("请使用工作区内的相对路径。")
        path = self.root
        for part in relative.parts:
            if (
                part == ".."
                or part.casefold() == ".trash"
                or part.startswith(".agent-")
                or part.endswith((".", " "))
                or part.split(".", 1)[0].rstrip().upper() in WINDOWS_DEVICES
                or any(char in '<>:"|?*' or ord(char) < 32 for char in part)
            ):
                raise ValueError("路径包含不支持的文件名。")
            path /= part
            try:
                if is_link(path):
                    raise ValueError("工作区路径不可包含链接。")
            except FileNotFoundError:
                continue
        if not path.resolve().is_relative_to(self.root):
            raise ValueError("路径超出工作区。")
        return path

    def entries(self, directory: str = "") -> list[dict]:
        root = self.path(directory, root_ok=True)
        entries = []
        for path in root.iterdir():
            name = path.relative_to(self.root).as_posix()
            try:
                self.path(name)
                metadata = path.stat()
            except (OSError, ValueError):
                continue
            if stat.S_ISDIR(metadata.st_mode) or stat.S_ISREG(metadata.st_mode):
                folder = stat.S_ISDIR(metadata.st_mode)
                entries.append(
                    {"path": name, "directory": folder, "size": 0 if folder else metadata.st_size}
                )
        return sorted(entries, key=lambda item: (not item["directory"], item["path"].casefold()))

    def walk(self, directory: str = ""):
        for entry in self.entries(directory):
            if entry["directory"]:
                yield from self.walk(entry["path"])
            else:
                yield entry

    def read_bytes(self, name: str, limit: int | None = None) -> bytes:
        path = self.path(name)
        if not path.is_file():
            raise FileNotFoundError("工作区文件不存在。")
        max_bytes = self.max_bytes if limit is None else min(limit, self.max_bytes)
        if path.stat().st_size > max_bytes:
            raise ValueError(f"文件超过 {max_bytes} 字节。")
        with path.open("rb") as file:
            content = file.read(max_bytes + 1)
        if len(content) > max_bytes:
            raise ValueError(f"文件超过 {max_bytes} 字节。")
        return content

    def write_bytes(self, name: str, content: bytes, *, overwrite: bool = True) -> None:
        if len(content) > self.max_bytes:
            raise ValueError(f"文件超过 {self.max_bytes} 字节。")
        with self.lock:
            path = self.path(name)
            if not overwrite and path.exists():
                raise FileExistsError("文件已存在。")
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, prefix=".agent-", delete=False) as file:
                temporary = Path(file.name)
                try:
                    file.write(content)
                    file.close()
                    os.replace(temporary, path)
                finally:
                    file.close()
                    temporary.unlink(missing_ok=True)

    def list_files(self, directory: str = "") -> list[dict]:
        """列出工作区或指定相对目录中的文件与子目录，最多 100 项。"""
        return self.entries(directory)[:100]

    def read_file(self, filename: str, start_line: int = 1, end_line: int | None = None) -> str:
        """读取 UTF-8 文件。行号从 1 开始，end_line 包含在范围内。输出最多 12000 字符。"""
        if start_line < 1 or (end_line is not None and end_line < start_line):
            raise ValueError("行号范围无效。")
        content = self.read_bytes(filename, MAX_TEXT).decode("utf-8-sig")
        lines = content.splitlines(keepends=True)
        result = "".join(lines[start_line - 1 : end_line])
        return result if len(result) <= MODEL_TEXT else result[:MODEL_TEXT] + "\n[已截断]"

    def write_file(self, filename: str, content: str) -> str:
        """创建新的 UTF-8 文件。对已有文件使用 edit_file。"""
        self.write_bytes(filename, content.encode("utf-8"), overwrite=False)
        return f"已创建 {filename}"

    def edit_file(self, filename: str, old_text: str, new_text: str) -> str:
        """按原文精确替换 UTF-8 文件中的一处内容。old_text 必须唯一；保留其他内容。"""
        if not old_text:
            raise ValueError("要替换的原文不能为空。")
        with self.lock:
            content = self.read_bytes(filename, MAX_TEXT).decode("utf-8")
            if content.count(old_text) != 1 or content.find(old_text) != content.rfind(old_text):
                raise ValueError("要替换的原文必须精确出现一次。")
            self.write_bytes(filename, content.replace(old_text, new_text, 1).encode("utf-8"))
        return f"已更新 {filename}"

    def search_files(self, keyword: str, directory: str = "") -> list[dict]:
        """忽略大小写，在工作区文本文件中搜索关键词，返回路径、行号和匹配片段。"""
        query = keyword.strip().casefold()
        if not query:
            raise ValueError("请输入关键词。")
        matches = []
        for entry in self.walk(directory):
            name = entry["path"]
            if Path(name).suffix.lower() not in TEXT_EXTENSIONS:
                continue
            try:
                content = self.read_bytes(name, MAX_TEXT).decode("utf-8-sig")
            except (OSError, UnicodeError, ValueError):
                continue
            for number, line in enumerate(content.splitlines(), 1):
                index = line.casefold().find(query)
                if index != -1:
                    start = max(0, index - 60)
                    matches.append(
                        {"path": name, "line": number, "text": line[start : start + 240]}
                    )
                    if len(matches) == 30:
                        return matches
        return matches

    def delete_file(self, filename: str) -> str:
        """将工作区中的一个文件移入 .trash/ 回收站，可从服务端磁盘手动恢复。"""
        with self.lock:
            path = self.path(filename)
            if not path.is_file():
                raise FileNotFoundError("工作区文件不存在。")
            trash = self.root / ".trash"
            trash.mkdir(exist_ok=True)
            if is_link(trash):
                raise ValueError("回收站路径不可包含链接。")
            destination = trash / uuid4().hex / path.name
            destination.parent.mkdir()
            os.replace(path, destination)
        return f"已移入回收站：{destination.relative_to(self.root).as_posix()}"

    def register(self, registry: ToolRegistry) -> None:
        for method in (self.list_files, self.read_file, self.write_file, self.search_files):
            registry.tool(method, parallel=method != self.write_file)
        registry.tool(self.edit_file, safety="confirm")
        registry.tool(self.delete_file, safety="confirm")
