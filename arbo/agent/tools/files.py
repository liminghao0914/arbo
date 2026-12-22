"""The agent's file tool: read, write, edit, list, search, metadata and convert."""

from __future__ import annotations

import csv
import json
import logging
import xml.etree.ElementTree as ET
from io import StringIO
from pathlib import Path
from typing import Any

from .base import Parameter, Tool

logger = logging.getLogger(__name__)

_MAX_FILE_SIZE = 10 * 1024 * 1024
_FORMATS = ("text", "json", "csv", "xml")


def _xml_to_dict(element: ET.Element) -> dict[str, Any]:
    result: dict[str, Any] = {}
    if element.attrib:
        result["@attributes"] = dict(element.attrib)
    if element.text and element.text.strip():
        result["text"] = element.text.strip()
    for child in element:
        child_data = _xml_to_dict(child)
        if child.tag in result:
            if not isinstance(result[child.tag], list):
                result[child.tag] = [result[child.tag]]
            result[child.tag].append(child_data)
        else:
            result[child.tag] = child_data
    return {element.tag: result} if result else {element.tag: element.text}


def _serialize(content: Any, fmt: str) -> str:
    if fmt == "json":
        if isinstance(content, str):
            content = json.loads(content)
        return json.dumps(content, indent=2, ensure_ascii=False)
    if fmt == "csv":
        rows = json.loads(content) if isinstance(content, str) else content
        if not isinstance(rows, list):
            raise ValueError("CSV format requires list data")
        output = StringIO()
        if rows:
            if isinstance(rows[0], dict):
                writer = csv.DictWriter(output, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
            elif isinstance(rows[0], (list, tuple)):
                csv.writer(output).writerows(rows)
            else:
                raise ValueError("CSV rows must be dict or list")
        return output.getvalue()
    if fmt == "xml":
        if not isinstance(content, str):
            raise ValueError("XML write requires string content")
        return content
    return str(content)


def _file_info(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {"path": str(path), "name": path.name, "type": "directory" if path.is_dir() else "file",
            "size": stat.st_size, "modified": stat.st_mtime, "extension": path.suffix}


class FileOperations(Tool):
    """File operations restricted to the attempt's workspace."""

    name = "file_operations"
    description = "Perform safe file operations: read, write, edit, list, search, metadata, convert"
    parameters = (
        Parameter("operation", "string", "Operation to perform", required=True,
                  enum=("read", "write", "edit", "list", "search", "metadata", "convert")),
        Parameter("path", "string", "File or directory path", required=True),
        Parameter("content", "string", "Content for write operation"),
        Parameter("old_text", "string", "Exact old text for edit operation"),
        Parameter("new_text", "string", "Replacement text for edit operation"),
        Parameter("format", "string", "File format", default="text", enum=_FORMATS),
        Parameter("encoding", "string", "Text encoding", default="utf-8"),
        Parameter("pattern", "string", "Glob pattern for list/search"),
        Parameter("recursive", "boolean", "Whether to recurse for list/search", default=False),
        Parameter("target_format", "string", "Target format for convert operation", enum=_FORMATS),
    )

    def _allowed(self, path: Path) -> bool:
        try:
            resolved = path.resolve()
        except (OSError, RuntimeError):
            return False
        return resolved == self.workspace or self.workspace in resolved.parents

    def _path(self, path: str) -> Path:
        try:
            raw = Path(path)
            resolved = raw.resolve() if raw.is_absolute() else (self.workspace / raw).resolve()
        except (OSError, RuntimeError) as exc:
            raise ValueError(f"Invalid path: {exc}") from exc
        if not self._allowed(resolved):
            raise ValueError(f"Path '{path}' is outside allowed directories: {[self.workspace]}")
        return resolved

    def _execute(
        self,
        operation: str,
        path: str,
        content: str | None = None,
        old_text: str | None = None,
        new_text: str | None = None,
        format: str = "text",
        encoding: str = "utf-8",
        pattern: str | None = None,
        recursive: bool = False,
        target_format: str | None = None,
        **_: Any,
    ) -> dict[str, Any]:
        try:
            if operation == "read":
                data: Any = self._read(path, format, encoding)
            elif operation == "write":
                data = self._write(path, content, format, encoding)
            elif operation == "edit":
                data = self._edit(path, old_text, new_text, encoding)
            elif operation == "list":
                data = self._list(path, recursive, pattern)
            elif operation == "search":
                data = self._search(path, pattern, recursive)
            elif operation == "metadata":
                data = self._metadata(path)
            elif operation == "convert":
                data = self._convert(path, format, target_format, encoding)
            else:
                return {"success": False, "data": None, "message": f"Unknown operation: {operation}"}
        except Exception as exc:
            logger.debug("File operation failed: %s", exc)
            return {"success": False, "data": None, "message": f"Operation failed: {exc}"}
        return {"success": True, "data": data, "message": f"Operation '{operation}' completed successfully"}

    def _read(self, path: str, fmt: str, encoding: str) -> Any:
        file_path = self._path(path)
        if not file_path.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        size = file_path.stat().st_size
        if size > _MAX_FILE_SIZE:
            raise ValueError(f"File size ({size} bytes) exceeds limit ({_MAX_FILE_SIZE} bytes)")
        text = file_path.read_text(encoding=encoding)
        fmt = str(fmt or "text").strip().lower()
        if fmt == "json":
            return json.loads(text)
        if fmt == "csv":
            return list(csv.DictReader(StringIO(text)))
        if fmt == "xml":
            return _xml_to_dict(ET.fromstring(text))
        return text

    def _write(self, path: str, content: str | None, fmt: str, encoding: str) -> str:
        if content is None:
            raise ValueError("content is required for write operation")
        file_path = self._path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(_serialize(content, str(fmt or "text").strip().lower()), encoding=encoding)
        return str(file_path)

    def _edit(self, path: str, old_text: str | None, new_text: str | None, encoding: str) -> dict[str, Any]:
        if not old_text:
            raise ValueError("old_text is required for edit operation")
        if new_text is None:
            raise ValueError("new_text is required for edit operation")
        file_path = self._path(path)
        if not file_path.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        original = file_path.read_text(encoding=encoding)
        if old_text not in original:
            raise ValueError("Text to replace was not found in file")
        updated = original.replace(old_text, new_text, 1)
        file_path.write_text(updated, encoding=encoding)
        return {"path": str(file_path), "new_length": len(updated)}

    def _directory(self, path: str) -> Path:
        dir_path = self._path(path)
        if not dir_path.is_dir():
            raise FileNotFoundError(f"Directory not found: {path}")
        return dir_path

    def _list(self, path: str, recursive: bool, pattern: str | None) -> dict[str, Any]:
        dir_path = self._directory(path)
        if pattern:
            items = dir_path.rglob(pattern) if recursive else dir_path.glob(pattern)
        else:
            items = dir_path.rglob("*") if recursive else dir_path.iterdir()
        entries = [_file_info(item) for item in items if self._allowed(item)]
        return {"path": str(dir_path), "count": len(entries), "entries": entries}

    def _search(self, path: str, pattern: str | None, recursive: bool) -> dict[str, Any]:
        dir_path = self._directory(path)
        if not pattern:
            raise ValueError("pattern is required for search operation")
        items = dir_path.rglob(pattern) if recursive else dir_path.glob(pattern)
        matches = [str(item) for item in items if self._allowed(item)]
        return {"path": str(dir_path), "pattern": pattern, "recursive": bool(recursive),
                "count": len(matches), "matches": matches}

    def _metadata(self, path: str) -> dict[str, Any]:
        file_path = self._path(path)
        if not file_path.exists():
            raise FileNotFoundError(f"Path not found: {path}")
        return _file_info(file_path)

    def _convert(self, path: str, source_format: str, target_format: str | None, encoding: str) -> str:
        if not target_format:
            raise ValueError("target_format is required for convert operation")
        data = self._read(path, source_format, encoding)
        out_path = self._path(path).with_suffix(f".{target_format}")
        if target_format == "text":
            payload = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
        else:
            payload = _serialize(data, target_format)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload, encoding=encoding)
        return str(out_path)
