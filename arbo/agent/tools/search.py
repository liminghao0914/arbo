"""The agent's search tool: exact-match search over its workspace with grep, with context."""

from __future__ import annotations

import logging
import os
import re
import subprocess
from typing import Any

from .base import Parameter, Tool

logger = logging.getLogger(__name__)

_CONTEXT_LINES = 5
_MAX_RESULTS = 10
_MAX_MATCHES_PER_FILE = 100
_GREP_TIMEOUT_S = 30
_FILE_TYPES = {
    "all": [],  # no filter
    "python": [".py"],
    "json": [".json", ".jsonl"],
    "markdown": [".md", ".markdown"],
    "text": [".txt"],
}
_STOP_WORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "could", "should", "may", "might", "must", "shall",
    "can", "need", "dare", "ought", "used", "to", "of", "in",
    "for", "on", "with", "at", "by", "from", "as", "into", "through",
    "during", "before", "after", "above", "below", "between", "under",
    "again", "further", "then", "once", "here", "there", "when",
    "where", "why", "how", "all", "each", "few", "more", "most",
    "other", "some", "such", "no", "nor", "not", "only", "own",
    "same", "so", "than", "too", "very", "just", "but", "and",
    "or", "if", "because", "until", "while", "what", "which", "who",
    "whom", "this", "that", "these", "those", "am", "it", "its",
})

# One match: file, line number, the matching line, the lines before it, the lines after it.
Match = tuple[str, int, str, list[str], list[str]]
# One line of `grep -rnZ` output: the file, NUL, the line number, ":" on a match and "-" on a
# line of context, then the line itself.
_GREP_LINE_RE = re.compile(r"(?:\./)?([^\x00]*)\x00(\d+)([:-])(.*)")


def _keywords(query: str) -> list[str]:
    """The words of ``query`` that carry meaning, in their original case and order."""
    words = re.findall(r"\b\w+\b", query.lower())
    keep = {w for w in words if w not in _STOP_WORDS and len(w) > 2}
    keywords: list[str] = []
    for word in re.findall(r"\b\w+\b", query):
        if word.lower() in keep and word.lower() not in [k.lower() for k in keywords]:
            keywords.append(word)
    return keywords or words[:5]


def _parse_grep_output(output: str, context_lines: int) -> list[Match]:
    """The matches in ``grep -rnZ -B -A`` output, each with the lines around it."""
    rows = [(m[1], int(m[2]), m[3], m[4]) for m in map(_GREP_LINE_RE.fullmatch, output.split("\n")) if m]
    matches: list[Match] = []
    for i, (file, number, kind, line) in enumerate(rows):
        if kind == ":":
            near = [(n - number, text) for f, n, _, text in rows[max(0, i - context_lines): i + context_lines + 1]
                    if f == file]
            matches.append((file, number, line, [text for d, text in near if -context_lines <= d < 0],
                            [text for d, text in near if 0 < d <= context_lines]))
    return matches


def _grep(pattern: str, root: str, *, case_sensitive: bool, context_lines: int, use_regex: bool,
          extensions: list[str]) -> list[Match]:
    """The matches of ``pattern`` in the files under ``root``, with their paths relative to it."""
    cmd = ["grep", "-rnIZ", "--exclude-dir=.git", "-B", str(context_lines), "-A", str(context_lines),
           "-m", str(_MAX_MATCHES_PER_FILE)]
    if not case_sensitive:
        cmd.append("-i")
    if not use_regex:
        cmd.append("-F")
    cmd += [f"--include=*{extension}" for extension in extensions]
    try:
        result = subprocess.run([*cmd, "-e", pattern, "."], cwd=root, capture_output=True, encoding="utf-8",
                                errors="replace", timeout=_GREP_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        logger.warning("grep command timed out")
        return []
    if result.returncode > 1:
        logger.warning("grep error: %s", result.stderr)
        return []
    return _parse_grep_output(result.stdout, context_lines)


def _relevance(match_line: str, context: str, terms: list[str]) -> float:
    """Share of the query terms in the matching line (0.7) and in its context (0.3)."""
    if not terms:
        return 0.5
    line = match_line.lower()
    text = (match_line + " " + context).lower()
    in_line = sum(1 for term in terms if term.lower() in line)
    in_text = sum(1 for term in terms if term.lower() in text)
    score = 0.7 * (in_line / len(terms)) + 0.3 * (in_text / len(terms))
    if " ".join(terms).lower() in line:
        score = min(1.0, score + 0.2)
    return round(score, 4)


def _summary(results: list[dict[str, Any]], max_length: int = 500) -> str:
    if not results:
        return "No results found."
    summary = " ... ".join(r["match_line"].strip() for r in results[:5] if r.get("match_line"))
    return summary[:max_length] + "..." if len(summary) > max_length else summary


def _as_int(value: Any, default: int) -> int:
    """``value`` as an int. An LLM may pass a number as a string."""
    try:
        return int(value) if value is not None and value != "" else default
    except (TypeError, ValueError):
        return default


class Search(Tool):
    """Exact-match search over the workspace with grep: literal or regex queries, keyword
    modes, file-type filters, lines of context around each match and a relevance score."""

    name = "search"
    description = (
        "Search the files of the workspace using exact string matching with grep. "
        "Returns matching passages with surrounding context. "
        "Use this tool when you need to find EXACT information, specific terms, "
        "numbers, formulas, or technical content."
    )
    parameters = (
        Parameter("query", "string",
                  "The search query. Can be exact text, keywords, or a regex pattern. "
                  "For best results, use specific terms from the expected answer.",
                  required=True, min_length=1, max_length=500),
        Parameter("context_lines", "integer", "Number of lines of context to show before and after each match",
                  default=_CONTEXT_LINES, min_value=0, max_value=50),
        Parameter("case_sensitive", "boolean", "Whether to perform case-sensitive search", default=False),
        Parameter("use_regex", "boolean", "Whether to treat query as a regular expression", default=False),
        Parameter("max_results", "integer", "Maximum number of results to return",
                  default=_MAX_RESULTS, min_value=1, max_value=50),
        Parameter("search_mode", "string",
                  "Search mode: 'exact' for exact phrase, 'keywords' to search for all keywords, "
                  "'any' to match any keyword",
                  default="keywords", enum=("exact", "keywords", "any")),
        Parameter("file_type", "string", "Filter by file type: 'all', 'python', 'json', 'markdown', 'text'",
                  default="all", enum=tuple(_FILE_TYPES)),
    )

    def _execute(
        self,
        query: str,
        context_lines: int | None = None,
        case_sensitive: bool = False,
        use_regex: bool = False,
        max_results: int | None = None,
        search_mode: str = "keywords",
        file_type: str = "all",
        **_: Any,
    ) -> dict[str, Any]:
        root = str(self.workspace)
        if not os.path.exists(root):
            return {"results": [], "total_matches": 0, "error": f"Data path not found: {root}"}

        context_lines = _as_int(context_lines, _CONTEXT_LINES)
        max_results = _as_int(max_results, _MAX_RESULTS)
        extensions = _FILE_TYPES.get(file_type, _FILE_TYPES["all"])
        terms = _keywords(query)

        def grep(pattern: str, *, regex: bool = False) -> list[Match]:
            return _grep(pattern, root, case_sensitive=case_sensitive, context_lines=context_lines,
                         use_regex=regex, extensions=extensions)

        matches: list[Match] = []
        if search_mode == "exact":
            matches = grep(query, regex=use_regex)
        elif search_mode == "keywords" and terms:
            # grep for the first keyword, then keep the matches whose context holds them all
            for match in grep(terms[0]):
                context = (" ".join(match[3]) + " " + match[2] + " " + " ".join(match[4])).lower()
                if all(term.lower() in context for term in terms):
                    matches.append(match)
        elif search_mode == "any":
            seen: set[tuple[str, int]] = set()
            for term in terms:
                for match in grep(term):
                    if (match[0], match[1]) not in seen:
                        seen.add((match[0], match[1]))
                        matches.append(match)

        results = []
        for file_path, line_number, match_line, before, after in matches:
            context = "\n".join(before) + "\n>>> " + match_line + " <<<\n" + "\n".join(after)
            results.append({
                "content": context.strip(),
                "match_line": match_line,
                "file": os.path.basename(file_path),
                "file_path": file_path,
                "line_number": line_number,
                "score": _relevance(match_line, context, terms),
                "context_before": before,
                "context_after": after,
            })
        results.sort(key=lambda r: r["score"], reverse=True)
        results = results[:max_results]
        for rank, result in enumerate(results, start=1):
            result["rank"] = rank

        return {
            "results": results,
            "total_matches": len(matches),
            "query_terms": terms,
            "search_mode": search_mode,
            "data_path": root,
            "summary": _summary(results),
        }
