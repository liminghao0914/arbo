"""The agent's search tool."""

from arbo.agent.tools import Search


def test_search(tmp_path):
    (tmp_path / "package/candidates").mkdir(parents=True)
    (tmp_path / "package/candidates/reward1.py").write_text("a = 1\nb = 2\nscale = -0.5\nc = 3\nd = 4\n")
    (tmp_path / "package/notes.md").write_text("scale = -0.5 stalls\n")
    (tmp_path / "package/.git").mkdir()
    (tmp_path / "package/.git/packed").write_text("scale = -0.5\n")

    # Every file is searched, the repository's own files left out. A hit names its file, relative
    # to the workspace, and carries the lines around it.
    found = Search(tmp_path)._execute(query="scale = -0.5", search_mode="exact", context_lines=1)
    hits = {hit["file_path"]: hit for hit in found["results"]}
    assert set(hits) == {"package/candidates/reward1.py", "package/notes.md"} and found["total_matches"] == 2
    reward = hits["package/candidates/reward1.py"]
    assert (reward["file"], reward["line_number"], reward["match_line"]) == ("reward1.py", 3, "scale = -0.5")
    assert (reward["context_before"], reward["context_after"]) == (["b = 2"], ["c = 3"])

    assert Search(tmp_path)._execute(query="-0.5", search_mode="exact", file_type="markdown")["total_matches"] == 1
    assert Search(tmp_path)._execute(query="stalls scale", search_mode="any")["total_matches"] == 2
