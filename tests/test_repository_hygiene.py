import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PERSONAL_PATH = re.compile(
    rb"/(?:home|Users)/[^/\s\"'<>]+/|[A-Za-z]:\\Users\\[^\\\s\"'<>]+\\"
)
CREDENTIAL = re.compile(
    rb"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----"
    rb"|gh[pousr]_[A-Za-z0-9]{20,}"
    rb"|github_pat_[A-Za-z0-9_]{20,}"
    rb"|AKIA[A-Z0-9]{16}"
)


def test_retired_archive_is_not_part_of_the_application():
    assert not (ROOT / "legacy").exists()
    assert "`legacy/`" not in (ROOT / "README.md").read_text()


def test_original_deep_nrsfm_is_credited_in_readme():
    readme = (ROOT / "README.md").read_text()
    assert "Chen Kong and Simon Lucey" in readme
    assert "Deep Non-Rigid Structure from Motion" in readme
    assert "https://arxiv.org/abs/1908.00052" in readme
    assert "year = {2019}" in readme
    assert "Deep NRSFM for multi-view multi-body pose" in readme


def test_release_files_do_not_embed_personal_paths_or_common_credentials():
    suffixes = {".py", ".js", ".mjs", ".html", ".css", ".json", ".pt", ".md"}
    files = [
        path
        for directory in ("src/nrsfm_pose", "scripts", "docs")
        for path in (ROOT / directory).rglob("*")
        if path.is_file() and path.suffix in suffixes
    ]
    files += [
        ROOT / name
        for name in (
            "README.md",
            "pyproject.toml",
            "CITATION.cff",
            "THIRD_PARTY_NOTICES.md",
            "Dockerfile",
            "compose.yaml",
            ".env.example",
        )
        if (ROOT / name).is_file()
    ]
    assert len(files) > 20
    for path in files:
        content = path.read_bytes()
        assert not PERSONAL_PATH.search(content), str(path.relative_to(ROOT))
        assert not CREDENTIAL.search(content), str(path.relative_to(ROOT))
