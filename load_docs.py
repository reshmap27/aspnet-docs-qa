import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DOCS_DIR = Path(
    os.environ.get("DOCS_DIR", "~/projects/aspnetcore-docs-source/aspnetcore/fundamentals")
).expanduser()
DOCS_ROOT = DOCS_DIR.parent  # the aspnetcore folder: where "~/" in the docs points
BASE_URL = "https://learn.microsoft.com/aspnet/core/"

INCLUDE_RE = re.compile(r"^\[!INCLUDE\s*\[[^\]]*\]\(([^)\s]+)[^)]*\)\]\s*$", re.M)


@dataclass
class Doc:
    path: Path
    url: str
    title: str
    description: str
    text: str
    omitted_samples: int


def split_front_matter(raw: str) -> tuple[dict, str]:
    match = re.match(r"^---\s*\n(.*?)\n---\s*\n", raw, flags=re.S)
    if not match:
        return {}, raw
    meta = {}
    for line in match.group(1).splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip().strip("'\"")
    return meta, raw[match.end():]


def strip_comments(text: str) -> str:
    """Remove <!-- ... --> comments, but leave code fences untouched."""
    pieces = re.split(r"(```.*?```)", text, flags=re.S)
    for i in range(0, len(pieces), 2):  # even pieces are prose, odd pieces are code
        pieces[i] = re.sub(r"<!--.*?-->", "", pieces[i], flags=re.S)
    return "".join(pieces)


def find_include(target: str, base_dir: Path) -> Path | None:
    path = DOCS_ROOT / target[2:] if target.startswith("~/") else base_dir / target
    return path if path.is_file() else None


def resolve_includes(text: str, base_dir: Path, missing: list[str], depth: int = 0) -> str:
    def replace(match: re.Match) -> str:
        target = match.group(1)
        if "not-latest-version" in target:
            return ""  # a version banner, not content
        path = find_include(target, base_dir)
        if path is None:
            missing.append(target)
            return ""
        included = strip_comments(path.read_text(encoding="utf-8"))
        if depth < 3:
            included = resolve_includes(included, path.parent, missing, depth + 1)
        return "\n" + included + "\n"

    return INCLUDE_RE.sub(replace, text)


def xref_name(match: re.Match) -> str:
    name = match.group(1).rstrip("*")
    parts = name.split(".")
    return ".".join(parts[-2:]) if len(parts) > 1 else name


def clean_prose(text: str) -> str:
    text = re.sub(r"^\[!INCLUDE.*$", "", text, flags=re.M)
    text = re.sub(r"^:::\s*moniker.*$", "", text, flags=re.M)
    text = re.sub(r':::image[^\n]*?alt-text="([^"]*)"[^\n]*:::', r"\1", text)
    text = re.sub(r':::no-loc text="([^"]*)":::', r"\1", text)
    text = re.sub(r"<xref:([^>?]+)[^>]*>", xref_name, text)
    text = re.sub(r"^> \[!(\w+)\]\s*$", lambda m: "> " + m.group(1).title() + ":", text, flags=re.M)
    text = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    return text


def clean(text: str) -> tuple[str, int]:
    omitted = len(re.findall(r"^:::\s*code\b.*$", text, flags=re.M))
    text = re.sub(r"^:::\s*code\b.*$", "[code sample omitted]", text, flags=re.M)
    pieces = re.split(r"(```.*?```)", text, flags=re.S)
    for i in range(0, len(pieces), 2):  # even pieces are prose, odd pieces are code
        pieces[i] = clean_prose(pieces[i])
    text = "".join(pieces)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text, omitted


def to_url(path: Path) -> str:
    parts = list(path.relative_to(DOCS_ROOT).with_suffix("").parts)
    if parts[-1] == "index":
        parts = parts[:-1]
    return BASE_URL + "/".join(parts)


def load_docs(missing: list[str] | None = None) -> list[Doc]:
    if missing is None:
        missing = []
    docs = []
    for path in sorted(DOCS_DIR.rglob("*.md")):
        if "includes" in path.parts or "samples" in path.parts:
            continue
        raw = path.read_text(encoding="utf-8")
        meta, body = split_front_matter(raw)
        body = resolve_includes(strip_comments(body), path.parent, missing)
        text, omitted = clean(body)
        docs.append(
            Doc(
                path=path,
                url=to_url(path),
                title=meta.get("title", path.stem),
                description=meta.get("description", ""),
                text=text,
                omitted_samples=omitted,
            )
        )
    return docs


if __name__ == "__main__":
    missing: list[str] = []
    docs = load_docs(missing)
    by_size = sorted(docs, key=lambda d: len(d.text))
    total = sum(len(d.text) for d in docs)
    print("pages loaded:", len(docs))
    print("total characters:", total)
    print("average characters:", total // max(len(docs), 1))
    print("code samples omitted:", sum(d.omitted_samples for d in docs))
    print("includes not found:", len(missing))
    print("most common missing:", Counter(missing).most_common(5))
    print("shortest:", [(d.path.name, len(d.text)) for d in by_size[:5]])
    print("longest:", [(d.path.name, len(d.text)) for d in by_size[-3:]])