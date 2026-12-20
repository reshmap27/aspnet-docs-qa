# =================================================================================================
# load_docs.py - read the ASP.NET Core docs from disk and turn each page into clean plain text.
#
# What it does: finds every Markdown (.md) page in the docs folder, pulls out its title and
# description, pastes in any shared "include" files, removes Markdown/Docs markup, and returns
# one Doc object per page.
#
# Project stage: Stage 2, Part A "get the docs" (read the ASP.NET Core docs and cut them into
# 1,854 pieces called chunks). This file does the "read" half; chunk_docs.py does the "cut" half.
#
# Where it sits in the flow ("get the book ready", done once):
#     load_docs.py  ->  chunk_docs.py  ->  embed_chunks.py  ->  Chroma (vector_store.py)
#
# How to run it on its own (prints statistics about the pages it loaded):
#     python load_docs.py
# The docs folder comes from DOCS_DIR in .env, or the default path below.
# Other files use it with:  from load_docs import Doc, load_docs
#
# In C# terms: a static helper class with a LoadDocs() method that returns List<Doc>, where Doc
# is a record. "re" is Python's Regex class.
# =================================================================================================

# Imports - like "using" lines in C#.
# os = environment variables, re = regular expressions (Regex), Counter = a dictionary that counts
# things, dataclass = a quick way to make a record-like class, Path = file paths (like FileInfo).
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Read the .env file and put its values into environment variables (like reading appsettings).
load_dotenv()

# Settings (module-level constants; Python has no "const", CAPITAL names just mean "don't change").
# Path(...).expanduser() turns "~" into your home folder, e.g. /Users/you/...
DOCS_DIR = Path(
    os.environ.get("DOCS_DIR", "~/projects/aspnetcore-docs-source/aspnetcore/fundamentals")
).expanduser()
DOCS_ROOT = DOCS_DIR.parent  # the aspnetcore folder: where "~/" in the docs points
# Each page's web address is built from this + the page's path (see to_url below).
BASE_URL = "https://learn.microsoft.com/aspnet/core/"

# A compiled regex that finds lines like:  [!INCLUDE [title](path/to/file.md)]
# group(1) captures the file path.
# re.M = "multiline": ^ and $ match at the start/end of each line, not of the whole text.
INCLUDE_RE = re.compile(r"^\[!INCLUDE\s*\[[^\]]*\]\(([^)\s]+)[^)]*\)\]\s*$", re.M)


# One loaded docs page. @dataclass writes the constructor for you from the fields below,
# so this is like:  public record Doc(Path Path, string Url, string Title, ...);
# "path: Path" means "field named path, of type Path" (type hints, like C# types, but not enforced).
@dataclass
class Doc:
    path: Path
    url: str
    title: str
    description: str
    text: str
    omitted_samples: int  # how many code samples were replaced by "[code sample omitted]"


# Each docs page starts with a "front matter" block between two "---" lines, e.g.
#     ---
#     title: ASP.NET Core Middleware
#     description: Learn about ...
#     ---
# This splits that block into a dictionary (like Dictionary<string,string>) and returns it
# together with the rest of the page. "tuple[dict, str]" means it returns two values at once,
# like a C# tuple (Dictionary, string). If there is no front matter, it returns {} and the page.
def split_front_matter(raw: str) -> tuple[dict, str]:
    match = re.match(r"^---\s*\n(.*?)\n---\s*\n", raw, flags=re.S)  # re.S: "." matches newlines
    if not match:
        return {}, raw
    meta = {}
    for line in match.group(1).splitlines():
        if ":" in line:
            # split(":", 1) splits only at the first colon -> ["title", " ASP.NET ..."]
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip().strip("'\"")  # trim spaces, then trim quotes
    # raw[match.end():] is "slicing": everything from position match.end() to the end
    # (like raw.Substring(match.End)).
    return meta, raw[match.end():]


# Removes HTML comments <!-- ... --> from prose, but never touches code blocks (``` ... ```).
# Trick: re.split with a (group) keeps the code blocks in the list, so the list alternates
# prose, code, prose, code... range(0, len, 2) visits only the even (prose) items.
def strip_comments(text: str) -> str:
    """Remove <!-- ... --> comments, but leave code fences untouched."""
    pieces = re.split(r"(```.*?```)", text, flags=re.S)
    for i in range(0, len(pieces), 2):  # even pieces are prose, odd pieces are code
        pieces[i] = re.sub(r"<!--.*?-->", "", pieces[i], flags=re.S)
    return "".join(pieces)  # glue the list back into one string (like string.Join("", pieces))


# Works out where an include file lives on disk. "~/x" means "from the docs root", anything else
# is relative to the current page's folder. The "/" operator joins paths (like Path.Combine).
# target[2:] is slicing: drop the first 2 characters ("~/").
# "Path | None" means "returns a Path or None" (None is Python's null).
def find_include(target: str, base_dir: Path) -> Path | None:
    path = DOCS_ROOT / target[2:] if target.startswith("~/") else base_dir / target
    return path if path.is_file() else None


# Replaces every [!INCLUDE ...] line with the text of the file it points to, so the page reads
# as one complete piece. Included files can include other files, so it calls itself again
# (recursion), but only up to 3 levels deep to avoid endless loops.
# "missing" is a list we add to; it collects include paths that could not be found.
def resolve_includes(text: str, base_dir: Path, missing: list[str], depth: int = 0) -> str:
    # A function inside a function (like a local function in C#). INCLUDE_RE.sub calls it once
    # per match, and whatever it returns replaces that match (like Regex.Replace with a
    # MatchEvaluator).
    def replace(match: re.Match) -> str:
        target = match.group(1)
        if "not-latest-version" in target:
            return ""  # a version banner, not content
        path = find_include(target, base_dir)
        if path is None:
            missing.append(target)
            return ""
        included = strip_comments(path.read_text(encoding="utf-8"))  # read_text = File.ReadAllText
        if depth < 3:
            included = resolve_includes(included, path.parent, missing, depth + 1)
        return "\n" + included + "\n"

    return INCLUDE_RE.sub(replace, text)


# Turns a cross-reference like <xref:Microsoft.AspNetCore.Builder.IApplicationBuilder> into a short
# readable name: just the last two parts, "Builder.IApplicationBuilder".
# parts[-2:] is slicing with negative numbers: "the last 2 items".
def xref_name(match: re.Match) -> str:
    name = match.group(1).rstrip("*")
    parts = name.split(".")
    return ".".join(parts[-2:]) if len(parts) > 1 else name


# Cleans the prose (non-code) part of a page: removes Docs-specific markup and keeps only the
# readable words. Each line is one Regex.Replace. r"..." is a "raw string": backslashes are kept
# as-is (like C# @"..."). In the replacement, \1 means "the text captured by group 1".
def clean_prose(text: str) -> str:
    text = re.sub(r"^\[!INCLUDE.*$", "", text, flags=re.M)  # leftover include lines
    text = re.sub(r"^:::\s*moniker.*$", "", text, flags=re.M)  # version markers
    text = re.sub(r':::image[^\n]*?alt-text="([^"]*)"[^\n]*:::', r"\1", text)  # image -> alt text
    text = re.sub(r':::no-loc text="([^"]*)":::', r"\1", text)  # "do not translate" -> plain text
    text = re.sub(r"<xref:([^>?]+)[^>]*>", xref_name, text)  # <xref:...> -> short type name
    # "> [!NOTE]" -> "> Note:". lambda m: ... is a tiny inline function, like m => ... in C#.
    text = re.sub(r"^> \[!(\w+)\]\s*$", lambda m: "> " + m.group(1).title() + ":", text, flags=re.M)
    text = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", text)  # ![alt](image.png) -> alt
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)  # [link text](url) -> link text
    return text


# Cleans a whole page. Code samples that point to external files (":::code ...") are replaced by
# "[code sample omitted]" and counted. Prose is cleaned with clean_prose; inline ``` code blocks are
# left alone (same even/odd split trick as strip_comments). Finally, runs of 3+ blank lines become
# one blank line. Returns two values: the clean text and how many samples were omitted.
def clean(text: str) -> tuple[str, int]:
    omitted = len(re.findall(r"^:::\s*code\b.*$", text, flags=re.M))
    text = re.sub(r"^:::\s*code\b.*$", "[code sample omitted]", text, flags=re.M)
    pieces = re.split(r"(```.*?```)", text, flags=re.S)
    for i in range(0, len(pieces), 2):  # even pieces are prose, odd pieces are code
        pieces[i] = clean_prose(pieces[i])
    text = "".join(pieces)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text, omitted


# Builds the page's public web address from its file path, e.g.
#   .../aspnetcore/fundamentals/middleware/index.md
#   -> https://learn.microsoft.com/aspnet/core/fundamentals/middleware
# with_suffix("") drops ".md"; .parts splits the path into folder names;
# parts[:-1] = "all but the last".
def to_url(path: Path) -> str:
    parts = list(path.relative_to(DOCS_ROOT).with_suffix("").parts)
    if parts[-1] == "index":
        parts = parts[:-1]
    return BASE_URL + "/".join(parts)


# The main entry point of this file: loads every docs page and returns a list of Doc objects.
# Steps for each page: read file -> split front matter -> remove comments -> paste includes
# -> clean markup -> make a Doc.
# rglob("*.md") finds .md files in this folder and all subfolders
# (like Directory.EnumerateFiles(dir, "*.md", SearchOption.AllDirectories)).
# Files inside "includes" or "samples" folders are skipped: they are pieces, not real pages.
# "missing" is optional; if you pass a list, it gets filled with include paths that were not found.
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
                # meta.get("title", default) = TryGetValue with a fallback; path.stem = file name
                # without ".md"
                title=meta.get("title", path.stem),
                description=meta.get("description", ""),
                text=text,
                omitted_samples=omitted,
            )
        )
    return docs


# This block runs ONLY when you run "python load_docs.py" directly. When another file does
# "from load_docs import load_docs", this block is skipped. It is like a Main() method that only
# runs for this file. Here it loads all pages and prints a quick report to check the result.
if __name__ == "__main__":
    missing: list[str] = []
    docs = load_docs(missing)
    # sorted(..., key=lambda d: len(d.text)) = docs.OrderBy(d => d.Text.Length)
    by_size = sorted(docs, key=lambda d: len(d.text))
    # sum(len(d.text) for d in docs) = docs.Sum(d => d.Text.Length)  (a "generator expression")
    total = sum(len(d.text) for d in docs)
    print("pages loaded:", len(docs))
    print("total characters:", total)
    print("average characters:", total // max(len(docs), 1))  # // = whole-number division
    print("code samples omitted:", sum(d.omitted_samples for d in docs))
    print("includes not found:", len(missing))
    print("most common missing:", Counter(missing).most_common(5))
    # [... for d in by_size[:5]] is a "list comprehension":
    # like by_size.Take(5).Select(d => ...).ToList()
    print("shortest:", [(d.path.name, len(d.text)) for d in by_size[:5]])
    print("longest:", [(d.path.name, len(d.text)) for d in by_size[-3:]])  # [-3:] = the last 3
