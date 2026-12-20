# =================================================================================================
# chunk_docs.py - cut each docs page into small pieces called "chunks".
#
# What it does: takes the clean pages from load_docs.py and cuts each one into chunks of at most
# 1,800 characters, cutting at headings and blank lines so each chunk is about one topic.
# Why: later we search for the few chunks that answer a question. Small, focused pieces match a
# question better than a whole long page, and they fit easily into the AI's prompt.
#
# Project stage: Stage 2, Part A "get the docs" (read the ASP.NET Core docs and cut them into
# 1,854 pieces called chunks). load_docs.py does the "read" half; this file does the "cut" half.
#
# Where it sits in the flow ("get the book ready", done once):
#     load_docs.py  ->  chunk_docs.py  ->  embed_chunks.py  ->  Chroma (vector_store.py)
#
# How to run it on its own (prints how many chunks there are, their sizes, and 3 samples):
#     python chunk_docs.py
# Other files use it with:  from chunk_docs import Chunk, chunk_doc
#
# In C# terms: a static class with ChunkDoc(Doc doc) that returns (List<Chunk>, int dropped),
# where Chunk is a record.
#
# Note on "overlap": some chunkers repeat a little text from the end of one chunk at the start of
# the next (an "overlap"), so an idea cut in half is still whole in one chunk. This file does NOT
# use overlap. It avoids cutting ideas in half by cutting at headings and paragraphs instead, and
# each chunk keeps its heading path (e.g. "Middleware > Order") so it still makes sense alone.
# =================================================================================================

import re
from dataclasses import dataclass

# Reuse the Doc record and the load_docs() function from load_docs.py (like "using" another class).
from load_docs import Doc, load_docs

MAX_CHARS = 1800  # a chunk is never longer than this
MIN_CHARS = 120  # pieces shorter than this are dropped (too small to be useful on their own)


# One chunk = one small piece of one page.
# Like:  public record Chunk(string ChunkId, string Url, string Title, string Heading, string Text)
# chunk_id is unique: the page URL + "#" + its number on that page, e.g. ".../middleware#3".
# heading is the path of headings above the piece, e.g. "Middleware order > Branch the pipeline".
@dataclass
class Chunk:
    chunk_id: str
    url: str
    title: str
    heading: str
    text: str


# Step 1: split a page into sections at Markdown headings (#, ##, ###, ####).
# It walks line by line. "path" remembers the current heading at each level, so a "## B" under
# "# A" gives the heading path "A > B". Lines starting with ``` switch "inside code" on/off,
# because a "#" inside code (e.g. a C# #region or a shell comment) is not a heading.
# Returns a list of (heading path, section text) pairs.
def split_sections(doc: Doc) -> list[tuple[str, str]]:
    """Return (heading path, body) pairs, splitting at # headings outside code fences."""
    sections: list[tuple[str, str]] = []
    path: list[str] = []
    lines: list[str] = []
    in_code = False

    # Local helper: save the lines collected so far as one section (if not empty).
    # It can see sections/path/lines from the outer function (a closure, like a C# lambda
    # capturing local variables).
    def flush() -> None:
        body = "\n".join(lines).strip()
        if body:
            sections.append((" > ".join(path), body))

    for line in doc.text.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        # Only look for a heading when not inside code. group(1) = the #'s, group(2) = heading text.
        match = None if in_code else re.match(r"^(#{1,4})\s+(.*)$", line)
        if match:
            flush()
            lines = []
            level = len(match.group(1))  # "##" -> level 2
            # Keep the parent headings (path[: level - 1] = the first level-1 items), add this one.
            path = path[: level - 1] + [match.group(2).strip()]
        else:
            lines.append(line)
    flush()  # save the last section
    return sections


# Step 2 (only for long sections): split a section into paragraphs ("blocks") at blank lines.
# A code block is kept whole even if it has blank lines inside, so code is never cut in the middle.
def to_blocks(body: str) -> list[str]:
    """Split into paragraphs at blank lines, keeping code blocks whole."""
    blocks: list[str] = []
    current: list[str] = []
    in_code = False
    for line in body.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        if not line.strip() and not in_code:
            if current:
                blocks.append("\n".join(current))
                current = []
        else:
            current.append(line)
    if current:
        blocks.append("\n".join(current))
    return blocks


# Fallback for a single paragraph or code block that is itself longer than MAX_CHARS:
# cut it at line breaks into parts that each fit. (+ 1 counts the "\n" that joins the lines.)
def cut_block(block: str) -> list[str]:
    """Cut one very long block into pieces of at most MAX_CHARS, at line breaks."""
    parts: list[str] = []
    current = ""
    for line in block.splitlines():
        if current and len(current) + len(line) + 1 > MAX_CHARS:
            parts.append(current)
            current = ""
        current += ("\n" if current else "") + line
    if current:
        parts.append(current)
    return parts


# Step 3: put paragraphs back together into pieces that are as big as possible but not over
# MAX_CHARS - like packing books into boxes: keep adding until the next one would not fit, then
# start a new box. (+ 2 counts the "\n\n" blank line between paragraphs.)
# "x if cond else y" is Python's ternary, like C#'s  cond ? x : y.
def pack(blocks: list[str]) -> list[str]:
    """Join blocks into pieces of at most MAX_CHARS."""
    pieces: list[str] = []
    current = ""
    for block in blocks:
        for part in cut_block(block) if len(block) > MAX_CHARS else [block]:
            if current and len(current) + len(part) + 2 > MAX_CHARS:
                pieces.append(current)
                current = part
            else:
                current = current + "\n\n" + part if current else part
    if current:
        pieces.append(current)
    return pieces


# Turns one page into chunks: split into sections; a short section becomes one chunk as-is,
# a long one is split into paragraphs and packed. Pieces under MIN_CHARS are dropped and counted.
# Returns (list of chunks, number dropped).
# f"{doc.url}#{len(chunks)}" is an f-string, like C# $"{doc.Url}#{chunks.Count}".
def chunk_doc(doc: Doc) -> tuple[list[Chunk], int]:
    chunks: list[Chunk] = []
    dropped = 0
    for heading, body in split_sections(doc):
        pieces = pack(to_blocks(body)) if len(body) > MAX_CHARS else [body]
        for piece in pieces:
            if len(piece) < MIN_CHARS:
                dropped += 1
                continue
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.url}#{len(chunks)}",
                    url=doc.url,
                    title=doc.title,
                    heading=heading,
                    text=piece,
                )
            )
    return chunks, dropped


# Runs only for "python chunk_docs.py" (not when imported) - like a Main() for this file.
# Loads all pages, chunks them, and prints statistics plus the first 3 chunks of the middleware
# page so you can eyeball the result.
if __name__ == "__main__":
    all_chunks: list[Chunk] = []
    dropped_total = 0
    for doc in load_docs():
        chunks, dropped = chunk_doc(doc)
        all_chunks.extend(chunks)  # extend = AddRange
        dropped_total += dropped
    sizes = sorted(len(c.text) for c in all_chunks)
    print("chunks:", len(all_chunks))
    print("dropped (too short):", dropped_total)
    print("average size:", sum(sizes) // len(sizes))
    print("median:", sizes[len(sizes) // 2], "smallest:", sizes[0], "largest:", sizes[-1])
    # List comprehension with a filter: like all_chunks.Where(c => c.Url.EndsWith(...)).ToList()
    sample = [c for c in all_chunks if c.url.endswith("/fundamentals/middleware")]
    print("chunks from the middleware page:", len(sample))
    for c in sample[:3]:
        print("---", c.heading)
        print(c.text[:300])  # [:300] = the first 300 characters
