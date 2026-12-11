import re
from dataclasses import dataclass

from load_docs import Doc, load_docs

MAX_CHARS = 1800
MIN_CHARS = 120


@dataclass
class Chunk:
    chunk_id: str
    url: str
    title: str
    heading: str
    text: str


def split_sections(doc: Doc) -> list[tuple[str, str]]:
    """Return (heading path, body) pairs, splitting at # headings outside code fences."""
    sections: list[tuple[str, str]] = []
    path: list[str] = []
    lines: list[str] = []
    in_code = False

    def flush() -> None:
        body = "\n".join(lines).strip()
        if body:
            sections.append((" > ".join(path), body))

    for line in doc.text.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        match = None if in_code else re.match(r"^(#{1,4})\s+(.*)$", line)
        if match:
            flush()
            lines = []
            level = len(match.group(1))
            path = path[: level - 1] + [match.group(2).strip()]
        else:
            lines.append(line)
    flush()
    return sections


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


if __name__ == "__main__":
    all_chunks: list[Chunk] = []
    dropped_total = 0
    for doc in load_docs():
        chunks, dropped = chunk_doc(doc)
        all_chunks.extend(chunks)
        dropped_total += dropped
    sizes = sorted(len(c.text) for c in all_chunks)
    print("chunks:", len(all_chunks))
    print("dropped (too short):", dropped_total)
    print("average size:", sum(sizes) // len(sizes))
    print("median:", sizes[len(sizes) // 2], "smallest:", sizes[0], "largest:", sizes[-1])
    sample = [c for c in all_chunks if c.url.endswith("/fundamentals/middleware")]
    print("chunks from the middleware page:", len(sample))
    for c in sample[:3]:
        print("---", c.heading)
        print(c.text[:300])