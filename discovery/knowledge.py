"""Provenance-preserving note synthesis and lexical retrieval."""

import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .state import atomic_write, digest, read, write


TOPICS = ("findings", "methods", "conditions", "assumptions", "negative_results",
          "limitations", "contradictions", "open_problems", "gaps")


def notes_snapshot(notes_dir, root):
    notes_dir = Path(notes_dir)
    notes = []
    for path in sorted(notes_dir.rglob("*.md")):
        if not path.is_file() or not path.resolve().is_relative_to(notes_dir.resolve()):
            continue
        name = path.relative_to(notes_dir).as_posix()
        raw = path.read_bytes()
        note = raw.decode("utf-8")
        if not note.strip():
            continue
        paper_id = f"paper-{digest(name.encode())[:16]}"
        sha = digest(raw)
        saved = Path("inputs") / paper_id / f"{sha}.md"
        atomic_write(root / saved, note)
        title = next((line.lstrip("# ").strip() for line in note.splitlines()
                      if line.startswith("# ") and line[2:].strip()), path.stem)
        notes.append({"id": paper_id, "title": title, "path": name, "sha256": sha,
                      "snapshot": saved.as_posix(), "text": note})
    if not notes:
        raise ValueError(f"No nonempty UTF-8 Markdown notes under {notes_dir}")
    return notes


def source_entries(data, valid_ids):
    result = dict(data)
    for topic in TOPICS:
        rows = data.get(topic, [])
        if not isinstance(rows, list):
            raise ValueError(f"'{topic}' must be a list")
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("text"), str):
                raise ValueError(f"'{topic}' entries require text")
            ids = row.get("sources")
            if not isinstance(ids, list) or not ids or any(s not in valid_ids for s in ids):
                raise ValueError(f"'{topic}' contains missing or invalid paper provenance")
    for edge in data.get("relationships", []):
        if edge.get("source") not in valid_ids or edge.get("target") not in valid_ids or not edge.get("relation"):
            raise ValueError("A relationship has invalid endpoints or relation")
    return result


def synthesize(notes, config, provider, root, should_continue):
    chunk_chars = config["chunk_chars"]
    blocks = []
    for note in notes:
        data = note["text"]
        for start in range(0, len(data), chunk_chars):
            chunk = data[start:start + chunk_chars]
            first = data.count("\n", 0, start) + 1
            blocks.append({"id": note["id"], "title": note["title"], "first_line": first,
                           "last_line": first + chunk.count("\n"), "text": chunk})
    groups = []
    current = []
    size = 0
    for block in blocks:
        if current and size + len(block["text"]) > chunk_chars:
            groups.append(current)
            current = []
            size = 0
        current.append(block)
        size += len(block["text"])
    if current:
        groups.append(current)

    def call(task, payload, ids):
        should_continue()
        cache = root / "knowledge_cache" / f"{digest([task, payload])}.json"
        saved = read(cache)
        if saved is None:
            saved = source_entries(provider.ask("researcher", task, payload), ids)
            write(cache, saved)
        return saved, ids

    def extract(group):
        ids = sorted({p["id"] for p in group})
        return call("extract", {"papers": group}, ids)

    def combine(group):
        ids = sorted({i for _, source_ids in group for i in source_ids})
        return call("synthesize", {"sections": [d for d, _ in group], "paper_ids": ids}, ids)

    fan_in = config["synthesis_fan_in"]
    with ThreadPoolExecutor(max_workers=config["parallel_workers"]) as pool:
        level = list(pool.map(extract, groups))
        extractions = [data for data, _ in level]
        while len(level) > fan_in:
            level = list(pool.map(combine, (level[i:i + fan_in] for i in range(0, len(level), fan_in))))
        graph, _ = combine(level)
    registry = [{key: value for key, value in n.items() if key != "text"} for n in notes]
    graph = dict(graph) | {
        "nodes": [{"id": p["id"], "title": p["title"]} for p in registry],
        "edges": graph.get("relationships", []),
    }
    return {"registry": registry, "graph": graph, "extractions": extractions}


def retrieve(knowledge, question, limit=8):
    terms = set(re.findall(r"[\w-]{3,}", question.casefold()))
    rows = [row for section in knowledge["extractions"] for category in TOPICS
            for row in section.get(category, [])]
    def score(row):
        words = Counter(re.findall(r"[\w-]{3,}", row["text"].casefold()))
        return sum(words[term] for term in terms)
    return sorted(rows, key=score, reverse=True)[:limit]
