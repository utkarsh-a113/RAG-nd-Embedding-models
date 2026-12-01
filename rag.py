"""
A from-scratch RAG (Retrieval-Augmented Generation) pipeline.

Stages:
  1. Load       read .txt / .md files from a folder
  2. Chunk      split into overlapping, sentence-aware chunks
  3. Embed      TF-IDF vectors (pure numpy) behind a tiny Embedder interface
  4. Store      numpy matrix + JSON metadata, persisted to disk
  5. Retrieve   cosine-similarity top-k with a relevance threshold
  6. Prompt     number the retrieved chunks and instruct the model to cite them
  7. Generate   Claude via the raw HTTPS Messages API (no SDK); falls back to
                showing the retrieved passages if no API key is set

Usage:
  python rag.py ingest docs/
  python rag.py ask "How many vacation days do I get?"
  python rag.py chat

Env:
  ANTHROPIC_API_KEY   needed for generation
  RAG_MODEL           optional, default claude-sonnet-5-5
"""

import argparse
import json
import math
import os
import re
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------
# 1. Load
# --------------------------------------------------------------------------

def load_documents(path):
    """Return a list of (source_name, text) for every .txt/.md under path."""
    root = Path(path)
    files = [root] if root.is_file() else sorted(
        p for p in root.rglob("*") if p.suffix.lower() in {".txt", ".md"}
    )
    docs = []
    for f in files:
        text = f.read_text(encoding="utf-8", errors="ignore").strip()
        if text:
            docs.append((str(f), text))
    return docs


# --------------------------------------------------------------------------
# 2. Chunk
# --------------------------------------------------------------------------

@dataclass
class Chunk:
    id: int
    source: str
    text: str


def chunk_text(text, max_chars=800, overlap_chars=150):
    """Pack sentences/paragraphs into chunks of ~max_chars with sentence overlap."""
    pieces = re.split(r"(?<=[.!?])\s+|\n{2,}", text.strip())
    pieces = [p.strip() for p in pieces if p and p.strip()]
    chunks, cur, cur_len = [], [], 0
    for s in pieces:
        if cur and cur_len + len(s) + 1 > max_chars:
            chunks.append(" ".join(cur))
            tail, tl = [], 0
            for prev in reversed(cur):          # carry trailing sentences over
                if tl + len(prev) > overlap_chars:
                    break
                tail.insert(0, prev)
                tl += len(prev) + 1
            cur, cur_len = tail, tl
        cur.append(s)
        cur_len += len(s) + 1
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def split_sections(text):
    """Split markdown on headings so each section is chunked on its own.
    A bare title heading with no body is merged into the section after it."""
    parts = [p.strip() for p in re.split(r"(?m)^(?=#{1,6}\s)", text) if p.strip()]
    merged = []
    for p in parts:
        if merged and "\n" not in merged[-1].strip():   # previous part was heading-only
            merged[-1] = merged[-1] + "\n" + p
        else:
            merged.append(p)
    return merged or [text]


def build_chunks(docs, **kw):
    out = []
    for source, text in docs:
        for section in split_sections(text):
            for piece in chunk_text(section, **kw):
                out.append(Chunk(id=len(out), source=source, text=piece))
    return out


# --------------------------------------------------------------------------
# 3. Embed
# --------------------------------------------------------------------------

STOPWORDS = set("""a an and are as at be but by for from has have i if in into is it its of on or
our so such that the their then there these they this to was we were what when where which who
will with you your do does did how can may not no than also about""".split())
TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text):
    out = []
    for t in TOKEN_RE.findall(text.lower()):
        if t in STOPWORDS:
            continue
        if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]                          # crude plural stemming
        out.append(t)
    return out


class TfidfEmbedder:
    """Sparse-ish lexical embeddings. Swap for a neural embedder by keeping the
    same interface: fit(texts) -> self, embed(texts) -> (n, d) L2-normalised array,
    state()/from_state() for persistence."""

    def __init__(self, vocab=None, idf=None):
        self.vocab = vocab or {}
        self.idf = np.array(idf, dtype=np.float32) if idf is not None else None

    def fit(self, texts):
        df = Counter()
        for t in texts:
            df.update(set(tokenize(t)))
        self.vocab = {w: i for i, w in enumerate(sorted(df))}
        n = len(texts)
        self.idf = np.zeros(len(self.vocab), dtype=np.float32)
        for w, i in self.vocab.items():
            self.idf[i] = math.log((1 + n) / (1 + df[w])) + 1.0
        return self

    def embed(self, texts):
        m = np.zeros((len(texts), len(self.vocab)), dtype=np.float32)
        for r, t in enumerate(texts):
            for w, c in Counter(tokenize(t)).items():
                i = self.vocab.get(w)
                if i is not None:
                    m[r, i] = (1 + math.log(c)) * self.idf[i]
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return m / norms

    def state(self):
        return {"vocab": self.vocab, "idf": self.idf.tolist()}

    @classmethod
    def from_state(cls, s):
        return cls(s["vocab"], s["idf"])


# --------------------------------------------------------------------------
# 4. Store + 5. Retrieve
# --------------------------------------------------------------------------

class VectorStore:
    def __init__(self, embedder, vectors, chunks):
        self.embedder, self.vectors, self.chunks = embedder, vectors, chunks

    @classmethod
    def build(cls, chunks):
        embedder = TfidfEmbedder().fit([c.text for c in chunks])
        return cls(embedder, embedder.embed([c.text for c in chunks]), chunks)

    def save(self, directory):
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "vectors.npy", self.vectors)
        (d / "meta.json").write_text(json.dumps({
            "embedder": self.embedder.state(),
            "chunks": [asdict(c) for c in self.chunks],
        }))

    @classmethod
    def load(cls, directory):
        d = Path(directory)
        if not (d / "meta.json").exists():
            raise SystemExit(f"No index at '{directory}'. Run: python rag.py ingest <docs folder>")
        meta = json.loads((d / "meta.json").read_text())
        return cls(
            TfidfEmbedder.from_state(meta["embedder"]),
            np.load(d / "vectors.npy"),
            [Chunk(**c) for c in meta["chunks"]],
        )

    def search(self, query, k=4, min_score=0.05):
        q = self.embedder.embed([query])[0]
        scores = self.vectors @ q                # cosine (all rows are unit length)
        top = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in top if scores[i] >= min_score]


# --------------------------------------------------------------------------
# 6. Prompt
# --------------------------------------------------------------------------

SYSTEM_PROMPT = """You answer questions using ONLY the provided context documents.
- If the context does not contain the answer, say you don't know based on the documents.
- Cite the supporting documents inline like [1], [2].
- Be concise and do not invent facts."""


def build_user_prompt(question, hits):
    ctx = "\n".join(
        f'<doc id="{n}" source="{c.source}">\n{c.text}\n</doc>'
        for n, (c, _) in enumerate(hits, 1)
    )
    return f"<context>\n{ctx}\n</context>\n\nQuestion: {question}"


# --------------------------------------------------------------------------
# 7. Generate
# --------------------------------------------------------------------------

def call_claude(messages, system, max_tokens=1024):
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        return None
    body = json.dumps({
        "model": os.environ.get("RAG_MODEL", "claude-sonnet-5-5"),
        "max_tokens": max_tokens,
        "system": system,
        "messages": messages,
    }).encode()
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages", data=body,
        headers={"x-api-key": key, "anthropic-version": "2023-06-01",
                 "content-type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            data = json.load(r)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"API error {e.code}: {e.read().decode()[:500]}")
    return "".join(b.get("text", "") for b in data["content"] if b.get("type") == "text")


class RAG:
    def __init__(self, store, k=4, min_score=0.05):
        self.store, self.k, self.min_score = store, k, min_score
        self.history = []                        # prior (question, answer) turns for chat

    def answer(self, question, show_context=False):
        hits = self.store.search(question, self.k, self.min_score)
        if show_context:
            for n, (c, s) in enumerate(hits, 1):
                print(f"  [{n}] score={s:.3f} {c.source}: {c.text[:90]}...")
        if not hits:
            return "I don't know based on the documents (nothing relevant was retrieved)."

        messages = []
        for q, a in self.history[-3:]:           # short memory; retrieval uses current question only
            messages += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
        messages.append({"role": "user", "content": build_user_prompt(question, hits)})

        out = call_claude(messages, SYSTEM_PROMPT)
        if out is None:                          # no API key: retrieval-only mode
            out = "(No ANTHROPIC_API_KEY set - showing retrieved passages)\n\n" + "\n\n".join(
                f"[{n}] ({c.source}, score {s:.2f}) {c.text}" for n, (c, s) in enumerate(hits, 1))
        self.history.append((question, out))
        return out


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="From-scratch RAG pipeline")
    ap.add_argument("--index", default="rag_index", help="index directory")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("ingest", help="chunk + embed a folder of .txt/.md files")
    p.add_argument("path")
    p.add_argument("--max-chars", type=int, default=800)
    p.add_argument("--overlap", type=int, default=150)

    p = sub.add_parser("ask", help="ask one question")
    p.add_argument("question")
    p.add_argument("-k", type=int, default=4)
    p.add_argument("--show-context", action="store_true")

    p = sub.add_parser("chat", help="interactive loop")
    p.add_argument("-k", type=int, default=4)

    a = ap.parse_args()

    if a.cmd == "ingest":
        docs = load_documents(a.path)
        if not docs:
            raise SystemExit("No .txt/.md files found.")
        chunks = build_chunks(docs, max_chars=a.max_chars, overlap_chars=a.overlap)
        VectorStore.build(chunks).save(a.index)
        print(f"Indexed {len(docs)} documents into {len(chunks)} chunks -> {a.index}/")
    elif a.cmd == "ask":
        rag = RAG(VectorStore.load(a.index), k=a.k)
        print(rag.answer(a.question, show_context=a.show_context))
    else:
        rag = RAG(VectorStore.load(a.index), k=a.k)
        print("RAG chat. Empty line or Ctrl-D to quit.")
        while True:
            try:
                q = input("\n> ").strip()
            except EOFError:
                break
            if not q:
                break
            print(rag.answer(q, show_context=True))


if __name__ == "__main__":
    main()
