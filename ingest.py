"""
Irreplaceable Podcast RAG -- Document Ingestion Pipeline
=========================================================

Parses the podcast transcripts in ./transcripts (format: a line
"Speaker Name (mm:ss.mmm)" followed by that speaker's turn), semantically
chunks each episode with an embedding-based SemanticChunker (splits at
topic shifts rather than a fixed character count -- better suited to
free-flowing multi-speaker conversation than RecursiveCharacterTextSplitter),
and writes the result to a ChromaDB vector store that chatbot.py queries.

Each chunk is tagged with episode, speakers, and an approximate timestamp
range so chatbot.py can cite exactly where an answer came from.

Install:
    pip install -r requirements.txt

Run:
    python ingest.py
"""

import os
import re

from langchain_experimental.text_splitter import SemanticChunker
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

# ---------------------------------------------------------------------------
# CONFIG  (must match chatbot.py)
# ---------------------------------------------------------------------------
PERSIST_DIR = "./chroma_db"
COLLECTION = "irreplaceable_podcast"
EMBED_MODEL = "BAAI/bge-base-en-v1.5"  # ONNX model, no torch/GPU needed; bigger than -small for sharper topic-shift detection
TRANSCRIPTS_DIR = "./transcripts"
MIN_CHUNK_CHARS = 200  # merge semantic-chunker fragments smaller than this
OVERLAP_CHARS = 300  # lead-in from the next chunk appended to each chunk's tail (see add_trailing_overlap)

TURN_RE = re.compile(
    r"^([A-Za-z][A-Za-z.'\-]*(?: [A-Za-z][A-Za-z.'\-]*)*)\s\((\d{1,2}:\d{2}(?:\.\d+)?)\)\s*$",
    re.MULTILINE,
)


# ---------------------------------------------------------------------------
# TRANSCRIPT PARSING
# ---------------------------------------------------------------------------
def ts_to_seconds(ts: str) -> float:
    minutes, seconds = ts.split(":")
    return int(minutes) * 60 + float(seconds)


def seconds_to_mmss(seconds: float | None) -> str:
    if seconds is None:
        return "?"
    seconds = int(seconds)
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def parse_turns(text: str) -> list[dict]:
    """Split raw transcript text into ordered (speaker, timestamp, text) turns."""
    matches = list(TURN_RE.finditer(text))
    turns = []
    for i, m in enumerate(matches):
        speaker = m.group(1).strip()
        ts = m.group(2)
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        turn_text = text[start:end].strip()
        if turn_text:
            turns.append({"speaker": speaker, "ts_seconds": ts_to_seconds(ts), "text": turn_text})
    return turns


def build_joined_text(turns: list[dict]) -> tuple[str, list[tuple]]:
    """
    Concatenate turns into one episode-length string for the semantic chunker,
    while recording each turn's character span so chunks can be mapped back
    to speakers/timestamps after splitting.
    """
    parts = []
    spans = []  # (start, end, speaker, ts_seconds)
    pos = 0
    for t in turns:
        piece = f"{t['speaker']}: {t['text']}\n\n"
        start, end = pos, pos + len(piece)
        spans.append((start, end, t["speaker"], t["ts_seconds"]))
        parts.append(piece)
        pos = end
    return "".join(parts), spans


def _normalize_with_map(text: str) -> tuple[str, list[int]]:
    """
    Collapse whitespace runs to single spaces, returning the normalized text
    plus a map from each normalized-text index back to its original index.
    Needed because SemanticChunker re-joins sentences with single spaces, so
    its output is not a byte-exact substring of the original joined text.
    """
    norm_chars = []
    idx_map = []
    prev_space = True
    for i, ch in enumerate(text):
        if ch.isspace():
            if not prev_space:
                norm_chars.append(" ")
                idx_map.append(i)
                prev_space = True
        else:
            norm_chars.append(ch)
            idx_map.append(i)
            prev_space = False
    return "".join(norm_chars), idx_map


def locate_chunks(joined_text: str, chunk_texts: list[str], spans: list[tuple]) -> list[dict]:
    """Find each chunk's offset in joined_text and attach overlapping turns' metadata."""
    norm_text, idx_map = _normalize_with_map(joined_text)
    cursor = 0
    results = []
    for ctext in chunk_texts:
        norm_c, _ = _normalize_with_map(ctext.strip())
        pos = norm_text.find(norm_c, cursor)
        if pos == -1:
            pos = norm_text.find(norm_c)

        if pos == -1:
            start, end = None, None
        else:
            end_norm = pos + len(norm_c) - 1
            start = idx_map[pos]
            end = idx_map[min(end_norm, len(idx_map) - 1)] + 1
            cursor = pos + len(norm_c)

        if start is None:
            overlapping = []
        else:
            overlapping = [s for s in spans if s[1] > start and s[0] < end]
        speakers = sorted({s[2] for s in overlapping})
        timestamps = [s[3] for s in overlapping]

        results.append(
            {
                "text": ctext.strip(),
                "speakers": speakers,
                "start_ts": min(timestamps) if timestamps else None,
                "end_ts": max(timestamps) if timestamps else None,
            }
        )
    return results


def merge_small_chunks(chunks: list[dict], min_chars: int = MIN_CHUNK_CHARS) -> list[dict]:
    """Fold undersized fragments (e.g. a lone one-line turn) into the following chunk."""
    merged = []
    buf = None
    for c in chunks:
        if buf is None:
            buf = dict(c)
        else:
            buf["text"] += "\n\n" + c["text"]
            buf["speakers"] = sorted(set(buf["speakers"]) | set(c["speakers"]))
            buf["end_ts"] = c["end_ts"] if c["end_ts"] is not None else buf["end_ts"]
        if len(buf["text"]) >= min_chars:
            merged.append(buf)
            buf = None
    if buf is not None:
        if merged:
            last = merged[-1]
            last["text"] += "\n\n" + buf["text"]
            last["speakers"] = sorted(set(last["speakers"]) | set(buf["speakers"]))
            last["end_ts"] = buf["end_ts"] if buf["end_ts"] is not None else last["end_ts"]
        else:
            merged.append(buf)
    return merged


def add_trailing_overlap(chunks: list[dict], overlap_chars: int = OVERLAP_CHARS) -> list[dict]:
    """
    Append a short lead-in from the next chunk onto each chunk's tail. Speech
    transcripts are full of disfluencies (trailing off mid-thought, "..."),
    which can fool the semantic chunker's sentence splitter into cutting
    right where a speaker was clearly still going -- this keeps that
    continuation retrievable together with the cut-off thought.
    """
    for i in range(len(chunks) - 1):
        nxt_text = chunks[i + 1]["text"]
        tail = nxt_text[:overlap_chars]
        if len(nxt_text) > overlap_chars:
            last_space = tail.rfind(" ")
            if last_space > 50:
                tail = tail[:last_space]
        chunks[i]["text"] = chunks[i]["text"] + " " + tail
    return chunks


# ---------------------------------------------------------------------------
# EPISODE LOADING
# ---------------------------------------------------------------------------
def episode_number(filename: str) -> int:
    m = re.search(r"\d+", filename)
    return int(m.group()) if m else 0


def load_episode_documents(path: str, filename: str, chunker: SemanticChunker) -> list[Document]:
    with open(path, encoding="utf-8") as f:
        raw = f.read()

    turns = parse_turns(raw)
    if not turns:
        print(f"  [warn] no turns parsed from {filename}")
        return []

    joined_text, spans = build_joined_text(turns)
    chunk_texts = chunker.split_text(joined_text)
    chunks = locate_chunks(joined_text, chunk_texts, spans)
    chunks = merge_small_chunks(chunks)
    chunks = add_trailing_overlap(chunks)

    ep_num = episode_number(filename)
    docs = []
    for c in chunks:
        if not c["text"]:
            continue
        docs.append(
            Document(
                page_content=c["text"],
                metadata={
                    "source": filename,
                    "episode": ep_num,
                    "episode_label": f"Episode {ep_num}",
                    "speakers": ", ".join(c["speakers"]),
                    "start_ts": seconds_to_mmss(c["start_ts"]),
                    "end_ts": seconds_to_mmss(c["end_ts"]),
                },
            )
        )
    print(f"  [ok] {filename}: {len(turns)} turns -> {len(docs)} chunks")
    return docs


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    if not os.path.isdir(TRANSCRIPTS_DIR):
        print(f"No transcripts directory found at {TRANSCRIPTS_DIR}")
        return

    print(f"Loading embeddings ({EMBED_MODEL}) for semantic chunking...")
    embeddings = FastEmbedEmbeddings(model_name=EMBED_MODEL)
    chunker = SemanticChunker(
        embeddings,
        buffer_size=3,
        breakpoint_threshold_type="percentile",
    )

    print("Parsing and semantically chunking transcripts...")
    all_docs = []
    for name in sorted(os.listdir(TRANSCRIPTS_DIR)):
        if not name.lower().endswith(".txt"):
            continue
        all_docs.extend(load_episode_documents(os.path.join(TRANSCRIPTS_DIR, name), name, chunker))

    if not all_docs:
        print("No documents produced. Check the transcripts directory and try again.")
        return

    print(f"\nEmbedding {len(all_docs)} chunks and writing to {PERSIST_DIR}...")

    if os.path.exists(PERSIST_DIR):
        import shutil

        shutil.rmtree(PERSIST_DIR)
        print("  (cleared existing vector store)")

    Chroma.from_documents(
        documents=all_docs,
        embedding=embeddings,
        collection_name=COLLECTION,
        persist_directory=PERSIST_DIR,
    )

    print(
        f"\nDone! {len(all_docs)} chunks stored in '{PERSIST_DIR}' "
        f"(collection: '{COLLECTION}').\n"
        "Run 'streamlit run chatbot.py' to start the chatbot."
    )


if __name__ == "__main__":
    main()
