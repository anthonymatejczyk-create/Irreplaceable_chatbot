# CLAUDE.md

This file provides guidance to Claude Code when working with code in this repository.

## Running the App

```powershell
streamlit run chatbot.py
```

Requires an `ANTHROPIC_API_KEY` in a `.env` file at the project root (see `.env.example`).

## Architecture

Single-file RAG chatbot over the transcripts of the "Irreplaceable" podcast (in `transcripts/`).

1. `ingest.py` parses each transcript's `Speaker Name (mm:ss.mmm)` turn markers, joins the
   episode into one text, and splits it with LangChain's `SemanticChunker` -- an
   embedding-based splitter that breaks at topic shifts (drops in consecutive-sentence
   similarity) rather than a fixed character count. This suits free-flowing multi-speaker
   conversation better than `RecursiveCharacterTextSplitter`.
2. Each chunk is tagged with `episode`, `speakers`, `start_ts`/`end_ts` metadata (derived by
   mapping the chunk's character offset back to the parsed turns) and embedded with
   `FastEmbedEmbeddings` (`BAAI/bge-small-en-v1.5`, ONNX-based, no torch/GPU needed) into a
   ChromaDB store at `./chroma_db` (collection `irreplaceable_podcast`).
3. `chatbot.py` is a Streamlit app: retrieves the top-K chunks for a question, labels each
   with its episode/speaker/timestamp, and asks Claude (`claude-sonnet-4-6` via the `anthropic`
   SDK directly, no agent framework) to answer with inline citations like
   `(Episode 4, Gary Dillon, ~00:29)`.

Unlike `org_design_chatbot` (which sources third-party/licensed material and forbids verbatim
quoting), this podcast is the host's own content, so short attributed quotes from guests are
allowed -- see the system prompt in `chatbot.py`.

## Adding Episodes

Drop a new transcript `.txt` into `transcripts/` (must follow the `Speaker Name (mm:ss.mmm)`
turn-header format) and rerun `python ingest.py`, which wipes and rebuilds `chroma_db/`.
