import os
from dotenv import load_dotenv
import streamlit as st
import anthropic

from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_chroma import Chroma

load_dotenv()

# ---------------------------------------------------------------------------
# CONFIG  (must match ingest.py)
# ---------------------------------------------------------------------------
PERSIST_DIR = "./chroma_db"
COLLECTION = "irreplaceable_podcast"
EMBED_MODEL = "BAAI/bge-base-en-v1.5"  # ONNX model, no torch/GPU needed; must match ingest.py
TOP_K = 6          # number of chunks to retrieve per query
LOGO_PATH = "assets/Irreplaceable Youtube Thumbnail.png"

# ---------------------------------------------------------------------------
# PAGE SETUP
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Irreplaceable Podcast Chatbot", layout="wide")

header_col, logo_col = st.columns([4, 1])
with header_col:
    st.title("🎙️ Irreplaceable Podcast Chatbot")
    st.write(
        "Ask me about the human traits organizations need to win in the age of AI, "
        "drawn from the guest conversations on the Irreplaceable podcast."
    )
with logo_col:
    if os.path.exists(LOGO_PATH):
        st.image(LOGO_PATH, use_container_width=True)

claude_api_key = os.getenv("ANTHROPIC_API_KEY")
if not claude_api_key:
    st.error("❌ No API key found. Set ANTHROPIC_API_KEY in your environment.")
    st.stop()


# ---------------------------------------------------------------------------
# VECTOR STORE  (cached for the session)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading podcast knowledge base...")
def load_vectorstore():
    if not os.path.exists(PERSIST_DIR):
        return None
    embeddings = FastEmbedEmbeddings(model_name=EMBED_MODEL)
    return Chroma(
        collection_name=COLLECTION,
        persist_directory=PERSIST_DIR,
        embedding_function=embeddings,
    )


vectorstore = load_vectorstore()

if vectorstore is None:
    st.warning(
        "⚠️ No vector store found. Run `python ingest.py` first to build the knowledge base."
    )
    st.stop()


# ---------------------------------------------------------------------------
# RETRIEVAL
# ---------------------------------------------------------------------------
def retrieve_context(query: str) -> tuple[str, list[dict]]:
    """
    Returns (formatted_context_string, list_of_unique_sources).
    Each chunk is labelled with its episode, speakers, and approximate
    timestamp range so Claude can cite exactly where an answer came from.
    """
    results = vectorstore.similarity_search(query, k=TOP_K)

    if not results:
        return "", []

    context_blocks = []
    seen = set()
    sources = []

    for i, doc in enumerate(results, 1):
        meta = doc.metadata
        episode_label = meta.get("episode_label", "Unknown episode")
        speakers = meta.get("speakers", "")
        start_ts = meta.get("start_ts", "?")
        end_ts = meta.get("end_ts", "?")

        label = f'{episode_label} — {speakers} — {start_ts}–{end_ts}'
        context_blocks.append(f"[Excerpt {i} — {label}]\n{doc.page_content}")

        key = (episode_label, start_ts)
        if key not in seen:
            seen.add(key)
            sources.append(
                {
                    "episode_label": episode_label,
                    "speakers": speakers,
                    "start_ts": start_ts,
                    "end_ts": end_ts,
                }
            )

    return "\n\n".join(context_blocks), sources


# ---------------------------------------------------------------------------
# CHAT HISTORY
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ---------------------------------------------------------------------------
# MAIN CHAT LOOP
# ---------------------------------------------------------------------------
user_input = st.chat_input("Ask about the Irreplaceable podcast episodes...")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                context, sources = retrieve_context(user_input)

                if context:
                    context_section = f"""Use these retrieved podcast excerpts as your primary knowledge base. Each excerpt is labelled with its episode, speaker(s), and approximate timestamp range.

<retrieved_excerpts>
{context}
</retrieved_excerpts>
"""
                else:
                    context_section = (
                        "No relevant excerpts were found in the podcast transcripts for this query. "
                        "Answer from your general knowledge and say so explicitly."
                    )

                system_prompt = f"""You are an assistant with deep knowledge of the "Irreplaceable" podcast, hosted by Anthony Matejczyk, which explores the human traits organizations need to win in the age of AI.

{context_section}

Rules you must follow in every response:
1. This is the host's own podcast content, so short, attributed direct quotes from guests are welcome when they capture a point well -- but don't wall-quote an entire excerpt; paraphrase and synthesize as the default, and quote sparingly for color or precision.
2. When you draw on a point from a retrieved excerpt, cite it inline as (Episode N, Speaker Name, ~mm:ss), using the exact episode/speaker/timestamp shown in the excerpt label.
3. If multiple episodes or speakers made the same point, cite all of them.
4. If a question is not covered by the retrieved excerpts, say so clearly and answer from your general knowledge without fabricating citations.
5. Be concise, practical, and use plain language."""

                history = [
                    {"role": m["role"], "content": m["content"]}
                    for m in st.session_state.messages
                ]

                client = anthropic.Anthropic(api_key=claude_api_key)
                response = client.messages.create(
                    model="claude-sonnet-4-6",
                    max_tokens=1024,
                    system=system_prompt,
                    messages=history,
                )

                answer = response.content[0].text
                st.markdown(answer)

                if sources:
                    with st.expander("🎧 Sources retrieved for this answer"):
                        for s in sources:
                            st.markdown(
                                f"- **{s['episode_label']}** — {s['speakers']} "
                                f"({s['start_ts']}–{s['end_ts']})"
                            )

                st.session_state.messages.append(
                    {"role": "assistant", "content": answer}
                )

            except Exception as e:
                st.error(f"Error: {e}")
