"""Web app: type a question, watch the video from the exact moment it is explained."""
import sys
import streamlit as st
from qdrant_client import QdrantClient, models

st.set_page_config(page_title="YouTube RAG with Exact Timestamps", page_icon="🎬", layout="centered")

MODEL = "BAAI/bge-small-en-v1.5"          # must match the model used to build the index
LEAD_IN = 5                                # start a few seconds early so the sentence is not cut


@st.cache_resource(show_spinner="Connecting to Qdrant...")
def make_client(url, key):
    # Cached per (url, key): if the secrets change, a new connection is made automatically.
    return QdrantClient(url=url, api_key=key, timeout=60, check_compatibility=False)


def get_client():
    url = str(st.secrets["QDRANT_URL"]).strip()
    key = str(st.secrets["QDRANT_API_KEY"]).strip()
    problems = []
    if not url.startswith("https://") or "eyJ" in url:
        problems.append("QDRANT_URL must be the cluster address starting with https:// "
                        "(the API key may have been pasted there by mistake).")
    if len(key) < 100 or not key.startswith("eyJ"):
        problems.append("QDRANT_API_KEY does not look like a full API key.")
    if problems:
        raise ValueError(" ".join(problems))
    # Private diagnostics (app log only): facts about the secrets, never their full values.
    print(f"[diag] url_length={len(url)} url_ends_6333={url.endswith(':6333')} "
          f"key_length={len(key)} dots={key.count('.')} key_last4={key[-4:]}",
          file=sys.stderr, flush=True)
    return make_client(url, key)


def search(question, day, limit):
    flt = None
    if day != "All videos":
        flt = models.Filter(must=[models.FieldCondition(
            key="day", match=models.MatchValue(value=int(day.split()[-1])))])
    collection = st.secrets.get("QDRANT_COLLECTION", "dsa_videos")
    return get_client().query_points(
        collection,
        query=models.Document(text=question, model=MODEL),
        query_filter=flt,
        limit=limit,
        with_payload=True,
    ).points


st.title("🎬 YouTube RAG with Exact Timestamps")
st.write("Describe a part of the videos. The player opens at the moment where it is explained.")

question = st.text_input("What part do you want to watch?", placeholder="what is a for loop")
col1, col2 = st.columns(2)
day = col1.selectbox("Search in", ["All videos", "Day 1", "Day 2", "Day 3", "Day 4"])
limit = col2.slider("Number of results", 1, 5, 3)

if question:
    try:
        results = search(question, day, limit)
    except Exception as e:
        print(f"[diag] search failed: {e}", file=sys.stderr, flush=True)
        st.error("Could not reach Qdrant. The free cluster may be suspended (reactivate it in "
                 f"Qdrant Cloud) or the secrets are wrong.\n\nDetails: {e}")
        st.stop()
    if not results:
        st.info("Nothing found.")
    for i, p in enumerate(results, 1):
        pl = p.payload
        start = max(int(pl["start_seconds"]) - LEAD_IN, 0)
        st.subheader(f"{i}. {pl['video_title']}")
        st.caption(f"Video ID: {pl['video_id']}  |  Starts at {pl['start_label']}  |  match {p.score:.2f}")
        st.video(f"https://www.youtube.com/watch?v={pl['video_id']}", start_time=start)
        st.markdown(f"[Open on YouTube]({pl['url']})")
