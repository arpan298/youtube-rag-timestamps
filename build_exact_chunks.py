# Builds chunks with EXACT video timestamps from caption files and uploads them to Qdrant.
# Needs, for each day, one caption file in this folder (or in Downloads):
#     DSA_Day1.en.vtt  (or DSA_Day1.vtt / DSA_Day1.srt)  ...  DSA_Day4.en.vtt
import os, re, sys, json

HERE = os.path.dirname(os.path.abspath(__file__))
from config import load_config

CFG = load_config()
COLLECTION = CFG["collection"]
MODEL = CFG["embedding_model"]
URL = CFG["qdrant_url"]
VIDEOS = CFG["videos_by_day"]
CHUNK_SECONDS = 75

TIME = re.compile(r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{1,3})\s*-->\s*(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{1,3})")

def _sec(h, m, s, ms):
    return int(h or 0) * 3600 + int(m) * 60 + int(s) + int(ms.ljust(3, "0")) / 1000

def parse_captions(text):
    """Returns [(start_sec, end_sec, text)], removing the repeated lines YouTube auto-captions contain."""
    cues, cur = [], None
    for line in text.replace("\r", "").split("\n"):
        m = TIME.search(line)
        if m:
            g = m.groups()
            cur = {"start": _sec(g[0], g[1], g[2], g[3]), "end": _sec(g[4], g[5], g[6], g[7]), "lines": []}
            cues.append(cur)
        elif cur is not None:
            l = re.sub(r"<[^>]+>", "", line).strip()
            if l and not l.isdigit():
                cur["lines"].append(l)
    segs, last_lines = [], []
    for c in cues:
        new = [l for l in c["lines"] if l not in last_lines]
        last_lines = c["lines"]
        if new:
            segs.append((c["start"], c["end"], " ".join(new)))
    return segs

def make_chunks(segs, chunk_seconds=CHUNK_SECONDS):
    chunks, cur, c_start = [], [], None
    for start, end, txt in segs:
        if c_start is None:
            c_start = start
        cur.append((end, txt))
        if end - c_start >= chunk_seconds:
            chunks.append((c_start, end, " ".join(t for _, t in cur)))
            cur, c_start = [], None
    if cur:
        chunks.append((c_start, cur[-1][0], " ".join(t for _, t in cur)))
    return chunks

def label(sec):
    sec = int(sec); h, r = divmod(sec, 3600); m, s = divmod(r, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"

def find_file(day):
    for d in (HERE, os.path.dirname(HERE)):
        for name in (f"DSA_Day{day}.en.vtt", f"DSA_Day{day}.vtt", f"DSA_Day{day}.srt", f"DSA_Day{day}.en.srt"):
            p = os.path.join(d, name)
            if os.path.exists(p):
                return p
    return None

def main():
    os.environ["HF_HOME"] = os.path.join(HERE, "model_cache", "hf")
    os.environ["FASTEMBED_CACHE_PATH"] = os.path.join(HERE, "model_cache", "fastembed")
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    from qdrant_client import QdrantClient, models

    points = []
    for day, (title, vid) in VIDEOS.items():
        path = find_file(day)
        if not path:
            print(f"Day {day}: no caption file found - skipping (looked for DSA_Day{day}.en.vtt)")
            continue
        chunks = make_chunks(parse_captions(open(path, encoding="utf-8", errors="ignore").read()))
        print(f"Day {day}: {len(chunks)} chunks from {os.path.basename(path)}")
        for i, (s, e, txt) in enumerate(chunks, 1):
            points.append({"id": day * 10000 + i, "text": txt, "payload": {
                "text": txt, "day": day, "video_title": title, "video_id": vid,
                "start_seconds": int(s), "end_seconds": int(e), "start_label": label(s),
                "url": f"https://www.youtube.com/watch?v={vid}&t={int(s)}s"}})
    if not points:
        sys.exit("ERROR: no caption files found. Put DSA_Day1.en.vtt ... in this folder first.")

    key = input("Paste your Qdrant API key here, then press Enter: ")
    key = key.strip().strip('"').strip("'").strip()
    if len(key) < 100 or "..." in key or " " in key:
        sys.exit("ERROR: this does not look like a full API key.")
    client = QdrantClient(url=URL, api_key=key, timeout=120, check_compatibility=False)
    try:
        client.get_collections()
    except Exception as e:
        sys.exit(f"ERROR: Qdrant rejected the connection ({e}).")
    print("Connected to Qdrant OK.")

    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)          # safe: only the new collection, rebuilt cleanly
    client.create_collection(COLLECTION, vectors_config=models.VectorParams(
        size=client.get_embedding_size(MODEL), distance=models.Distance.COSINE))
    client.upload_points(COLLECTION, points=[
        models.PointStruct(id=p["id"], vector=models.Document(text=p["text"], model=MODEL), payload=p["payload"])
        for p in points])
    print(f"DONE! Uploaded {len(points)} chunks with exact timestamps to '{COLLECTION}'.")

if __name__ == "__main__":
    main()
