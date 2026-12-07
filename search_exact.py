# Describe a part of the videos -> your browser opens the video at that exact moment.
import os
_here = os.path.dirname(os.path.abspath(__file__))
os.environ["HF_HOME"] = os.path.join(_here, "model_cache", "hf")
os.environ["FASTEMBED_CACHE_PATH"] = os.path.join(_here, "model_cache", "fastembed")
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import re, sys, webbrowser
from qdrant_client import QdrantClient, models

from config import load_config

CFG = load_config()
URL = CFG["qdrant_url"]
COLLECTION = CFG["collection"]
MODEL = CFG["embedding_model"]
TOP_K = 3
LEAD_IN = 5   # start this many seconds before the exact moment

key = input("Paste your Qdrant API key here, then press Enter: ")
key = key.strip().strip('"').strip("'").strip()
if len(key) < 100 or "..." in key or " " in key:
    sys.exit("ERROR: this does not look like a full API key.")
client = QdrantClient(url=URL, api_key=key, timeout=120, check_compatibility=False)
try:
    client.get_collections()
except Exception as e:
    sys.exit(f"ERROR: Qdrant rejected the connection ({e}).")
print("Connected. Describe a part of the videos and I will open it for you.")
print("Tip: to search one video only, start with the day, e.g.  day 2: what is a loop")
print("Type 'quit' to stop.\n")

while True:
    q = input("What part do you want to watch? ").strip()
    if q.lower() in ("quit", "exit", "q"):
        break
    if not q:
        continue
    flt = None
    m = re.match(r"day\s*(\d)\s*:\s*(.+)", q, re.I)
    if m:
        flt = models.Filter(must=[models.FieldCondition(key="day", match=models.MatchValue(value=int(m.group(1))))])
        q = m.group(2)
    res = client.query_points(COLLECTION, query=models.Document(text=q, model=MODEL),
                              query_filter=flt, limit=TOP_K, with_payload=True).points
    if not res:
        print("Nothing found.\n"); continue
    links = []
    print()
    for i, p in enumerate(res, 1):
        pl = p.payload
        t = max(pl["start_seconds"] - LEAD_IN, 0)
        link = f"https://www.youtube.com/watch?v={pl['video_id']}&t={t}s"
        links.append(link)
        print(f"{i}. {pl['video_title']}")
        print(f"   Video ID: {pl['video_id']}   Starts at: {pl['start_label']}")
        print(f"   {link}")
    print("\nOpening option 1 in your browser...")
    webbrowser.open(links[0])
    pick = input("Want a different one? Type 2 or 3 (or press Enter to ask something else): ").strip()
    if pick.isdigit() and 1 <= int(pick) <= len(links):
        webbrowser.open(links[int(pick) - 1])
    print()
