"""Loads project settings from config.json (copy config.example.json to config.json first)."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def load_config():
    path = os.path.join(HERE, "config.json")
    if not os.path.exists(path):
        sys.exit("ERROR: config.json not found. Copy config.example.json to config.json "
                 "and fill in your Qdrant cluster URL and your videos.")
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    if "YOUR-CLUSTER" in cfg.get("qdrant_url", ""):
        sys.exit("ERROR: edit config.json and set qdrant_url to your own Qdrant cluster URL.")
    cfg["videos_by_day"] = {v["day"]: (v["title"], v["video_id"]) for v in cfg["videos"]}
    cfg["audio_prefix_to_day"] = {v["audio_prefix"]: v["day"] for v in cfg["videos"] if v.get("audio_prefix")}
    return cfg
