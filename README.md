# YouTube RAG with Exact Timestamps

[![Live demo](https://img.shields.io/badge/live%20demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://youtube-rag-timestamps.streamlit.app)

Ask a question about a YouTube playlist and get the **video opened at the exact moment** where the topic is explained.

Instead of returning text, this project returns a link such as `youtube.com/watch?v=VIDEO_ID&t=SECONDS`, so you watch the explanation itself.

## Features

- Exact timestamps from Whisper speech recognition (not estimates)
- Time-based chunks that keep their start time and video ID
- Semantic search by meaning, using embeddings and the Qdrant vector database
- Opens the best match in your browser, at the right second
- Search one video only by starting the question with its day, for example `day 2: what is a loop`

## How it works

```mermaid
flowchart LR
    A[Lecture audio] --> B[Whisper]
    B --> C[".srt files with timestamps"]
    C --> D["75-second chunks<br/>start time + video ID"]
    D --> E["Embeddings<br/>bge-small-en-v1.5"]
    E --> F[(Qdrant)]
    G[Your question] --> H[Embed question]
    H --> F
    F --> I["Best match"]
    I --> J["Open YouTube at t=seconds"]
```

## Requirements

- Python 3.11+
- [ffmpeg](https://ffmpeg.org/download.html) (needed by Whisper)
- A free [Qdrant Cloud](https://cloud.qdrant.io) cluster and an API key

## Setup

```bash
pip install -r requirements.txt          # search and web app
pip install -r requirements-ingest.txt   # only needed to transcribe with Whisper
```

1. Copy `config.example.json` to `config.json`.
2. In `config.json`, set `qdrant_url` to your cluster URL and list your videos (`day`, `title`, `video_id`, `audio_prefix`).

`config.json` is ignored by Git, so your cluster address stays private. Your Qdrant API key is never stored: the scripts ask for it each time they run.

## Usage

```bash
python transcribe_timestamps.py   # audio -> DSA_Day1.srt, DSA_Day2.srt, ...
python build_exact_chunks.py      # .srt -> chunks -> embeddings -> Qdrant
python search_exact.py            # ask a question, open the video at that moment
```

Example of the search output (illustrative):

```
What part do you want to watch? what is a for loop

1. Day 2 - Patterns, If-Else, Loops
   Video ID: VIDEO_ID   Starts at: 12:34
   https://www.youtube.com/watch?v=VIDEO_ID&t=749s
```

## Web app

```bash
streamlit run app.py
```

Create `.streamlit/secrets.toml` (ignored by Git) with:

```toml
QDRANT_URL = "https://YOUR-CLUSTER-ID.REGION.aws.cloud.qdrant.io:6333"
QDRANT_API_KEY = "your-read-only-key"
QDRANT_COLLECTION = "dsa_videos"
```

Use a **read-only** API key for the web app. To host it free, deploy `app.py` on Streamlit Community Cloud and paste the same three lines into the app's **Secrets** setting.

**Live demo:** [youtube-rag-timestamps.streamlit.app](https://youtube-rag-timestamps.streamlit.app)

## Project structure

| File | Purpose |
|---|---|
| `transcribe_timestamps.py` | Transcribes audio with Whisper and saves `.srt` files |
| `build_exact_chunks.py` | Builds time-based chunks and uploads them to Qdrant |
| `search_exact.py` | Semantic search that opens the video at the matching second |
| `app.py` | Streamlit web app: search box and a video player that starts at the matching second |
| `config.py` | Loads settings from `config.json` |
| `config.example.json` | Template for your own `config.json` |

## Limitations

- Audio files must be downloaded and named by hand (see `audio_prefix` in the config).
- Tested on a 4-video playlist of lectures.
- Transcripts and audio are not included in this repository.

## Roadmap

- [ ] One command that takes a playlist link, downloads the audio, transcribes it and indexes it
- [x] Web page with the YouTube player starting at the matching second
- [ ] Optional LLM summary of the matched section
- [ ] Multilingual embeddings

## License

MIT, see [LICENSE](LICENSE).
