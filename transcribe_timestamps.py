# Transcribes your 4 lecture audio files and saves .srt files WITH exact timestamps.
# Run it with your Whisper environment's Python (see instructions). It can take an hour or more.
import os, sys, glob

HERE = os.path.dirname(os.path.abspath(__file__))
AUDIO_DIR = os.path.join(os.path.dirname(HERE), "DSA_Audio")   # Downloads\DSA_Audio
MODEL_SIZE = "base"          # "base" is fast; "small" is more accurate but slower
TASK = "translate"           # "translate" = English text (best for your English search model); "transcribe" = original language
ROOT = os.path.join(HERE, "model_cache", "whisper")
os.makedirs(ROOT, exist_ok=True)
os.environ["HF_HOME"] = os.path.join(HERE, "model_cache", "hf")
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

# Whisper needs ffmpeg. If it is not installed, look for an extracted ffmpeg folder in Downloads.
import shutil
if not shutil.which("ffmpeg"):
    found = glob.glob(os.path.join(os.path.dirname(HERE), "ffmpeg*", "**", "ffmpeg.exe"), recursive=True)
    if found:
        os.environ["PATH"] = os.path.dirname(found[0]) + os.pathsep + os.environ["PATH"]
        print("Using ffmpeg from:", os.path.dirname(found[0]))
    else:
        sys.exit("ERROR: ffmpeg not found. In Downloads, right-click the ffmpeg zip file, choose 'Extract All', "
                 "wait for it to finish, then run this script again.")

# audio files start with the prefix set in config.json (e.g. "004 - ..." = Day 1)
from config import load_config
PREFIX_TO_DAY = load_config()["audio_prefix_to_day"]

def srt_time(t):
    ms = int(round(t * 1000)); h, r = divmod(ms, 3600000); m, r = divmod(r, 60000); s, ms = divmod(r, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

def write_srt(segments, path):
    with open(path, "w", encoding="utf-8") as f:
        for i, (a, b, t) in enumerate(segments, 1):
            f.write(f"{i}\n{srt_time(a)} --> {srt_time(b)}\n{t.strip()}\n\n")

# pick whichever Whisper library is installed in this environment
engine = None
try:
    from faster_whisper import WhisperModel
    model = WhisperModel(MODEL_SIZE, device="cpu", compute_type="int8", download_root=ROOT)
    engine = "faster"
except Exception as e1:
    try:
        import whisper
        model = whisper.load_model(MODEL_SIZE, download_root=ROOT)
        engine = "openai"
    except Exception as e2:
        sys.exit("ERROR: no Whisper library found in this Python.\n"
                 f"  faster-whisper said: {e1}\n  openai-whisper said: {e2}\n"
                 "Run this script with your whisper-env Python (see the instructions).")
print("Using Whisper engine:", engine)

audio_files = [p for p in glob.glob(os.path.join(AUDIO_DIR, "*"))
               if os.path.isfile(p) and not p.lower().endswith((".txt", ".srt", ".vtt", ".json"))]
if not audio_files:
    sys.exit(f"ERROR: no audio files found in {AUDIO_DIR}")

for path in sorted(audio_files):
    day = PREFIX_TO_DAY.get(os.path.basename(path)[:3])
    if not day:
        continue
    out = os.path.join(HERE, f"DSA_Day{day}.srt")
    if os.path.exists(out):
        print(f"Day {day}: {os.path.basename(out)} already exists - skipping")
        continue
    print(f"\nDay {day}: transcribing {os.path.basename(path)} ... (this takes a while)")
    segs = []
    if engine == "faster":
        gen, info = model.transcribe(path, task=TASK, vad_filter=True)
        for s in gen:
            segs.append((s.start, s.end, s.text))
            if len(segs) % 50 == 0:
                print(f"   ...reached {int(s.end // 60)} min")
    else:
        res = model.transcribe(path, task=TASK, fp16=False, verbose=False)
        segs = [(s["start"], s["end"], s["text"]) for s in res["segments"]]
    write_srt(segs, out)
    print(f"Day {day}: saved {os.path.basename(out)} ({len(segs)} segments)")

print("\nDONE! Now run: python build_exact_chunks.py")
