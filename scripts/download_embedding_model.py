"""Repeatable, resumable official BGE-M3 download (about 2.3 GB)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from embeddings import download_model, MODEL_PATH, MODEL_REVISION

if __name__ == '__main__':
    download_model()
    (MODEL_PATH / 'download-complete.txt').write_text(MODEL_REVISION)
    print('BGE-M3 downloaded:', MODEL_REVISION, flush=True)
