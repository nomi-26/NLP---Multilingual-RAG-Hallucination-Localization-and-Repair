"""Serialize large-model work on the 8 GB CPU laptop."""
import threading
MODEL_LOCK = threading.RLock()
