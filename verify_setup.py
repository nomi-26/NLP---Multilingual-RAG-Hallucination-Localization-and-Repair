r"""Run against the live localhost server: .venv\Scripts\python verify_setup.py."""
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
from urllib.request import urlopen

import chromadb
from chromadb.config import Settings

ROOT = Path(__file__).resolve().parent
EXPECTED_HTML_HASH = "0d28759ee2eaf7dac01d5aa95a61f277e04f2135de852217d819b3a69ae223fd"

for route in ("/", "/ClaimCheck.html"):
    with urlopen("http://127.0.0.1:8000" + route, timeout=15) as response:
        assert response.status == 200
        assert "text/html" in response.headers["Content-Type"]
        assert response.read() == (ROOT / 'ClaimCheck.html').read_bytes()
    print(f"PASS {route}: current dashboard served exactly")

with urlopen("http://127.0.0.1:8000/api/health", timeout=15) as response:
    health = json.load(response)
    assert response.status == 200 and health["status"] == "ok"
    assert health['generation_provider'] == 'local'
    assert health['device'] == 'cpu'
    print("PASS /api/health:", health)

# Exercise real writes and nearest-neighbor retrieval using supplied vectors.
# Isolated storage keeps synthetic test data out of the app's databases.
with tempfile.TemporaryDirectory() as folder:
    database = Path(folder) / "test.sqlite3"
    kannada = "\u0c95\u0ca8\u0ccd\u0ca8\u0ca1"
    with closing(sqlite3.connect(database)) as connection, connection:
        connection.execute("CREATE TABLE texts (content TEXT)")
        connection.execute("INSERT INTO texts VALUES (?)", (kannada,))
    with closing(sqlite3.connect(database)) as connection:
        assert connection.execute("SELECT content FROM texts").fetchone()[0] == kannada
    print("PASS SQLite: committed Kannada text survives reopening")

# Chroma holds Windows file handles until process exit; use its own temp folder.
chroma_folder = tempfile.mkdtemp(prefix="claimcheck-chroma-check-")
client = chromadb.PersistentClient(path=chroma_folder, settings=Settings(anonymized_telemetry=False))
collection = client.create_collection("verification", embedding_function=None)
collection.add(ids=["en", "kn"], documents=["English", kannada], embeddings=[[1., 0.], [0., 1.]])
result = collection.query(query_embeddings=[[0., 1.]], n_results=1)
assert result["ids"][0] == ["kn"]
assert result["documents"][0] == [kannada]
client.delete_collection("verification")
print("PASS Chroma: explicit vector insertion and Kannada retrieval")
print("Temporary Chroma directory (safe to remove after this process exits):", chroma_folder)
