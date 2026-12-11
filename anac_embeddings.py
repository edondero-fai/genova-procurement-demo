"""Build and read the embeddings shipped beside the modern ANAC export."""

import argparse
import hashlib
import sqlite3
from contextlib import closing
from pathlib import Path
from unicodedata import normalize

import numpy as np
from openai import OpenAI

from procurement import read_procurement

SOURCE_NAME = "ANAC_Comune_di_Genova_2024-2026.csv"
ARTIFACT_NAME = "ANAC_Descrizioni_Embeddings_2024-2026.sqlite3"
MODEL = "text-embedding-3-small"
DIMENSIONS = 512
BATCH_SIZE = 128
FORMAT = "nfkc-whitespace-v1/f32le-unit"


def description(title: str) -> str:
    return " ".join(normalize("NFKC", title).split())


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def source_hash(source: Path) -> str:
    return hashlib.sha256(source.read_bytes()).hexdigest()


def read_embeddings(path: Path, source_digest: str | None) -> dict[str, np.ndarray]:
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        metadata = dict(db.execute("SELECT key, value FROM metadata"))
        if (metadata.get("model"), metadata.get("dimensions"), metadata.get("format")) != (
            MODEL, str(DIMENSIONS), FORMAT,
        ) or (source_digest is not None and metadata.get("source_sha256") != source_digest):
            raise ValueError("Il file delle descrizioni vettoriali non corrisponde all’export o al modello.")
        vectors = {
            key: np.frombuffer(blob, dtype="<f4")
            for key, blob in db.execute("SELECT description_hash, description_embedding FROM embeddings")
        }
    if any(v.shape != (DIMENSIONS,) or not np.isclose(np.linalg.norm(v), 1, atol=1e-4)
           for v in vectors.values()):
        raise ValueError("Il file contiene vettori ANAC non validi.")
    return vectors


def build_embeddings(client: OpenAI, source: Path, output: Path) -> tuple[int, int]:
    # SQLite releases the refresh lock even if the builder is interrupted.
    with closing(sqlite3.connect(output.with_name(output.name + ".build-lock"), timeout=1)) as lock:
        lock.execute("BEGIN EXCLUSIVE")
        return refresh_embeddings(client, source, output)


def refresh_embeddings(client: OpenAI, source: Path, output: Path) -> tuple[int, int]:
    digest = source_hash(source)
    titles = {content_hash(title): title for lot in read_procurement(source) if (title := description(lot.title))}
    staging = output.with_name(output.name + ".build")
    try:
        existing = read_embeddings(output, None) if output.is_file() else {}
    except (ValueError, sqlite3.Error):
        existing = {}
    with closing(sqlite3.connect(staging)) as db:
        # A larger page fits several 2 KiB vectors with their row headers.
        db.execute("PRAGMA page_size = 16384")
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            db.execute("""CREATE TABLE IF NOT EXISTS embeddings (
                description_hash TEXT PRIMARY KEY, description_embedding BLOB NOT NULL
            )""")
            metadata = {"model": MODEL, "dimensions": str(DIMENSIONS), "format": FORMAT, "source_sha256": digest}
            previous = dict(db.execute("SELECT key, value FROM metadata"))
            if any(previous.get(key) != metadata[key] for key in ("model", "dimensions", "format")):
                db.execute("DELETE FROM embeddings")
            db.executemany("INSERT OR REPLACE INTO metadata VALUES (?, ?)", metadata.items())
            db.executemany("INSERT OR IGNORE INTO embeddings VALUES (?, ?)",
                           ((key, existing[key].tobytes()) for key in sorted(titles.keys() & existing.keys())))
            keys = {key for key, in db.execute("SELECT description_hash FROM embeddings")}
            db.executemany("DELETE FROM embeddings WHERE description_hash = ?", ((key,) for key in keys - titles.keys()))
        missing = sorted(titles.keys() - keys)
        for start in range(0, len(missing), BATCH_SIZE):
            batch = missing[start:start + BATCH_SIZE]
            response = client.embeddings.create(
                model=MODEL, dimensions=DIMENSIONS, encoding_format="float", input=[titles[key] for key in batch],
            )
            vectors = sorted(response.data, key=lambda item: item.index)
            if response.model != MODEL or [item.index for item in vectors] != list(range(len(batch))):
                raise ValueError("Risposta embedding non valida.")
            rows = []
            for key, item in zip(batch, vectors, strict=True):
                vector = np.asarray(item.embedding, dtype="<f4")
                norm = np.linalg.norm(vector)
                if vector.shape != (DIMENSIONS,) or not np.isfinite(norm) or norm <= 0:
                    raise ValueError("Vettore embedding non valido.")
                rows.append((key, (vector / norm).astype("<f4", copy=False).tobytes()))
            with db:
                db.executemany("INSERT INTO embeddings VALUES (?, ?)", rows)
    if read_embeddings(staging, digest).keys() != titles.keys() or source_hash(source) != digest:
        raise ValueError("La generazione non copre la versione corrente dell’export.")
    staging.replace(output)
    return len(titles), len(missing)


def main() -> None:
    datasets = Path(__file__).resolve().parent / "datasets"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=datasets / SOURCE_NAME)
    parser.add_argument("--output", type=Path, default=datasets / ARTIFACT_NAME)
    args = parser.parse_args()
    if args.source.resolve() == args.output.resolve():
        parser.error("L’export e il file degli embedding devono essere distinti.")
    with OpenAI(timeout=30, max_retries=2) as client:
        total, generated = build_embeddings(client, args.source, args.output)
    print(f"{args.output.name}: {total} descrizioni, {generated} vettori generati.")


if __name__ == "__main__":
    main()
