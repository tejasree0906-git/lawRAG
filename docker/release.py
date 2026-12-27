"""Build one CPU index, then verify it before accepting questions."""
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

import numpy as np
import build_chunks
import build_index
import chunk
import extract
import generate
import grounding
import search
from pdf_checks import verify_pdfs

REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL = search.MODELS["minilm"]
CACHE = ROOT / "model_cache" / "hub" / ("models--" + MODEL.replace("/", "--"))
SNAPSHOT = CACHE / "snapshots" / REVISION
REF = CACHE / "refs" / "main"
DATA = ROOT / "data" / "processed"
REPORT = DATA / "release.json"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory():
    paths = [ROOT / "installed.txt", ROOT / "app/app.py", ROOT / "data/MANIFEST.md",
             ROOT / "tests/pdf_checks.py", Path(__file__)]
    for directory, pattern in [(ROOT / "src", "*.py"), (ROOT / "data/raw", "*.pdf"),
                               (DATA, "*.jsonl"), (SNAPSHOT, "**/*")]:
        paths.extend(p for p in directory.glob(pattern) if p.is_file())
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(paths)}


def encode_documents():
    pages = extract.extract_pages()
    cleaned = [dict(p, text=chunk.join_split_headings(chunk.clean_text(p["text"]))) for p in pages]
    sections = chunk.extract_all_sections(cleaned, chunk.find_all_headings(cleaned))
    chunk.validate_sections(sections)
    build_chunks.locate_sections(sections, build_chunks.build_page_map(pages))
    rows = build_chunks.create_section_chunks(sections)
    build_chunks.validate_chunks(rows, build_chunks.SECTION_SIZE, "section")
    require((len(pages), len(sections), len(rows)) == (111, 247, 435), "Unexpected document counts")
    for name, records in [("pages", pages), ("sections", sections), ("section_chunks", rows)]:
        with (DATA / (name + ".jsonl")).open("w", encoding="utf8") as out:
            for record in records:
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
    return build_index.load_chunks("section_chunks.jsonl")


def index_digest(rows, data_hash, model):
    collection = search.get_collection("minilm", "section")
    require(collection.metadata.get("dataset_hash") == data_hash, "Index dataset mismatch")
    stored = collection.get(include=["documents", "metadatas", "embeddings"])
    positions = {key: i for i, key in enumerate(stored["ids"])}
    require(len(positions) == len(rows) == 435, "Index count mismatch")
    checksum = hashlib.sha256()
    for row in rows:
        i = positions[row["chunk_id"]]
        require(stored["documents"][i] == row["text"] and
                stored["metadatas"][i] == build_index.prepare_metadata(row), "Index record mismatch")
        vector = np.asarray(stored["embeddings"][i], dtype="<f4")
        require(vector.shape == (384,) and np.isfinite(vector).all(), "Invalid embedding")
        checksum.update(row["chunk_id"].encode())
        checksum.update(vector.tobytes())
    # Independently compare a stored embedding from each Act with the active encoder.
    samples = list({row["act"]: row for row in rows}.values())
    vectors = model.encode([r["text"] for r in samples], normalize_embeddings=True)
    for row, vector in zip(samples, vectors, strict=True):
        original = stored["embeddings"][positions[row["chunk_id"]]]
        require(float(np.dot(original, vector)) > 0.9999, "Encoder and index disagree")
    return checksum.hexdigest()


def build():
    from huggingface_hub import snapshot_download
    snapshot_download(MODEL, revision=REVISION, max_workers=2,
                      allow_patterns=["*.json", "vocab.txt", "model.safetensors"])
    REF.parent.mkdir(parents=True, exist_ok=True)
    REF.write_text(REVISION, encoding="ascii")
    model = search.SentenceTransformer(str(SNAPSHOT), device="cpu")
    rows, data_hash = encode_documents()
    info = build_index.build_collection(search.get_client(), model, "minilm", "section", rows, data_hash)
    require(info["truncated_chunks"] == 0, "Truncated passages")
    info.update(index_sha256=index_digest(rows, data_hash, model), encoder_revision=REVISION,
                generator=generate.MODEL, rules_sha256=hashlib.sha256(generate.RULES.encode()).hexdigest(),
                threshold=search.INITIAL_THRESHOLDS["minilm"], files=inventory())
    REPORT.write_text(json.dumps(info, indent=2, sort_keys=True), encoding="utf8")


def verify():
    info = json.loads(REPORT.read_text(encoding="utf8"))
    require(REF.read_text(encoding="ascii").strip() == info["encoder_revision"] == REVISION,
            "Encoder revision mismatch")
    require(info["files"] == inventory(), "Release file mismatch")
    rows, data_hash = build_index.load_chunks("section_chunks.jsonl")
    require(info["dataset_hash"] == data_hash, "Chunk hash mismatch")
    grounding.library()
    checksum = index_digest(rows, data_hash, search.load_model("minilm"))
    require(checksum == info["index_sha256"], "Index vector mismatch")
    print("Verified release", os.environ["LAWRAG_RELEASE_SHA"], checksum)


if __name__ == "__main__":
    verify_pdfs()
    if sys.argv[1:] == ["build"]:
        build()
    elif sys.argv[1:] in (["check"], ["serve"]):
        verify()
        if sys.argv[1] == "serve":
            os.execl(sys.executable, sys.executable, "-m", "streamlit", "run", "app/app.py",
                     "--server.address=0.0.0.0", "--server.port=8501",
                     "--server.headless=true", "--server.fileWatcherType=none")
    else:
        raise SystemExit("Choose build, check or serve")
