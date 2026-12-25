import os
import json
import hashlib
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

os.environ.setdefault(
    "HF_HOME",
    str(ROOT / "model_cache")
)

import chromadb
from sentence_transformers import SentenceTransformer


# -----------------------------------------
# 1. Configuration
# -----------------------------------------

DATA_DIR = ROOT / "data" / "processed"
DB_DIR = ROOT / "chroma_db"

BATCH_SIZE = 32

MODELS = {
    "bge": "BAAI/bge-small-en-v1.5",
    "minilm": "sentence-transformers/all-MiniLM-L6-v2"
}

CHUNK_FILES = {
    "section": "section_chunks.jsonl",
    "fixed": "fixed_chunks.jsonl"
}


# -----------------------------------------
# 2. Load and identify the dataset
# -----------------------------------------

def load_chunks(filename):

    filepath = DATA_DIR / filename

    with filepath.open(encoding="utf-8") as file:

        chunks = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    if not chunks:
        raise ValueError(f"Empty dataset: {filename}")

    ids = [chunk["chunk_id"] for chunk in chunks]

    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate IDs in {filename}")

    if any(not chunk["text"].strip() for chunk in chunks):
        raise ValueError(f"Empty text in {filename}")

    dataset_hash = hashlib.sha256(
        filepath.read_bytes()
    ).hexdigest()

    return chunks, dataset_hash


# -----------------------------------------
# 3. Prepare metadata for ChromaDB
# -----------------------------------------

def prepare_metadata(chunk):

    return {
        "act": chunk["act"],

        "sections": json.dumps(
            chunk["sections"],
            ensure_ascii=False
        ),

        "titles": json.dumps(
            chunk["titles"],
            ensure_ascii=False
        ),

        "pages": json.dumps(chunk["pages"]),

        "section_start_pages": json.dumps(
            chunk["section_start_pages"]
        ),

        "start_page": chunk["start_page"],
        "end_page": chunk["end_page"],

        "start_char": chunk["start_char"],
        "end_char": chunk["end_char"],

        "method": chunk["method"]
    }


# -----------------------------------------
# 4. Check model input lengths
# -----------------------------------------

def check_token_lengths(model, chunks):

    limit = model.max_seq_length
    too_long = 0

    for i in range(0, len(chunks), BATCH_SIZE):

        batch = chunks[i:i + BATCH_SIZE]

        texts = [chunk["text"] for chunk in batch]

        tokens = model.tokenizer(
            texts,
            truncation=False,
            padding=False,
            return_length=True
        )

        too_long += sum(
            length > limit
            for length in tokens["length"]
        )

    print(f"Model token limit: {limit}")
    print(f"Chunks exceeding token limit: {too_long}")

    if too_long:
        print(
            "WARNING: Some embeddings will use truncated text."
        )

    return too_long


# -----------------------------------------
# 5. Create and populate a collection
# -----------------------------------------

def build_collection(
    client,
    model,
    model_key,
    method,
    chunks,
    dataset_hash
):

    collection_name = f"lawrag_{model_key}_{method}"

    print("\n" + "=" * 50)
    print(f"Building: {collection_name}")
    print(f"Input chunks: {len(chunks)}")

    start_time = time.perf_counter()

    too_long = check_token_lengths(model, chunks)

    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=None,
        metadata={
            "hnsw:space": "cosine",
            "model": MODELS[model_key],
            "chunking": method,
            "dataset_hash": dataset_hash
        }
    )

    metadata = collection.metadata

    if (
        metadata.get("model") != MODELS[model_key]
        or metadata.get("chunking") != method
        or metadata.get("dataset_hash") != dataset_hash
        or metadata.get("hnsw:space") != "cosine"
    ):

        raise ValueError(
            f"Existing collection configuration mismatch: "
            f"{collection_name}"
        )

    total = len(chunks)

    for i in range(0, total, BATCH_SIZE):

        batch = chunks[i:i + BATCH_SIZE]

        texts = [
            chunk["text"]
            for chunk in batch
        ]

        ids = [
            chunk["chunk_id"]
            for chunk in batch
        ]

        metadatas = [
            prepare_metadata(chunk)
            for chunk in batch
        ]

        embeddings = model.encode(
            texts,
            batch_size=BATCH_SIZE,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings.tolist(),
            metadatas=metadatas
        )

        completed = min(i + BATCH_SIZE, total)

        print(
            f"Indexed {completed}/{total}",
            end="\r"
        )

    print()

    if collection.count() != total:
        raise ValueError(
            f"Collection count mismatch: {collection_name}"
        )

    stored = collection.get(
        include=["documents", "metadatas"]
    )

    saved_records = {
        record_id: (document, metadata)
        for record_id, document, metadata in zip(
            stored["ids"],
            stored["documents"],
            stored["metadatas"]
        )
    }

    for chunk in chunks:

        expected = (
            chunk["text"],
            prepare_metadata(chunk)
        )

        if saved_records.get(chunk["chunk_id"]) != expected:
            raise ValueError(
                f"Stored record mismatch: {chunk['chunk_id']}"
            )

    sample = collection.get(
        limit=1,
        include=["embeddings"]
    )

    dimensions = len(sample["embeddings"][0])

    if dimensions != 384:
        raise ValueError(
            f"Unexpected embedding dimension: {dimensions}"
        )

    elapsed = time.perf_counter() - start_time

    print(f"Stored vectors: {collection.count()}")
    print(f"Embedding dimensions: {dimensions}")
    print(f"Build time: {elapsed:.2f} seconds")
    print("Collection verification passed!")

    return {
        "collection": collection_name,
        "model": MODELS[model_key],
        "method": method,
        "chunks": total,
        "dimensions": dimensions,
        "token_limit": model.max_seq_length,
        "truncated_chunks": too_long,
        "dataset_hash": dataset_hash,
        "build_seconds": round(elapsed, 2)
    }


# -----------------------------------------
# 6. Main indexing pipeline
# -----------------------------------------

def main():

    print("Starting LawRAG vector indexing...")

    client = chromadb.PersistentClient(
        path=str(DB_DIR)
    )

    datasets = {}

    for method, filename in CHUNK_FILES.items():

        chunks, dataset_hash = load_chunks(filename)

        datasets[method] = (chunks, dataset_hash)

        print(f"{method} chunks: {len(chunks)}")

    results = []

    for model_key, model_name in MODELS.items():

        print(f"\nLoading model: {model_name}")

        model = SentenceTransformer(model_name)

        for method, dataset in datasets.items():

            chunks, dataset_hash = dataset

            result = build_collection(
                client=client,
                model=model,
                model_key=model_key,
                method=method,
                chunks=chunks,
                dataset_hash=dataset_hash
            )

            results.append(result)

        del model

    report_path = DATA_DIR / "index_report.json"

    with report_path.open("w", encoding="utf-8") as file:

        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n" + "=" * 50)
    print("INDEXING SUMMARY")
    print("=" * 50)

    for result in results:

        print(
            f"{result['collection']} | "
            f"{result['chunks']} vectors | "
            f"{result['build_seconds']} seconds | "
            f"{result['truncated_chunks']} truncated"
        )

    print("\nAll four collections built and verified.")
    print(f"Database: {DB_DIR}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()