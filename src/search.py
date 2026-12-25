import json
import time
from functools import lru_cache

from build_index import DB_DIR, MODELS

import chromadb
from sentence_transformers import SentenceTransformer


# -----------------------------------------
# 1. Configuration
# -----------------------------------------

METHODS = ("section", "fixed")

INITIAL_THRESHOLDS = {
    "bge": 0.55,
    "minilm": 0.35
}


# -----------------------------------------
# 2. Connect to the existing database
# -----------------------------------------

@lru_cache(maxsize=1)
def get_client():

    if not DB_DIR.is_dir():
        raise FileNotFoundError(
            f"ChromaDB directory missing: {DB_DIR}"
        )

    return chromadb.PersistentClient(
        path=str(DB_DIR)
    )


# -----------------------------------------
# 3. Load and cache embedding models
# -----------------------------------------

@lru_cache(maxsize=2)
def load_model(model_key):

    if model_key not in MODELS:
        raise ValueError(f"Unknown model: {model_key}")

    print(f"\nLoading model: {MODELS[model_key]}")

    return SentenceTransformer(
        MODELS[model_key]
    )


# -----------------------------------------
# 4. Access the correct collection
# -----------------------------------------

@lru_cache(maxsize=4)
def get_collection(model_key, method):

    if model_key not in MODELS:
        raise ValueError("Invalid embedding model")

    if method not in METHODS:
        raise ValueError("Invalid chunking method")

    client = get_client()

    collection_name = f"lawrag_{model_key}_{method}"

    collection = client.get_collection(
        name=collection_name,
        embedding_function=None
    )

    metadata = collection.metadata or {}

    if metadata.get("model") != MODELS[model_key]:
        raise ValueError("Embedding model mismatch")

    if metadata.get("chunking") != method:
        raise ValueError("Chunking method mismatch")

    if metadata.get("hnsw:space") != "cosine":
        raise ValueError("Unexpected distance metric")

    if collection.count() == 0:
        raise ValueError("Collection is empty")

    return collection


# -----------------------------------------
# 5. Convert the question into an embedding
# -----------------------------------------

def embed_query(question, model_key):

    model = load_model(model_key)

    embedding = model.encode(
        [question],
        normalize_embeddings=True,
        show_progress_bar=False
    )

    return embedding[0].tolist()


# -----------------------------------------
# 6. Retrieve relevant passages
# -----------------------------------------

def search(
    question,
    model_key="bge",
    method="section",
    top_k=5
):

    question = question.strip()

    if not question:
        raise ValueError("Question cannot be empty")

    if type(top_k) is not int or top_k <= 0:
        raise ValueError("top_k must be a positive integer")

    collection = get_collection(model_key, method)

    if top_k > collection.count():
        raise ValueError("top_k exceeds collection size")

    # Load the model before measuring search time.

    load_model(model_key)

    start_time = time.perf_counter()

    query_embedding = embed_query(
        question,
        model_key
    )

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    elapsed = time.perf_counter() - start_time

    matches = []

    for i, chunk_id in enumerate(results["ids"][0]):

        metadata = results["metadatas"][0][i]

        distance = results["distances"][0][i]

        similarity = 1 - distance

        matches.append({
            "rank": i + 1,
            "chunk_id": chunk_id,
            "act": metadata["act"],
            "sections": json.loads(
                metadata["sections"]
            ),
            "titles": json.loads(
                metadata["titles"]
            ),
            "pages": json.loads(
                metadata["pages"]
            ),
            "start_page": metadata["start_page"],
            "end_page": metadata["end_page"],
            "score": similarity,
            "text": results["documents"][0][i]
        })

    threshold = INITIAL_THRESHOLDS[model_key]

    best_score = matches[0]["score"] if matches else None

    passes_threshold = (
        best_score is not None
        and best_score >= threshold
    )

    return {
        "question": question,
        "model": model_key,
        "method": method,
        "top_k": top_k,
        "threshold": threshold,
        "passes_threshold": passes_threshold,
        "best_score": best_score,
        "search_time_ms": round(elapsed * 1000, 2),
        "results": matches
    }


# -----------------------------------------
# 7. Display search results
# -----------------------------------------

def display_results(response, show_text=False):

    print("\n" + "=" * 65)

    print("Question:", response["question"])
    print("Model:", response["model"])
    print("Chunking:", response["method"])
    print("Top K:", response["top_k"])
    print("Search time:", response["search_time_ms"], "ms")
    print("Initial threshold:", response["threshold"])

    print(
        "Passes threshold:",
        response["passes_threshold"]
    )

    print("=" * 65)

    for result in response["results"]:

        print(f"\nRank {result['rank']}")

        print("Chunk ID:", result["chunk_id"])

        print(
            f"Similarity: {result['score']:.4f}"
        )

        print("Act:", result["act"])

        print(
            "Sections:",
            ", ".join(result["sections"])
        )

        print(
            "Titles:",
            " | ".join(result["titles"])
        )

        print("Pages:", result["pages"])

        if show_text:
            print("Passage:", result["text"][:500])

        print("-" * 65)


# -----------------------------------------
# 8. Check for the expected source
# -----------------------------------------

def find_expected_rank(response, expected_act, expected_section):

    for result in response["results"]:

        if (
            result["act"] == expected_act
            and expected_section in result["sections"]
        ):
            return result["rank"]

    return None


# -----------------------------------------
# 9. Combined retrieval smoke test
# -----------------------------------------

def main():

    relevant_question = (
        "Is an agreement made through email legally valid?"
    )

    unrelated_question = (
        "How do I bake a chocolate cake?"
    )

    expected_act = "Information Technology Act, 2000"

    expected_section = "10A"

    summary = []

    print("\nStarting LawRAG semantic search test...")

    for model_key in MODELS:

        for method in METHODS:

            relevant = search(
                question=relevant_question,
                model_key=model_key,
                method=method,
                top_k=5
            )

            expected_rank = find_expected_rank(
                relevant,
                expected_act,
                expected_section
            )

            unrelated = search(
                question=unrelated_question,
                model_key=model_key,
                method=method,
                top_k=5
            )

            if len(relevant["results"]) != 5:
                raise ValueError(
                    "Expected five relevant-query results"
                )

            if len(unrelated["results"]) != 5:
                raise ValueError(
                    "Expected five unrelated-query results"
                )

            if model_key == "bge" and method == "section":

                display_results(
                    relevant,
                    show_text=True
                )

                display_results(
                    unrelated,
                    show_text=False
                )

            summary.append({
                "model": model_key,
                "method": method,
                "expected_rank": expected_rank,
                "relevant_score": relevant["best_score"],
                "relevant_pass": relevant["passes_threshold"],
                "unrelated_score": unrelated["best_score"],
                "unrelated_pass": unrelated["passes_threshold"],
                "search_time": relevant["search_time_ms"]
            })

    print("\n" + "=" * 65)
    print("SEMANTIC SEARCH SUMMARY")
    print("=" * 65)

    for row in summary:

        print(
            f"\n{row['model'].upper()} | "
            f"{row['method'].upper()}"
        )

        print(
            "IT Section 10A rank:",
            row["expected_rank"]
            if row["expected_rank"] is not None
            else "Not found in top 5"
        )

        print(
            f"Email question score: "
            f"{row['relevant_score']:.4f}"
        )

        print(
            "Email passes threshold:",
            row["relevant_pass"]
        )

        print(
            f"Cake question score: "
            f"{row['unrelated_score']:.4f}"
        )

        print(
            "Cake passes threshold:",
            row["unrelated_pass"]
        )

        print(
            "Email search time:",
            row["search_time"],
            "ms"
        )

    print("\nAll four retrieval configurations tested.")


if __name__ == "__main__":
    main()