"""Run the 12 LawRAG retrieval comparisons on the 30 tuning questions."""

import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
TUNING = ROOT / "data" / "evaluation" / "tuning.jsonl"
STORE = ROOT / "mlruns"
EXPERIMENT = "LawRAG-retrieval"

# Use the same local models and search function as the app.
os.environ["HF_HOME"] = str(ROOT / "model_cache")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
sys.path.insert(0, str(ROOT / "src"))

import mlflow
import search
from metrics import evaluate, first_hit

# Each row gets three runs at k = 3, 5 and 10, in that order.
INDEXES = [
    ("minilm", "section"),  # R01 to R03
    ("bge", "section"),     # R04 to R06
    ("minilm", "fixed"),    # R07 to R09
    ("bge", "fixed"),       # R10 to R12
]


def sha(path):
    """Fingerprint a file so a later run can identify the same data."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_cases():
    cases = [json.loads(line) for line in TUNING.read_text(encoding="utf-8").splitlines()
             if line.strip()]
    ids = {c["id"] for c in cases}
    if len(cases) != 30 or ids != {f"T{i:02}" for i in range(1, 31)}:
        raise ValueError("Expected exactly T01 to T30")
    if any(c["split"] != "tuning" or not c["reviewed"] for c in cases):
        raise ValueError("Only reviewed tuning questions are allowed")
    if sum(c["answerable"] for c in cases) != 24:
        raise ValueError("Expected 24 answerable and 6 unsupported questions")
    return cases


def check_index(model, method):
    """Reuse an index only when the saved report and chunk file agree."""
    collection = search.get_collection(model, method)
    report = json.loads((DATA / "index_report.json").read_text(encoding="utf-8"))
    info = next(row for row in report if row["collection"] == collection.name)
    digest = sha(DATA / f"{method}_chunks.jsonl")
    if not (collection.metadata["dataset_hash"] == info["dataset_hash"] == digest
            and info["chunks"] == collection.count()
            and info["model"] == search.MODELS[model] and info["method"] == method):
        raise ValueError(f"Index does not match its build records: {collection.name}")
    return info


def run_one(label, model, method, k, cases, info, shared, folder):
    """One MLflow run compares one setting on the same 30 questions."""
    cutoff = search.INITIAL_THRESHOLDS[model]
    settings = {"model": model, "method": method, "k": k, "threshold": cutoff}
    pairs, details = [], []

    with mlflow.start_run(run_name=f"{label}-{model}-{method}-k{k}") as run:
        run_id = run.info.run_id
        mlflow.log_params({**shared, **settings, "encoder": info["model"],
                           "chunks": info["chunks"], "chunks_sha256": info["dataset_hash"]})
        mlflow.log_artifact(str(Path(__file__).resolve()), artifact_path="code")

        for case in cases:
            response = search.search(case["question"], model, method, k)
            results = response["results"]
            if len(results) != k or len({p["chunk_id"] for p in results}) != k:
                raise ValueError(f"Missing or repeated passages for {case['id']}")
            pairs.append((case, response))
            details.append({
                "id": case["id"], "answerable": case["answerable"],
                "expected_act": case["expected_act"],
                "expected_sections": case["expected_sections"],
                "rank": first_hit(case, results, k) if case["answerable"] else None,
                "accepted": response["passes_threshold"],
                "best_score": response["best_score"], "search_ms": response["search_time_ms"],
                "top_titles": results[0]["titles"],
                "ranked_ids": [p["chunk_id"] for p in results],
            })

        scores = evaluate(pairs, k)
        metrics = {
            "hit_at_k": scores[f"hit_at_{k}"], "mrr_at_k": scores[f"mrr_at_{k}"],
            "decision_accuracy": scores["decision_accuracy"],
            "false_accepts": len(scores["false_accepts"]),
            "false_refusals": len(scores["false_refusals"]),
            "median_search_ms": median(d["search_ms"] for d in details),
            "original_build_seconds": info["build_seconds"],
        }
        misses = [d["id"] for d in details if d["rank"] == 0]
        errors = {"misses": misses, "accepted_by_mistake": scores["false_accepts"],
                  "refused_by_mistake": scores["false_refusals"]}
        mlflow.log_metrics(metrics)
        questions = folder / f"{label}_questions.json"
        questions.write_text(json.dumps({"cases": details, **errors}, indent=2),
                             encoding="utf-8")
        mlflow.log_artifact(str(questions))

    saved = mlflow.get_run(run_id)
    if saved.info.status != "FINISHED" or not metrics.keys() <= saved.data.metrics.keys():
        raise RuntimeError(f"Check MLflow run {run_id} before continuing")
    print(f"{label} {model:6} {method:7} k={k:2}  Hit={metrics['hit_at_k']:.2%}  "
          f"MRR={metrics['mrr_at_k']:.4f}  Decisions={metrics['decision_accuracy']:.2%}")
    if k == 5:
        print("   ", errors)
    return {"label": label, "run_id": run_id, **settings, **metrics,
            **{key: " ".join(ids) for key, ids in errors.items()}}


def compare(rows):
    """Use the measured R05 as a reference, then compare all four k=5 runs."""
    baseline = next(r for r in rows if r["label"] == "R05")
    eligible = [r for r in rows if r["k"] == 5
                and r["hit_at_k"] >= 0.80
                and r["hit_at_k"] >= baseline["hit_at_k"] - 0.05
                and r["decision_accuracy"] >= 0.85]
    eligible.sort(key=lambda r: (-r["mrr_at_k"], r["median_search_ms"]))
    return {"measured_reference": baseline, "eligible": [r["label"] for r in eligible],
            "retrieval_candidate": eligible[0] if eligible else None}


def main():
    cases = load_cases()
    STORE.mkdir(exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///" + (STORE / "mlflow.db").as_posix())
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=(ROOT / "mlartifacts").as_uri())
    mlflow.set_experiment(EXPERIMENT)

    batch = datetime.now().strftime("%Y%m%d-%H%M%S")
    folder = STORE / "reports" / batch
    folder.mkdir(parents=True)
    packages = ["mlflow", "chromadb", "sentence-transformers", "transformers", "torch"]
    shared = {
        "batch": batch, "split": "tuning", "python": platform.python_version(),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                            text=True).strip(),
        "runner_sha256": sha(Path(__file__)), "search_sha256": sha(ROOT / "src" / "search.py"),
        "metrics_sha256": sha(ROOT / "eval" / "metrics.py"), "tuning_sha256": sha(TUNING),
        **{package: version(package) for package in packages},
    }
    print("30 tuning questions | 4 indexes | 12 runs")
    print("Output:", folder)
    rows = []
    for model, method in INDEXES:
        info = check_index(model, method)
        for k in (3, 5, 10):
            label = f"R{len(rows) + 1:02}"
            row = run_one(label, model, method, k, cases, info, shared, folder)
            rows.append(row)
            # Save each completed run immediately, even if a later run fails.
            with (folder / "summary.csv").open("a", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=row.keys())
                if len(rows) == 1:
                    writer.writeheader()
                writer.writerow(row)

    decision = compare(rows)
    (folder / "baseline.json").write_text(
        json.dumps({**shared, **decision}, indent=2), encoding="utf-8"
    )
    best = decision["retrieval_candidate"]
    print(f"Completed {len(rows)}/12 runs. Measured reference: R05.")
    print("Eligible at k=5:", decision["eligible"])
    print("Retrieval candidate:", best["label"] if best else "None passed")
    print("Review the missed sections and wrong decisions before using this setting.")


if __name__ == "__main__":
    main()
