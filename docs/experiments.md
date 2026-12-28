[LawRAG](../README.md) / Experiments

# Choosing a retrieval configuration

I wanted to know whether preserving section boundaries helped more than changing the embedding model. I kept the same 30 tuning questions and varied one setting at a time within each comparison. No language model calls were required.

- **Models.** `sentence-transformers/all-MiniLM-L6-v2` at a 0.35 cutoff and `BAAI/bge-small-en-v1.5` at 0.55. Both produce 384-dimensional embeddings. The threshold results compare model and cutoff together.
- **Splits.** 435 section-based passages of up to 1,000 characters or 727 fixed windows of up to 500 characters. Both use 100 characters of overlap. Since length also changed, this comparison cannot isolate the effect of boundaries alone.
- **Depth.** Retrieve the first 3, 5 or 10 passages. Four indexes and three search depths gave 12 runs, with 30 searches each.

## Results from 26 December 2026

Hits count the 24 answerable questions where the expected Act and section appeared in the first *k* results. Mean reciprocal rank (MRR) gives 1 for first place, 0.5 for second and 0 for a miss. Decisions count correct threshold outcomes across all 30 cases. Times are local medians for search alone.

| Run | Model | Split | k | Hits / 24 | MRR | Decisions / 30 | ms |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| R01 | MiniLM | section | 3 | 21 | 0.8264 | 27 | 84.23 |
| R02 | MiniLM | section | 5 | 23 | 0.8472 | 27 | 115.57 |
| R03 | MiniLM | section | 10 | 23 | 0.8472 | 27 | 100.29 |
| R04 | BGE-small | section | 3 | 20 | 0.7708 | 26 | 192.96 |
| R05 | BGE-small | section | 5 | 23 | 0.8000 | 26 | 171.81 |
| R06 | BGE-small | section | 10 | 24 | 0.8060 | 26 | 182.71 |
| R07 | MiniLM | fixed | 3 | 21 | 0.8056 | 26 | 100.53 |
| R08 | MiniLM | fixed | 5 | 22 | 0.8160 | 26 | 89.51 |
| R09 | MiniLM | fixed | 10 | 23 | 0.8229 | 26 | 120.38 |
| R10 | BGE-small | fixed | 3 | 20 | 0.7569 | 26 | 170.55 |
| R11 | BGE-small | fixed | 5 | 21 | 0.7674 | 26 | 169.89 |
| R12 | BGE-small | fixed | 10 | 22 | 0.7726 | 26 | 189.23 |

[Results CSV including false accepts and refusals](retrieval-results.csv) · [Comparison code](../eval/run_experiments.py) · [Metric definitions](../eval/metrics.py)

### Why R02 when R06 found all 24?

The [selection rule](../eval/run_experiments.py#L129) compares the four five-result runs against R05. It applies the retrieval and decision thresholds, then sorts by MRR and median search time. R06 looked through ten results, twice the candidate count used for selection.

At five results, MiniLM found 23 sections with section splitting and 22 with fixed windows. BGE found 23 and 21 respectively. R02 and R05 tied on hits but missed different questions. R02 ranked the first match higher on average. Its three decision errors all let unsupported questions continue. That's why a score above 0.35 is only permission to inspect the evidence.

![MLflow showing the twelve retrieval runs and their metrics](images/mlflow.png)

## Reproduce the comparison

Use a separate, clean checkout on Windows with Python 3.12 with the full experiment dependencies and internet access for the PDFs and model downloads. These commands build all four indexes. The [CI environment](../.github/workflows/quality.yml) only needs the smaller test setup.

```powershell
python -m pip install -r requirements.txt
python tests/pdf_checks.py --fetch
python src/extract.py
python src/chunk.py
python src/build_chunks.py
python src/build_index.py
python eval/run_experiments.py
```

Check each step before continuing. The runner uses [tuning questions](../data/evaluation/tuning.jsonl) only. It writes the SQLite tracking database under `mlruns/` and a timestamped summary under `mlruns/reports/`. Hardware and cache state affect timing. The table records one batch, not a latency guarantee.
