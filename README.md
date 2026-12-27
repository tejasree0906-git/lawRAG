# Indian Law Q&A Assistant using RAG and LLM, with Automated Testing and CI/CD

LawRAG answers one English question at a time using three India Code PDFs. Open a citation to compare the answer with the original text, then jump to the source page. The reader can decline a question when it cannot find enough support.

| Available source | Example question |
| --- | --- |
| Right to Information Act, 2005 | Do I have to give a reason for asking for information? |
| Consumer Protection Act, 2019 | What can a District Commission order if a complaint is proved? |
| Information Technology Act, 2000 | Can an agreement be rejected just because it was made by email? |

Coverage is limited to the [listed editions](data/MANIFEST.md). Amendments, other laws and personal circumstances can change the answer. Use this for general information. A real quotation can still accompany an incomplete explanation.

## Run the reader

Use PowerShell, Git and Docker with Linux containers on x86-64. The first build needs internet access for Python packages, the PDFs and the embedding model. Run from a clean checkout.

```powershell
git clone https://github.com/tejasree0906-git/lawRAG.git
Set-Location lawRAG
$revision = git rev-parse HEAD
docker build --build-arg "RELEASE_SHA=$revision" --tag "lawrag:$revision" .
if ($LASTEXITCODE) { throw "Build failed" }
docker run --rm --network none "lawrag:$revision" python docker/release.py check
if ($LASTEXITCODE) { throw "Verification failed" }
docker run --rm --name lawrag-reader -p 127.0.0.1:8501:8501 "lawrag:$revision"
```

Open [the reader](http://127.0.0.1:8501). Check the build under **How it works**. This command runs without a key. Try the email question above. For a supported search, expect retrieved passages and a service message. A weak match may be refused before generation.

For live answers, stop the first container with Ctrl+C. Supply `GROQ_API_KEY` through your host environment, then run the [live launch command](docker/README.md). Keep the key out of files, screenshots and build arguments. The question and selected passages go to Groq. Avoid personal information.

## Follow a question through the code

1. **Build.** [Extraction](src/extract.py) reads the PDFs. The [chunker](src/build_chunks.py) keeps section and page information. The [indexer](src/build_index.py) stores numerical representations of passages in ChromaDB.
2. **Search.** [MiniLM search](src/search.py) ranks five passages by similarity. A score below 0.35 triggers a refusal. [Context selection](src/grounding.py) checks headings, section numbers and nearby text.
3. **Answer.** [Generation](src/generate.py) asks Groq's `openai/gpt-oss-20b` for short claims with source IDs. [Evidence checks](src/evidence_check.py) compare citations, quantities and selected conditions. The [reader](app/app.py) links each claim to its source.
4. **Check.** [GitHub Actions](.github/workflows/quality.yml) verifies PDFs, rebuilds a temporary index, tests answers with simulated provider responses, builds the CPU image and checks offline startup. The workflow does not publish the image or deploy the app.

## Test without a Groq key

In a clean Python 3.12 environment, follow the [CPU dependency steps](.github/workflows/quality.yml). From the repository root run the following commands in PowerShell.

```powershell
$env:PYTHON_DOTENV_DISABLED = "1"
$env:LAWRAG_REQUIRE_QUALITY = "1"
python tests/pdf_checks.py --fetch
if ($LASTEXITCODE) { throw "PDF verification failed" }
python -m pytest -q -s --tb=short --junitxml=quality.xml
```

The [retrieval tests](tests/test_retrieval.py) require at least 80% of answerable tuning questions to find the expected section in the top five, no drop greater than five percentage points from the measured baseline, and at least 85% correct threshold decisions.

| Development measure | Result |
| --- | --- |
| Expected section in the first five results | 23 of 24 |
| Correct accept or refuse decision at the search threshold | 27 of 30 |
| Expected section available after context selection | 24 of 24 |

These are tuning results. They measure retrieval and availability of evidence. They do not measure legal accuracy. [Experiment code](eval/run_experiments.py) compares two embedding models, two passage splitting methods and three search depths using MLflow. The system uses pretrained models without fine-tuning.

## When something fails

- **PDF check fails** — Compare the file and edition with the manifest. Investigate mismatches before changing any recorded hash.
- **Service unavailable** — Read the retrieved passages. Check the provider key and quota before retrying.
- **Wrong or incomplete answer** — Open the quoted text, check the section and page, and record the build ID. Keep private questions out of issue reports.
- **Need to reproduce an earlier run** — Keep the exact image and its manifest. See the [Docker instructions](docker/README.md) for the image checks and log summary.

## Evidence and limitations

The [verified build at a4da202](https://github.com/tejasree0906-git/lawRAG/actions/runs/52143533240) passed 47 tests with no skips. The workflow checked the PDFs, the search index and offline container startup. See [recent runs](https://github.com/tejasree0906-git/lawRAG/actions/workflows/quality.yml) for later revisions.

The generator uses temperature 0, a 2,200-token output cap, low reasoning effort and a 20-second client timeout. The SDK has automatic retries disabled. The app limits retries and checks returned source IDs against retrieved passages. Short rules may trigger a warning with the original wording when a condition appears to be missing. These checks can miss exceptions or flag details already explained. Live answers still need review.
