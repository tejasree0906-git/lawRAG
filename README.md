# LawRAG

[![LawRAG quality](https://github.com/tejasree0906-git/lawRAG/actions/workflows/quality.yml/badge.svg?branch=main)](https://github.com/tejasree0906-git/lawRAG/actions/workflows/quality.yml)

Ask a question about three Indian Acts, then open the citation to see the exact words behind the answer.

**[Try the public search demo](https://tejasree0906-lawrag.static.hf.space/)** · [Run the full reader locally](#run-locally) · [See the evaluation](docs/evaluation.md)

The **public demo** searches headings and keywords in your browser. The **local Streamlit app** uses semantic search and calls Groq to generate cited answers. You can also run it without a key to inspect the retrieved passages.

<p align="center">
  <img src="docs/images/cited-answer.png" width="560" alt="Local reader showing a claim about electronic acceptance and the highlighted text of IT Act section 9 on PDF pages 12 and 13">
</p>

*Local reader during testing. I reopened a saved model response to check that clicking its citation revealed the matching passage.*

## Why I built this

I wanted to see whether I could make an answer as easy to check as it was to read. One test question made the problem clear. **Can an agreement be rejected just because it was made by email?**

An early answer made it sound as though using email automatically made the agreement valid. The word “solely” in section 10A mattered. I added a check for that overstatement and kept the original wording one click away.

## What you can try

| Source | Example question |
| --- | --- |
| Information Technology Act, 2000 | Can an agreement be rejected just because it was made by email? |
| Right to Information Act, 2005 | Do I have to give a reason for asking for information? |
| Consumer Protection Act, 2019 | What can a District Commission order if a complaint is proved? |

In the local reader, select a numbered citation to compare the claim with a highlighted passage. Open the PDF to check the surrounding section. When evidence is weak, the reader can [decline the question](docs/images/refusal.png). When the model service is unavailable, you can still read the retrieved passages.

## How it works

1. **Prepare the sources.** PyMuPDF reads 111 pages from [three India Code PDFs](data/MANIFEST.md). Each passage keeps its Act, section and page information.
2. **Retrieve evidence.** Sentence Transformers encodes the question with MiniLM. ChromaDB ranks five passages by similarity. A top score below 0.35 stops the request before generation.
3. **Select context.** The reader checks headings and nearby text to decide which passages to send with the question.
4. **Generate and check.** Groq runs `openai/gpt-oss-20b`. The reader checks source IDs, quotations, quantities and selected conditions before displaying claims in Streamlit.

[Architecture diagram and code walkthrough](docs/architecture.md) · [Reader screenshot](docs/images/application.png) · [Public search screenshot](docs/images/public-demo.png)

## Why I chose MiniLM

I compared 12 retrieval configurations in MLflow. With section-based passages and five results, both models found the target section equally often. MiniLM ranked it earlier on average and took less time to search on my setup.

| Model | Section in top five | Mean reciprocal rank | Median search time | Correct threshold decisions |
| --- | ---: | ---: | ---: | ---: |
| MiniLM | 23/24 | 0.8472 | 115.57 ms | 27/30 |
| BGE-small | 23/24 | 0.8000 | 171.81 ms | 26/30 |

These are **tuning results**. The 24 answerable cases measure retrieval. Six more cases test whether search should stop. Search time excludes answer generation.

[All 12 runs and MLflow screenshot](docs/experiments.md) · [Download the results table](docs/retrieval-results.csv)

### Where the reader struggled

On an earlier frozen build, search found the expected section in **7 of 8** answerable cases. Only **4 of 8** model inputs contained that section, and only **3 of 8** final responses cited it. One answer used a penalty from a neighbouring provision.

That gap is why I check what reaches the model as well as what search returns. A genuine quotation can still support an incomplete explanation. [Evaluation details and later checks](docs/evaluation.md)

## Run locally

Use Git, PowerShell and Docker with Linux containers on x86-64. The first build downloads the dependencies, source PDFs and embedding model.

```powershell
git clone https://github.com/tejasree0906-git/lawRAG.git
Set-Location lawRAG
$revision = git rev-parse HEAD
docker build --build-arg "RELEASE_SHA=$revision" --tag "lawrag:$revision" .
if ($LASTEXITCODE) { throw "Build failed" }
docker run --rm --network none "lawrag:$revision" python docker/release.py check
if ($LASTEXITCODE) { throw "Verification failed" }
```

**Choose one launch command.** For passage retrieval without a key, run the following command. A supported search will show a service message alongside the passages.

```powershell
docker run --rm --name lawrag-reader -p 127.0.0.1:8501:8501 "lawrag:$revision"
```

For generated answers, set `GROQ_API_KEY` privately in your host environment. Stop any previous reader with Ctrl+C, then run the command below.

```powershell
docker run --rm --name lawrag-reader -p 127.0.0.1:8501:8501 -e GROQ_API_KEY "lawrag:$revision"
```

Open [localhost:8501](http://127.0.0.1:8501), check the build under **How it works** and try the email question. Look for IT Act section 10A on PDF page 13. Live generation sends your question and selected passages to Groq. Avoid personal information.

## Testing and deployment

[GitHub Actions](.github/workflows/quality.yml) verifies the PDFs, builds a temporary search index and runs pytest with controlled model replies. After the tests pass, it builds the CPU image and checks startup without network access. Publishing the [static search demo](docs/deployment.md) is a separate manual step.

- [Verified main run at f7d4f4e](https://github.com/tejasree0906-git/lawRAG/actions/runs/52254049144) passed the test and Docker checks.
- The [local pre-merge audit](docs/evaluation.md#automated-checks) passed 83 tests. The tests exercise specific behaviours and cannot establish legal accuracy.

<details>
<summary>Run the tests without a Groq key</summary>

From the repository root in a clean Python 3.12 environment, use the CPU setup from the workflow.

```powershell
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0
python -m pip install -r requirements-ci.txt
python -m pip check
$env:PYTHON_DOTENV_DISABLED = "1"
$env:LAWRAG_REQUIRE_QUALITY = "1"
python tests/pdf_checks.py --fetch
if ($LASTEXITCODE) { throw "PDF verification failed" }
python -m pytest -q -s --tb=short --junitxml=quality.xml
```

</details>

## Tech stack and repository guide

| Directory | What's inside |
| --- | --- |
| [app](app/) | Streamlit reader and citation navigation |
| [data](data/) | PDF manifest and evaluation questions, kept outside the search index |
| [src](src/) | PyMuPDF, Sentence Transformers, ChromaDB and Groq |
| [eval](eval/) | Metrics and MLflow experiment runner |
| [tests](tests/) | pytest checks for PDFs, retrieval, answer integrity and the reader |
| [docker](docker/) and [.github/workflows](.github/workflows/) | Docker image verification and GitHub Actions |
| [scripts](scripts/) | Standalone provider check requiring live API access |
| [docs](docs/) | Architecture, experiment results, evaluation and deployment evidence |

## Scope and next steps

LawRAG handles one English question at a time and covers only the listed editions. Other laws, amendments and individual circumstances may change the answer. Use it for general information, not legal advice.

My next priority is a fresh, independently reviewed evaluation that scores missing conditions separately from citation matches. I also want to track service failures separately from unsupported questions so an outage cannot look like improved refusal behaviour.
