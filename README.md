<div align="center">

<img src="docs/images/banner.svg" alt="LawRAG: ask the law, see the proof" width="100%">

<br>

[![LawRAG quality](https://github.com/tejasree0906-git/lawRAG/actions/workflows/quality.yml/badge.svg?branch=main)](https://github.com/tejasree0906-git/lawRAG/actions/workflows/quality.yml)
![Python](https://img.shields.io/badge/Python-3.12-7A1F3D?style=flat-square&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-reader-7A1F3D?style=flat-square&logo=streamlit&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-vector%20search-7A1F3D?style=flat-square)
![Docker](https://img.shields.io/badge/Docker-ready-7A1F3D?style=flat-square&logo=docker&logoColor=white)

**[🔎 Try the search demo](https://tejasree0906-lawrag.static.hf.space/)** &nbsp;•&nbsp; **[⚙️ How it works](#️-how-it-works)** &nbsp;•&nbsp; **[📊 Results](#-results)** &nbsp;•&nbsp; **[🚀 Run it](#-run-it-locally)**

</div>

<br>

## 💡 The idea

> **Don’t just trust the answer. Check it.**

- ❓ Ask a question about an Indian law
- ✍️ Get an answer with numbered citations
- 🖍️ Click a number to see the **exact words** highlighted

<div align="center">
<img src="docs/images/cited-answer.png" width="620" alt="LawRAG answer about IT Act section 9 with the source text highlighted">
<br>
<sub>A saved model answer, reopened in the local reader</sub>
</div>

<br>

## 📚 Ask it things like

| 📘 Act | 💬 Question |
| --- | --- |
| **Information Technology**, 2000 | Can an agreement be rejected just because it was made by email? |
| **Right to Information**, 2005 | Do I have to give a reason for asking for information? |
| **Consumer Protection**, 2019 | What can a District Commission order if a complaint is proved? |

## 🧭 Two ways to try it

| | 🌐 Public demo | 💻 Local reader |
| --- | --- | --- |
| **Search** | Headings and keywords | Meaning (semantic) |
| **AI answers** | No | Yes, with a Groq key |
| **Setup** | None | Docker |

<br>

## ⚙️ How it works

```mermaid
flowchart LR
    A[❓ Question] --> B[🔍 Search]
    B --> C{Good match?}
    C -- No --> D[🛑 Decline]
    C -- Yes --> E[🧩 Pick context]
    E --> F[🤖 Write answer]
    F --> G[✅ Check claims]
    G --> H[🖍️ Cited answer]
    style A fill:#3d1024,color:#fff
    style D fill:#8a8a8a,color:#fff
    style H fill:#7a1f3d,color:#fff
```

| Step | What happens | Tool |
| --- | --- | --- |
| **Prepare** | 111 pages split into passages, tagged by Act, section and page | PyMuPDF |
| **Search** | Finds the 5 closest passages | MiniLM + ChromaDB |
| **Stop** | Top score below 0.35? No answer is generated | Threshold |
| **Pick** | Uses headings and nearby text to choose context | Reader logic |
| **Answer** | Writes claims from that context | Groq `openai/gpt-oss-20b` |
| **Check** | Source IDs, quotes, quantities and selected conditions | Reader checks |

📎 [Architecture and code walkthrough](docs/architecture.md)

<br>

## 🛡️ It knows when to stop

<table>
<tr>
<td width="55%" align="center"><img src="docs/images/refusal.png" alt="LawRAG declining an unrelated question"></td>
<td>

- 🛑 Weak evidence? It **declines**
- 🔌 Model service down? You can **still read the passages**
- ⚖️ One word can change the law. Section 10A says **“solely”**, so a check catches that overstatement

</td>
</tr>
</table>

<br>

## 📊 Results

I compared **12 search setups** in MLflow. Here are the two models head to head:

| Model | Right section in top 5 | Ranking score (MRR) | Search time | Right answer/stop calls |
| --- | :---: | :---: | :---: | :---: |
| 🏆 **MiniLM** | 23/24 | **0.8472** | **115.57 ms** | **27/30** |
| BGE-small | 23/24 | 0.8000 | 171.81 ms | 26/30 |

<sub>Tuning results, measured on my setup. Search time does not include writing the answer. <a href="docs/experiments.md">All 12 runs</a></sub>

### 🔬 Where it struggled

A one-time test on an **earlier build**, with 8 answerable questions:

| Stage | Score | |
| --- | :---: | --- |
| Search found the section | **7/8** | 🟩🟩🟩🟩🟩🟩🟩⬜ |
| Model received it | **4/8** | 🟩🟩🟩🟩⬜⬜⬜⬜ |
| Answer cited it | **3/8** | 🟩🟩🟩⬜⬜⬜⬜⬜ |

- 🧠 **Lesson:** good search is not enough. Check what reaches the model
- ⚠️ A real quote can still support an incomplete answer
- 📎 [Full evaluation and later checks](docs/evaluation.md)

<br>

## 🚀 Run it locally

**You need:** Git, PowerShell, Docker (Linux containers, x86-64)

**1. Build and verify**

```powershell
git clone https://github.com/tejasree0906-git/lawRAG.git
Set-Location lawRAG
$revision = git rev-parse HEAD
docker build --build-arg "RELEASE_SHA=$revision" --tag "lawrag:$revision" .
if ($LASTEXITCODE) { throw "Build failed" }
docker run --rm --network none "lawrag:$revision" python docker/release.py check
if ($LASTEXITCODE) { throw "Verification failed" }
```

**2. Launch (pick one)**

Passages only, no key needed:

```powershell
docker run --rm --name lawrag-reader -p 127.0.0.1:8501:8501 "lawrag:$revision"
```

AI answers (first set `GROQ_API_KEY` privately, and stop any running reader):

```powershell
docker run --rm --name lawrag-reader -p 127.0.0.1:8501:8501 -e GROQ_API_KEY "lawrag:$revision"
```

**3. Open** [localhost:8501](http://127.0.0.1:8501) and try the email question. Look for IT Act section 10A, PDF page 13.

> 🔒 AI answers send your question and passages to Groq. Don’t enter personal information.

<br>

## 🧪 Tested

- ✅ **83 tests passed** in the local pre-merge audit
- 🔁 GitHub Actions checks the PDFs, builds a test index and runs pytest
- 🐳 Then it builds the CPU image and checks it starts offline
- 📎 [Verified run](https://github.com/tejasree0906-git/lawRAG/actions/runs/52254049144) · [Test details](docs/evaluation.md#automated-checks) · [Deployment](docs/deployment.md)

<sub>Tests check specific behaviour. They cannot prove legal accuracy.</sub>

<details>
<summary><b>Run tests without a Groq key</b></summary>

Use a clean Python 3.12 environment, from the project root.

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

<details>
<summary><b>Project layout</b></summary>

```
lawRAG/
├── app/       Streamlit reader and citation navigation
├── src/       chunking, indexing, retrieval and answers
├── data/      PDF list and evaluation questions
├── eval/      metrics and MLflow experiments
├── tests/     pytest checks
├── docker/    image verification
├── scripts/   live provider check
└── docs/      architecture, results and screenshots
```

</details>

<br>

## ⚠️ Honest limits

- 🇬🇧 One English question at a time
- 📚 Only the [listed editions](data/MANIFEST.md) of three Acts
- 🧑‍⚖️ General information, **not legal advice**

## 🗺️ Roadmap

| | Step |
| :---: | --- |
| ✅ | Cited answers with highlighted source text |
| ✅ | Public search demo |
| ✅ | 12-run retrieval comparison |
| 🔜 | Fresh, independently reviewed evaluation |
| 🔜 | Score missing conditions separately from citation matches |
| 🔜 | Track service failures separately from refusals |

<br>

<div align="center">

**Tejasree E** &nbsp;•&nbsp; B.E. AI & ML, New Horizon College of Engineering, Bangalore

</div>
