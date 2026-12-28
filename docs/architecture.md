[LawRAG](../README.md) / Architecture

# From a question to a source page

The full reader runs locally. Groq handles generation. The [public search demo](deployment.md) uses a separate browser-only path.

```mermaid
flowchart TD
    A[Three verified India Code PDFs] --> B[Extract pages and sections]
    B --> C[Split passages and keep page references]
    C --> D[MiniLM embeddings in ChromaDB]
    Q[English question] --> E[Rank five passages]
    D --> E
    E --> F{Top score at least 0.35?}
    F -->|No| G[Refuse without an API call]
    F -->|Yes| H[Select evidence by section and heading]
    H --> I[Groq generates claims with source IDs]
    I -->|Service error| J[Show available passages]
    I -->|Response| K[Check references and conditions]
    K --> L[Show cited claims, warnings or refusal]
```

## Walk through the email example

**Can an agreement be rejected just because it was made by email?**

| Step | What to inspect | Implementation |
| --- | --- | --- |
| Read | Keep the A in 10A. Section 10 is a different identifier. | [Extract PDF pages](../src/extract.py), [parse sections](../src/chunk.py) |
| Index | Preserve the Act and page alongside the passage. Only document text enters the index. | [Build passages](../src/build_chunks.py), [index vectors](../src/build_index.py) |
| Search | Compare the question embedding with passage embeddings using cosine similarity. The score measures similarity, not the probability that an answer is true. | [Search](../src/search.py) |
| Select | Inspect what survives into the prompt. A matching section title alone is insufficient. | [Grounding](../src/grounding.py) |
| Answer | Request a structured response. For the specific electronic-form clause the reader restricts the wording to preserve the condition or decline. | [Generation](../src/generate.py) |
| Verify | Check claims against the supplied source IDs. Check for missing conditions such as “solely”. | [Evidence checks](../src/evidence_check.py), [qualifications](../src/qualifications.py) |
| Read | Open the numbered reference and compare the original wording on IT Act PDF page 13. | [Streamlit interface](../app/app.py) |

The project uses pretrained models. Retrieval adds document text to the prompt without training the model on the PDFs.

## Source inventory

| Act | Sections |
| --- | ---: |
| Right to Information Act, 2005 | 31 |
| Consumer Protection Act, 2019 | 107 |
| Information Technology Act, 2000 | 109 |
| **Total** | **247** |

The [manifest](../data/MANIFEST.md) records the editions and file hashes. The [experiment notes](experiments.md) explain why the same sections produce different passage counts.

![Streamlit reader at the pull request build with How it works expanded](images/application.png)
