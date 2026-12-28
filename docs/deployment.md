[LawRAG](../README.md) / Deployment

# Two ways to use LawRAG

| | [Public search](https://tejasree0906-lawrag.static.hf.space/) | [Local reader](../README.md#run-locally) |
| --- | --- | --- |
| Runtime | Static Hugging Face Space | Streamlit in a local CPU Docker container |
| Search | Browser keyword and heading matching over 355 passages | MiniLM and ChromaDB over section-based passages |
| Output | Matching passages with PDF references | Cited answers, refusals or available passages |
| API access | No model calls or API key | Groq key required for generation only |

The hosted Docker attempt required a paid plan. I published a smaller static version so visitors could still explore the source documents. Its 355 passages come from the same 247 sections with a separate split. The Docker image contains the full reader. The [Space](https://huggingface.co/spaces/tejasree0906/LawRAG) has its own static files and release history.

## Public verification

On 28 December 2026, the site returned HTTP 200. Browser checks at 1366 and 390 pixels verified the first matching reference for each example and checked for horizontal overflow.

| Example | First reference |
| --- | --- |
| Email agreement | IT Act, section 10A, PDF page 13 |
| Right to information | RTI Act, section 3, PDF page 7 |
| Consumer complaint deadline | Consumer Protection Act, section 69, PDF page 30 |
| How do I roast potatoes? | No result cards |

Static revision `0215662b8c9a5e6dda0a8fe8f3fed2eb821e7ca4`. These checks cover search and navigation only.

![Public demo returning matching passages and an open source for the email example](images/public-demo.png)

## Local release checks

[GitHub Actions](../.github/workflows/quality.yml) runs on pull requests and pushes to main. It verifies the documents, tests retrieval and simulated provider replies, builds the image and checks it offline. The workflow saves a test report and image manifest. It does not publish the image or update the Space.

[Main at f7d4f4e](https://github.com/tejasree0906-git/lawRAG/actions/runs/52254049144) passed these checks. For a local run, open **How it works** and compare the build ID with the revision used to build the image. See the [Docker guide](../docker/README.md) for the health endpoint, manifest and log summary.

## Diagnosing problems

| Symptom | First check |
| --- | --- |
| PDF verification fails | Compare the edition and hash with the [manifest](../data/MANIFEST.md) before changing any recorded value. |
| No support | Open the passages and check whether the question falls within the three editions. |
| Service unavailable | Check the runtime key, network and provider quota. A rate limit warrants a pause. Use the available passages in the meantime. |
| Incorrect or incomplete claim | Compare the quoted section and PDF page. Record the build and a non-sensitive example. |
| Need to reproduce a build | Keep the exact image and manifest. Verify the health endpoint and retrieval after restoring it. A production rollback drill remains unverified. |

The [generator](../src/generate.py) uses temperature 0, a 2,200-token completion cap and a 20-second client timeout. SDK automatic retries are disabled. Application-level checks allow limited additional attempts. Review status, reason, attempts and latency together. Never paste credentials, raw logs or personal questions into issues.
