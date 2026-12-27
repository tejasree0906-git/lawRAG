# Run the LawRAG CPU image

Use Docker with Linux containers on x86-64. Run these commands from a clean
checkout in PowerShell. The build uses Python 3.12, the same direct package
versions as CI and a pinned MiniLM snapshot. Network access is required for the
build. The three manifest PDFs are downloaded only if missing. Mismatched files
stop the build.

```powershell
if (git status --porcelain) { throw "Use a clean checkout" }
$revision = git rev-parse HEAD
docker build --build-arg "RELEASE_SHA=$revision" --tag "lawrag:$revision" .
if ($LASTEXITCODE) { throw "Build failed" }
docker run --rm --network none "lawrag:$revision" python docker/release.py check
if ($LASTEXITCODE) { throw "Verification failed" }
```

For live generation, provide GROQ_API_KEY through the host environment at
runtime. Keep it out of the Dockerfile, command history and build arguments.
The following command forwards just that variable. Docker administrators can
inspect runtime environment variables. Use a trusted host.

```powershell
docker run --rm --name lawrag-reader -p 127.0.0.1:8501:8501 -e GROQ_API_KEY "lawrag:$revision"
```

Open [the reader](http://127.0.0.1:8501) and check the build ID under **How it works**.
The health endpoint is `/_stcore/health`. Without a key, the reader can still
retrieve relevant passages and show a service message. Generation sends the
question and supporting text to Groq. Avoid personal data.

## What to keep

Run these in a second terminal while the container is up.

```powershell
docker exec lawrag-reader cat data/processed/release.json
docker exec lawrag-reader cat installed.txt
docker exec lawrag-reader python app/app.py --summary
docker stop lawrag-reader
```

The image records source and data hashes, the encoder revision, the index
fingerprint and installed versions. Keep the exact image ID for repeat runs.
Rebuilding may resolve newer indirect packages. Each container starts with its
own log. Save the redacted log privately before stopping if needed.

GitHub builds and starts the image only after the PDF, retrieval and answer
checks pass. CI uses no Groq key and publishes no image.
