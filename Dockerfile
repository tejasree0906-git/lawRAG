FROM python:3.12-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2 AS runtime-deps
WORKDIR /opt/lawrag
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 \
    PIP_NO_COMPILE=1 ANONYMIZED_TELEMETRY=False HF_HUB_DISABLE_TELEMETRY=1 \
    HF_HOME=/opt/lawrag/model_cache TOKENIZERS_PARALLELISM=false \
    OMP_NUM_THREADS=2 STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
COPY requirements-ci.txt requirements-test.txt ./
RUN python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0 \
 && python -m pip install -r requirements-ci.txt \
 && python -m pip check \
 && python -c "import torch; assert torch.version.cuda is None" \
 && python -m pip freeze --all > installed.txt

FROM runtime-deps AS release
RUN useradd --create-home --uid 10001 reader \
 && mkdir logs chroma_db data model_cache \
 && chown reader:reader logs chroma_db data model_cache
COPY --chown=reader:reader data/ data/
COPY tests/pdf_checks.py tests/
COPY src/ src/
COPY app/app.py app/
COPY docker/release.py docker/
USER reader
RUN python tests/pdf_checks.py --fetch && python docker/release.py build
ENV HF_HUB_OFFLINE=1 PYTHON_DOTENV_DISABLED=1
ARG RELEASE_SHA
RUN python -c "import os,re; assert re.fullmatch('[a-f0-9]{40}', os.environ.get('RELEASE_SHA',''))"
ENV LAWRAG_RELEASE_SHA=$RELEASE_SHA
LABEL org.opencontainers.image.revision=$RELEASE_SHA
EXPOSE 8501
HEALTHCHECK --interval=10s --timeout=5s --start-period=60s --retries=3 \
  CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8501/_stcore/health',timeout=3).read()"]
CMD ["python", "docker/release.py", "serve"]
