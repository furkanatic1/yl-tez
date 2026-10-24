# NFStream çalışma imajı (K21; izolasyon: çalıştırırken --network none)
# Derleme: docker build -t yl-nfstream:6.6.0 docker/nfstream
# Taban imajı digest ile sabitlemek için: docker pull python:3.12-slim-bookworm ve RepoDigest'i aşağıya yaz.
ARG BASE=python:3.12-slim-bookworm
FROM ${BASE}
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1
RUN pip install nfstream==6.6.0 pyarrow==26.0.0 pandas==3.1.0 numpy==2.5.4 \
 && python -c "import nfstream, pyarrow; print('nfstream', nfstream.__version__, 'pyarrow', pyarrow.__version__)"
WORKDIR /tmp
USER 65534:65534
