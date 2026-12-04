FROM eclipse-temurin:21-jre@sha256:6685f53f44eb3e4878625c6995e05384066e9d400df2eb18fcc7888740492ec7 AS java
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

# Pyserini uses Java to open the Lucene BM25 index.
COPY --from=java /opt/java/openjdk /opt/java/openjdk
ENV JAVA_HOME=/opt/java/openjdk
ENV PATH="/opt/java/openjdk/bin:$PATH"
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.7.1
COPY constraints.txt /tmp/constraints.txt
RUN pip install --no-cache-dir -c /tmp/constraints.txt pyserini==1.2.0 transformers==4.53.2 fastmcp==2.9.2 pyngrok==7.2.12

COPY searcher /app/searcher
# Keep the BM25 service from importing unused dense retrieval backends.
RUN sed -i '/from \.faiss_searcher import/d; /FAISS =/d; /REASONIR =/d' /app/searcher/searchers/__init__.py

# The build bundles the tokenizer for offline lookup; the runner mounts the index.
ENV HF_HOME=/opt/huggingface HF_HUB_OFFLINE=1 FASTMCP_HOST=0.0.0.0
COPY tokenizer /opt/huggingface/hub/models--Qwen--Qwen3-0.6B/
WORKDIR /app
CMD ["python", "searcher/mcp_server.py", "--searcher-type", "bm25", "--index-path", "/index/bm25", "--k", "5", "--snippet-max-tokens", "512", "--get-document", "--transport", "streamable-http", "--port", "8080"]
