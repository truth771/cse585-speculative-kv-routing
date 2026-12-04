FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

# The task image is only a client. Search code and the index live in retrieval.
COPY constraints.txt /tmp/constraints.txt
RUN pip install --no-cache-dir -c /tmp/constraints.txt fastmcp==2.9.2

COPY search get_document /usr/local/bin/
RUN mkdir /workspace && chmod +x /usr/local/bin/search /usr/local/bin/get_document
WORKDIR /workspace
