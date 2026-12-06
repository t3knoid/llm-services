# llm-services — API Usage Guide

As of 2026-11-27

## Overview

An app uses llm-services by joining the `llm-net` Docker network and calling three endpoints: OpenAI-compatible chat and embeddings, plus Qdrant. Always use the stable model aliases and the env var names below, never a GGUF file name, so a profile change needs no code change. `developer-spec.md` defines the contract.

| Env var | Default inside `llm-net` | Used for |
| --- | --- | --- |
| `LLAMA_CHAT_BASE_URL` | `http://llama-chat:8080/v1` | Chat completions |
| `LLAMA_CHAT_MODEL` | `local-chat` | `model` field for chat |
| `LLAMA_EMBEDDING_BASE_URL` | `http://llama-embeddings:8081/v1` | Embeddings |
| `LLAMA_EMBEDDING_MODEL` | `local-embedding` | `model` field for embeddings |
| `QDRANT_URL` | `http://qdrant:6333` | Vector store |

From the GPU host itself (outside Docker), only Qdrant is reachable, at `http://127.0.0.1:6333`. To call the model servers from the host for debugging, run the client in a container on `llm-net`, or temporarily publish a port in `.env.local`.

## Setup

Start llm-services first, then add the network and env vars to your app's Compose file.

```yaml
# your-app/docker-compose.yml
services:
  app:
    build: .
    environment:
      LLAMA_CHAT_BASE_URL: ${LLAMA_CHAT_BASE_URL:-http://llama-chat:8080/v1}
      LLAMA_CHAT_MODEL: ${LLAMA_CHAT_MODEL:-local-chat}
      LLAMA_EMBEDDING_BASE_URL: ${LLAMA_EMBEDDING_BASE_URL:-http://llama-embeddings:8081/v1}
      LLAMA_EMBEDDING_MODEL: ${LLAMA_EMBEDDING_MODEL:-local-embedding}
      QDRANT_URL: ${QDRANT_URL:-http://qdrant:6333}
    networks: [llm-net, default]

networks:
  llm-net:
    external: true
```

**Python dependencies** (Python 3.12, same as ROSIE)

```toml
# pyproject.toml
dependencies = [
  "openai>=1.40",
  "pydantic>=2.8",
  "pydantic-settings>=2.5",
  "qdrant-client>=1.12,<1.13",
  "httpx>=0.27",
  # optional, if you use LangChain / LangGraph like ROSIE
  "langchain-openai>=0.2",
]
```

**Settings and clients**, one module the rest of the app imports:

```python
# app/llm.py
from functools import lru_cache

from openai import OpenAI
from pydantic_settings import BaseSettings
from qdrant_client import QdrantClient


class LLMSettings(BaseSettings):
    llama_chat_base_url: str = "http://llama-chat:8080/v1"
    llama_chat_model: str = "local-chat"
    llama_embedding_base_url: str = "http://llama-embeddings:8081/v1"
    llama_embedding_model: str = "local-embedding"
    qdrant_url: str = "http://qdrant:6333"
    request_timeout_seconds: float = 300.0  # queueing behind parallel=1 can be slow


@lru_cache
def settings() -> LLMSettings:
    return LLMSettings()


@lru_cache
def chat_client() -> OpenAI:
    s = settings()
    # llama.cpp ignores the key, but the SDK requires a value.
    return OpenAI(base_url=s.llama_chat_base_url, api_key="not-needed",
                  timeout=s.request_timeout_seconds, max_retries=2)


@lru_cache
def embedding_client() -> OpenAI:
    s = settings()
    return OpenAI(base_url=s.llama_embedding_base_url, api_key="not-needed",
                  timeout=s.request_timeout_seconds, max_retries=2)


@lru_cache
def qdrant() -> QdrantClient:
    return QdrantClient(url=settings().qdrant_url, timeout=30)
```

Once the M8 gateway work turns on llama.cpp's `--api-key`, replace `"not-needed"` with the internal key from an env var.

## Chat completions

Use the standard OpenAI SDK against `LLAMA_CHAT_BASE_URL`; keep `max_tokens` set so one request cannot hold the only slot for minutes.

**Basic call**

```python
from app.llm import chat_client, settings


def ask(question: str, system: str = "You are a concise assistant.") -> str:
    resp = chat_client().chat.completions.create(
        model=settings().llama_chat_model,   # "local-chat", never a file name
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": question},
        ],
        temperature=0.2,
        max_tokens=1024,
    )
    return resp.choices[0].message.content or ""


print(ask("Summarize what a Proxmox cluster quorum is in two sentences."))
```

**Streaming** (for a chat UI)

```python
def ask_stream(question: str):
    stream = chat_client().chat.completions.create(
        model=settings().llama_chat_model,
        messages=[{"role": "user", "content": question}],
        max_tokens=1024,
        stream=True,
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content if chunk.choices else None
        if delta:
            yield delta


for piece in ask_stream("List three uses for chickpeas."):
    print(piece, end="", flush=True)
```

**LangChain / LangGraph** (the way ROSIE's `workflow.py` builds its LLM)

```python
from langchain_openai import ChatOpenAI

from app.llm import settings

llm = ChatOpenAI(
    base_url=settings().llama_chat_base_url,
    api_key="not-needed",
    model=settings().llama_chat_model,
    temperature=0.2,
    max_tokens=1024,
    timeout=settings().request_timeout_seconds,
)

answer = llm.invoke([("system", "Be brief."), ("human", "What is GGUF?")])
print(answer.content)
```

Keep the prompt plus `max_tokens` under the profile's per-slot context (10,240 tokens on the P4 profile with `parallel: 1`). Over it, llama.cpp returns HTTP 400.

## Structured JSON output

Pass a Pydantic model's JSON Schema as `response_format`; llama.cpp turns it into a grammar, so even the 8B model can only emit JSON of that shape. Still validate the result, and retry once on failure.

```python
import json

from pydantic import BaseModel, Field, ValidationError

from app.llm import chat_client, settings


class Ingredient(BaseModel):
    quantity: str | None = Field(None, description="e.g. '2', '1/2'")
    unit: str | None = Field(None, description="e.g. 'cup', 'g'; null if none")
    item: str


class Recipe(BaseModel):
    title: str
    servings: int | None = None
    ingredients: list[Ingredient]
    steps: list[str]


class Extraction(BaseModel):
    has_recipe: bool
    recipe: Recipe | None = None


def extract(text: str, attempts: int = 2) -> Extraction:
    schema = Extraction.model_json_schema()
    messages = [
        {"role": "system", "content": (
            "Extract the recipe from the text. Use only what the text says. "
            "If there is no full recipe, set has_recipe to false and recipe to null.")},
        {"role": "user", "content": text},
    ]
    last_error: Exception | None = None
    for _ in range(attempts):
        resp = chat_client().chat.completions.create(
            model=settings().llama_chat_model,
            messages=messages,
            temperature=0,
            max_tokens=1536,
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "extraction", "schema": schema},
            },
        )
        raw = resp.choices[0].message.content or ""
        try:
            return Extraction.model_validate(json.loads(raw))
        except (json.JSONDecodeError, ValidationError) as exc:
            last_error = exc
    raise ValueError(f"model did not return valid JSON: {last_error}")
```

- Keep schemas flat and small; deep `$ref` trees make the grammar slow to compile.
- `temperature=0` for extraction, so reruns give the same result.
- A truncated answer (`finish_reason == "length"`) fails validation: raise `max_tokens` or shorten the input.

## Embeddings

Call `/v1/embeddings` with the `local-embedding` alias and batch your inputs. The P4 profile's nomic-embed-text v1.5 expects a task prefix: `search_document: ` for what you store and `search_query: ` for what you search with.

```python
from app.llm import embedding_client, settings

DOC_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "


def embed(texts: list[str], *, query: bool = False, batch_size: int = 32) -> list[list[float]]:
    prefix = QUERY_PREFIX if query else DOC_PREFIX
    vectors: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = [prefix + t for t in texts[i:i + batch_size]]
        resp = embedding_client().embeddings.create(
            model=settings().llama_embedding_model,
            input=batch,
        )
        # Responses keep input order; sort by index to be safe.
        vectors.extend(d.embedding for d in sorted(resp.data, key=lambda d: d.index))
    return vectors


doc_vecs = embed(["Chickpea curry with spinach", "Lemon ricotta pancakes"])
q_vec = embed(["something with chickpeas"], query=True)[0]
print(len(q_vec))  # 768 on the P4 profile
```

- Each input must fit the server's `ubatch_size` (1,024 tokens on the P4 profile); split long text into passages first, as ROSIE does at about 1,200 characters.
- The prefixes are specific to nomic models. If a profile switches embedding model, check its model card and re-index into a new collection.

## Qdrant

Each app owns its own collections, named `<app>_<purpose>`, and sizes them from the embedding model it actually gets back, so a profile mismatch fails loudly at startup instead of corrupting search.

```python
import uuid

from qdrant_client import models

from app.llm import qdrant
from app.embeddings import embed

COLLECTION = "recipes_recipes"


def ensure_collection() -> None:
    dim = len(embed(["dimension probe"])[0])
    client = qdrant()
    if not client.collection_exists(COLLECTION):
        client.create_collection(
            COLLECTION,
            vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
        )
        return
    existing = client.get_collection(COLLECTION).config.params.vectors.size
    if existing != dim:
        raise RuntimeError(
            f"{COLLECTION} has {existing}-d vectors but the embedding model returns {dim}; "
            "use a new collection name and re-index")


def upsert(items: list[dict]) -> None:
    """items: [{"source": url, "text": str, **payload}]"""
    vectors = embed([i["text"] for i in items])
    points = [
        models.PointStruct(
            # Stable id per source, so re-ingesting a post replaces it.
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, item["source"])),
            vector=vec,
            payload=item,
        )
        for item, vec in zip(items, vectors, strict=True)
    ]
    qdrant().upsert(COLLECTION, points=points)


def search(query: str, limit: int = 5, min_score: float = 0.35) -> list[dict]:
    hits = qdrant().query_points(
        COLLECTION,
        query=embed([query], query=True)[0],
        limit=limit,
        with_payload=True,
    ).points
    return [{"score": h.score, **h.payload} for h in hits if h.score >= min_score]
```

`min_score` plays the same role as ROSIE's `RELEVANCE_THRESHOLD`: tune it per app.

## Health, errors and concurrency

Wait for all three services at startup, treat 503 as "still loading", and keep your own requests in single file when the profile has `parallel: 1`.

**Readiness check**

```python
import time

import httpx

from app.llm import settings


def _root(base_url: str) -> str:
    return base_url.removesuffix("/v1")  # llama.cpp serves /health at the root


def wait_until_ready(timeout_s: float = 300) -> None:
    s = settings()
    checks = {
        "llama-chat": f"{_root(s.llama_chat_base_url)}/health",
        "llama-embeddings": f"{_root(s.llama_embedding_base_url)}/health",
        "qdrant": f"{s.qdrant_url}/readyz",
    }
    deadline = time.monotonic() + timeout_s
    pending = dict(checks)
    while pending and time.monotonic() < deadline:
        for name, url in list(pending.items()):
            try:
                if httpx.get(url, timeout=5).status_code == 200:
                    pending.pop(name)
            except httpx.HTTPError:
                pass  # container not up yet
        if pending:
            time.sleep(5)
    if pending:
        raise RuntimeError(f"not ready: {', '.join(pending)}")
```

**What errors mean**

| Symptom | Meaning | What to do |
| --- | --- | --- |
| Connection refused / DNS error for `llama-chat` | App not on `llm-net`, or llm-services is down | Check `networks` in your Compose file; `docker compose ps` in llm-services |
| HTTP 503 from `/health` or a request | Model still loading into VRAM | Retry with backoff; normal for up to a minute after start |
| HTTP 400, context or prompt too long | Prompt + `max_tokens` exceed the per-slot context | Trim input or lower `max_tokens` |
| Timeout on a request that usually works | Queued behind another app's request (`parallel: 1`) | Raise the timeout; run batch jobs off-hours |
| Qdrant: wrong vector size | Embedding model changed with the profile | New collection name, re-index |

**Concurrency**: a thread pool does not make the GPU faster. Cap your own in-flight calls to the profile's `parallel` value so you do not starve other apps.

```python
import threading

_gpu_slot = threading.BoundedSemaphore(1)  # = chat.parallel in the active profile


def ask_politely(question: str) -> str:
    with _gpu_slot:
        return ask(question)
```

## Full example: recipes from saved captions

This script reads caption files already downloaded by instaloader (`<post>.txt` beside its media), extracts recipes with the structured-output call, indexes them in Qdrant and runs one search. It reuses the functions from the sections above.

```python
# app/ingest_recipes.py
import json
import sys
from pathlib import Path

from app.embeddings import embed
from app.extract import extract          # Structured JSON output section
from app.health import wait_until_ready  # Health section
from app.store import ensure_collection, search, upsert  # Qdrant section


def recipe_text(r) -> str:
    ingredients = "; ".join(" ".join(filter(None, [i.quantity, i.unit, i.item])) for i in r.ingredients)
    return f"{r.title}. Ingredients: {ingredients}. Steps: {' '.join(r.steps)}"


def main(download_dir: str) -> None:
    wait_until_ready()
    ensure_collection()

    found, skipped = [], []
    for caption_file in sorted(Path(download_dir).glob("*.txt")):
        caption = caption_file.read_text(encoding="utf-8").strip()
        if len(caption) < 80:            # "link in bio" posts
            skipped.append((caption_file.name, "too short"))
            continue
        result = extract(caption)
        if not result.has_recipe or result.recipe is None:
            skipped.append((caption_file.name, "no recipe in caption"))
            continue
        r = result.recipe
        found.append({
            "source": caption_file.stem,   # instaloader names files after the post
            "text": recipe_text(r),
            "recipe": r.model_dump(),
        })

    if found:
        upsert(found)
    print(json.dumps({"indexed": len(found), "skipped": skipped}, indent=2))

    for hit in search("something with chickpeas and no oven"):
        print(f"{hit['score']:.2f}  {hit['recipe']['title']}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "downloads")
```

Run it inside the app container, which is on `llm-net`:

```sh
docker compose run --rm app python -m app.ingest_recipes /data/downloads
```

Captions are processed one at a time, which is right for `parallel: 1`. A collection of a few hundred posts takes tens of minutes on the P4, so schedule it overnight with a systemd timer, as ROSIE does for source sync.
