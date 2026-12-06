# llm-services — Developer Spec

As of 2026-11-27

## Purpose and scope

llm-services is a self-hosted, OpenAI-compatible AI backend. One GPU host runs a chat model, an embedding model and a vector database, and any app on the network uses them through standard HTTP APIs, without loading models or knowing which video card is installed. Everything card-specific lives in shareable YAML profiles, not in the Compose files.

**Services it provides**

| Service | API | What apps use it for |
| --- | --- | --- |
| Chat completions | OpenAI `/v1/chat/completions` | Answering, summarizing, classifying, and structured JSON extraction |
| Embeddings | OpenAI `/v1/embeddings` | Turning text into vectors for search, deduplication and clustering |
| Vector store | Qdrant REST | Storing and searching those vectors, one collection per app |

**Apps that fit**

- **Assistants over your own documents** (retrieval-augmented chat), such as a support or runbook assistant.
- **Extraction pipelines** that turn unstructured text (posts, emails, PDFs, logs) into validated JSON.
- **Semantic search** over a personal or team collection: recipes, notes, tickets, bookmarks.
- **Batch jobs**: tagging, summarizing or triaging a backlog overnight.
- **Existing OpenAI-compatible tools** (chat front ends, editor plugins, scripts) by changing their base URL.

Apps that need a frontier-size model, image generation or high concurrency are a poor fit on a single small card; the active profile's `parallel` and `ctx_size` set the limits.

**Why an app should use it rather than bundling its own models**

- **One GPU, loaded once.** Models stay resident in VRAM and are shared; two apps each loading their own copy would not fit on an 8 GB card.
- **Data stays at home.** Prompts, documents and vectors never leave the host, and there is no per-token bill.
- **Portable code.** Apps speak the standard OpenAI API, so the same client code works against a cloud provider or a different local server.
- **Hardware changes without code changes.** Upgrading the card or the model is a new profile and a restart; apps keep calling `local-chat` and `local-embedding`.
- **Less to run.** Model downloads, GPU drivers, fan control and upgrades are handled in one repo instead of in every app.

**Example: ROSIE.** ROSIE currently ships its own `llama-chat`, `llama-embeddings` and Qdrant containers. Migrating it means deleting those three services from its Compose file and joining `llm-net`; its code does not change, because it already reads `LLAMA_*_BASE_URL` and `QDRANT_URL` (see Migration from ROSIE).

**Goals**

- One stack owns the GPU; apps never load models themselves.
- Swap the card or model by choosing a different profile, with no code or Compose edits.
- Profiles are self-contained files that users can share, review and validate.
- A stable service contract (URLs, model aliases, env var names) that apps can rely on.

**Non-goals (v0.1)**

- No built-in authentication or per-user quotas inside the stack; access beyond the LAN goes only through the gateway described under Security.
- No multi-GPU scheduling or model hot-swapping at runtime.
- No shared Python library for clients; each app keeps its own small client (see `api-usage.md`).

## Architecture

```text
   ROSIE          Recipe app        Next app          +----------------------+
     |                |                 |             | Card profile (YAML)  |
     v                v                 v             | nvidia-tesla-p4-8gb__|
 +------------------------------------------------+   | llama31-8b-q4km.yaml |
 |  llm-net  (external Docker network)            |   +----------+-----------+
 +------------------------------------------------+              |
     |                |                 |                         v
 +-----------+  +------------------+  +--------------+   +----------------------+
 | llama-chat|  | llama-embeddings |  |   Qdrant     |   | llmctl use           |
 | :8080/v1  |  | :8081/v1         |  | :6333        |   | validate + render    |
 | local-chat|  | local-embedding  |  | coll. per app|   +----------+-----------+
 +-----------+  +------------------+  +--------------+              |
     |                |        llm-services repo                     v
     v                v                                   +----------------------+
 +--------------------------------------------------+    | .env +               |
 | GPU host: the card the profile names             |<---| compose.cuda.yml     |
 | (today: Tesla P4, 8 GB)                          |    +----------------------+
 +--------------------------------------------------+
```

Apps reach the models only over `llm-net`; the card profile decides which image, models and GPU flags the services start with.

- **compose.yml** declares the three services and `llm-net` with no device config. Images, model files and flags are `${VAR}` references filled from `.env`.
- **compose.\<backend\>.yml** adds only the device wiring for that backend (NVIDIA reservation, ROCm devices, nothing for CPU).
- **Profiles** are the only place card-specific values live; `llmctl use` renders them into `.env` and sets `COMPOSE_FILE`.
- **Host extras** (fan control for the P4) run on the host under systemd, outside Compose, and write status files apps may read.

## Repository layout

The base Compose file is card-agnostic; per-backend device wiring lives in small override files, and every card-specific value comes from a profile.

```text
llm-services/
  compose.yml                # llama-chat, llama-embeddings, qdrant, llm-net (no device config)
  compose.cuda.yml           # NVIDIA device reservation
  compose.rocm.yml           # /dev/kfd + /dev/dri for AMD
  compose.cpu.yml            # no GPU; CPU image tags
  compose.gateway.yml        # optional Nginx gateway (the only published port)
  gateway/
    templates/llm.conf.template  # routes, limits; env vars filled at start
    clients.map              # API key -> client name (git-ignored)
  profiles/
    nvidia-tesla-p4-8gb__llama31-8b-q4km.yaml
    nvidia-tesla-p4-8gb__qwen25-7b-q4km.yaml
    cpu-any-0gb__llama32-3b-q4km.yaml
  schema/profile.schema.json # JSON Schema for profiles
  llmctl/                    # Python 3.12 CLI package
    __main__.py
    profiles.py              # load, validate, match
    detect.py                # nvidia-smi / rocm-smi probes
    render.py                # profile -> .env + COMPOSE_FILE
    download.py              # model fetch + sha256 check
  host/
    nvidia-tesla-p4/         # card-specific host extras
      p4-thermal.py
      p4-thermal.service
  models/                    # GGUF files (git-ignored)
  docs/
    profiles.md  cli.md  operations/gpu-acceleration.md  operations/p4-thermal-controller.md
  tests/
  pyproject.toml
  .env.example               # generated by `llmctl use`; checked-in example only
```

## GPU profile library

A profile is one YAML file describing one tested combination of card, backend and models. Many profiles may target the same card, and one profile always targets exactly one card.

**File naming**

`profiles/<vendor>-<card>-<vram>gb__<profile-name>.yaml`

- Lowercase, hyphen-separated; `__` (double underscore) separates the card from the profile name.
- `<vendor>`: `nvidia`, `amd`, `intel`, `apple` or `cpu`. `<card>`: the marketing name slugged (`tesla-p4`, `rtx-3060`). `<vram>`: whole GB; `cpu-any-0gb` for CPU-only.
- `<profile-name>`: the chat model and quant, plus an optional variant (`llama31-8b-q4km`, `qwen25-7b-q4km-ctx16k`).
- The file name must agree with the `card` block inside it; `llmctl validate` fails otherwise.
- `ls profiles/nvidia-tesla-p4-8gb__*` lists every profile known to work on a P4.

**Schema (v1)**

| Field | Type | Required | Notes |
| --- | --- | --- | --- |
| `schema_version` | int | yes | `1` |
| `card.vendor` / `card.model` / `card.vram_gb` | str / str / int | yes | Must match the file name |
| `card.arch` | str | no | e.g. `pascal`, `ampere`, `rdna2` |
| `card.match` | list of str | no | Substrings matched against `nvidia-smi` / `rocm-smi` names for `detect` |
| `backend` | enum | yes | `cuda12`, `cuda13`, `rocm`, `vulkan`, `cpu`; selects `compose.<family>.yml` |
| `image` | str | yes | llama.cpp server image, pinned tag preferred |
| `chat.file` / `chat.url` / `chat.sha256` | str | yes | GGUF file, download URL, checksum |
| `chat.alias` | str | no | Default `local-chat`; apps call this name |
| `chat.n_gpu_layers` / `chat.ctx_size` / `chat.parallel` | int (`n_gpu_layers` also `auto` / `all`) | yes | Rendered to `--n-gpu-layers`, `--ctx-size`, `--parallel` (see Flag mapping) |
| `chat.extra_args` | list of str | no | Passed through verbatim |
| `embedding.*` | same as chat | yes | Adds `pooling`, `ubatch_size`; default alias `local-embedding` |
| `embedding.dimensions` | int | yes | Vector size; Qdrant collections must match |
| `tested` | map | yes for shared profiles | `by`, `date`, `llama_cpp`, `vram_used_gb`, `tokens_per_sec` |
| `notes` | str | no | Free text |

**Flag mapping**

Profile field names are this repo's own snake_case keys; each one maps to a real llama.cpp server argument, and `llmctl` renders the value into the service's `command:`. Flags, short forms, env vars and defaults below are from the [llama.cpp server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md).

| Profile field | llama.cpp flag | Short | llama.cpp env var | llama.cpp default | P4 profile |
| --- | --- | --- | --- | --- | --- |
| `chat.file`, `embedding.file` | `--model` | `-m` | `LLAMA_ARG_MODEL` | none | `/models/<file>` |
| `chat.alias`, `embedding.alias` | `--alias` | `-a` | `LLAMA_ARG_ALIAS` | none | `local-chat`, `local-embedding` |
| `*.n_gpu_layers` | `--n-gpu-layers` (`--gpu-layers`) | `-ngl` | `LLAMA_ARG_N_GPU_LAYERS` | `auto` | `99` |
| `*.ctx_size` | `--ctx-size` | `-c` | `LLAMA_ARG_CTX_SIZE` | `0` (from the model) | `10240` |
| `*.parallel` | `--parallel` | `-np` | `LLAMA_ARG_N_PARALLEL` | `-1` (auto) | `1` |
| `embedding.ubatch_size` | `--ubatch-size` | `-ub` | `LLAMA_ARG_UBATCH` | `512` | `1024` |
| `embedding.pooling` | `--pooling` | none | `LLAMA_ARG_POOLING` | model default | `mean` |
| (set by llmctl on the embedding service, not a profile field) | `--embedding` (`--embeddings`) | none | `LLAMA_ARG_EMBEDDINGS` | off | on |

- **n_gpu_layers:** the maximum number of layers kept in VRAM. It accepts a number, `auto` or `all`; `99` is the common way to say "all" on an 8B model.
- **ctx_size:** the prompt context size. Set it explicitly: the `0` default takes the model's full trained context, which for Llama 3.1 is far more than 8 GB can hold.
- **parallel:** the number of server slots, which is how many requests run at once. Set it explicitly, since newer builds default to auto.
- **ubatch_size:** the physical batch size. For an embedding server, one input must fit in it, which is why the P4 profile raises it to 1024.
- **Useful in `extra_args`:** `--flash-attn on|off|auto` (`-fa`), `--cache-type-k q8_0` (`-ctk`) to save VRAM, `--batch-size` (`-b`, default 2048), and `--metrics` for a Prometheus endpoint.
- llama.cpp also reads every flag from its `LLAMA_ARG_*` env var. `llmctl` uses command-line flags only, so `docker compose config` shows exactly what each container runs.

**Example: the current ROSIE setup**

```yaml
# profiles/nvidia-tesla-p4-8gb__llama31-8b-q4km.yaml
schema_version: 1
card:
  vendor: nvidia
  model: Tesla P4
  vram_gb: 8
  arch: pascal
  match: ["Tesla P4"]
backend: cuda12            # Pascal: do not use the CUDA 13 image
image: ghcr.io/ggml-org/llama.cpp:server-cuda
chat:
  alias: local-chat
  file: Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf
  url: https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/resolve/main/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf
  sha256: <fill in>
  n_gpu_layers: 99
  ctx_size: 10240
  parallel: 1
embedding:
  alias: local-embedding
  file: nomic-embed-text-v1.5.Q4_K_M.gguf
  url: https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF/resolve/main/nomic-embed-text-v1.5.Q4_K_M.gguf
  sha256: <fill in>
  dimensions: 768
  n_gpu_layers: 99
  pooling: mean
  ubatch_size: 1024
  parallel: 1
tested:
  by: t3knoid
  date: 2026-11-27
  llama_cpp: <build>
notes: Largest Q4 chat model that fits on 8 GB next to the embedding model.
```

**Validation rules**

- The file parses against `schema/profile.schema.json`.
- The file name matches `card.vendor`, `card.model` (slugged) and `card.vram_gb`.
- `backend` is allowed for the vendor (no `cuda*` on AMD; `cuda13` refused when `arch: pascal`).
- `chat.url` and `embedding.url` are HTTPS; `sha256` is 64 hex characters.
- Unknown top-level keys are errors, so typos fail fast.

## llmctl CLI

`llmctl` is a Python 3.12 CLI (`python -m llmctl`, installed as a console script) that turns a profile into the files Compose reads. It never starts containers itself; `docker compose up -d` stays the one way to run the stack.

| Command | What it does |
| --- | --- |
| `llmctl list [--card <slug>] [--vendor <v>]` | Lists profiles, grouped by card, with backend, chat model and tested date |
| `llmctl detect` | Runs `nvidia-smi --query-gpu=name,memory.total --format=csv,noheader` (or `rocm-smi`), prints the card and the profiles whose `card.match` and VRAM fit |
| `llmctl validate [<file>...]` | Schema + naming + backend rules; exits non-zero on any error (used in CI) |
| `llmctl use <profile>` | Validates, then writes `.env` and records the active profile in `.llm-profile` |
| `llmctl download [<profile>]` | Fetches missing GGUF files into `LLAMA_MODELS_PATH` with resume, then checks `sha256` |
| `llmctl show [<profile>]` | Prints the resolved settings and the `.env` it would write, without writing |

**What `use` renders**

```dotenv
# Generated by llmctl from profiles/nvidia-tesla-p4-8gb__llama31-8b-q4km.yaml — do not edit
# Local values (models path, ports) go in .env.local; then run `llmctl use` again.
LLM_PROFILE=nvidia-tesla-p4-8gb__llama31-8b-q4km
COMPOSE_FILE=compose.yml:compose.cuda.yml
LLAMA_IMAGE=ghcr.io/ggml-org/llama.cpp:server-cuda12-v1.1.1
LLAMA_MODELS_PATH=./models

# llama-chat
LLAMA_CHAT_MODEL_FILE=Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf
LLAMA_CHAT_MODEL=local-chat
LLAMA_CHAT_N_GPU_LAYERS=99
LLAMA_CTX_SIZE=10240
LLAMA_PARALLEL=1

# llama-embeddings
LLAMA_EMBEDDING_MODEL_FILE=nomic-embed-text-v1.5.Q4_K_M.gguf
LLAMA_EMBEDDING_MODEL=local-embedding
LLAMA_EMBEDDING_N_GPU_LAYERS=99
LLAMA_EMBEDDING_CTX_SIZE=2048
LLAMA_EMBEDDING_PARALLEL=1
LLAMA_EMBEDDING_POOLING=mean
LLAMA_EMBEDDING_UBATCH_SIZE=1024
LLAMA_EMBEDDING_DIMENSIONS=768
```

- Each model server gets its own `N_GPU_LAYERS`, `CTX_SIZE` and `PARALLEL` keys so every flag is set explicitly. ROSIE's single `LLAMA_N_GPU_LAYERS` becomes `LLAMA_CHAT_N_GPU_LAYERS` and `LLAMA_EMBEDDING_N_GPU_LAYERS`; `LLAMA_CTX_SIZE` and `LLAMA_PARALLEL` keep ROSIE's names and apply to llama-chat.
- `use` refuses a profile with `extra_args` until the Compose files (M3) decide how a list reaches `command:`; it also refuses to replace a non-empty `.env` it did not write, unless `--force` is given. `.env` is written owner-only (mode 600), since from M8 it holds `LLAMA_INTERNAL_KEY`.
- `COMPOSE_FILE` is how the backend override gets picked up, so a plain `docker compose up -d` does the right thing.
- Values the user sets in `.env.local` (models path, ports) are merged in and win over the profile, so local paths never leak into shared profiles.
- `use` refuses a profile whose `card.vram_gb` is larger than the detected card's VRAM unless `--force` is given.

**Typical flow**

```sh
llmctl detect
llmctl use nvidia-tesla-p4-8gb__llama31-8b-q4km
llmctl download
docker compose up -d
```

## Configuration and service contract

Apps depend only on what this section lists. Anything not listed (model file, GPU layers, image) may change with the profile without breaking clients.

| Service | In-network URL | Host port | Contract |
| --- | --- | --- | --- |
| llama-chat | `http://llama-chat:8080/v1` | none | OpenAI-compatible `/v1/chat/completions`, `/v1/models`; `/health` |
| llama-embeddings | `http://llama-embeddings:8081/v1` | none | OpenAI-compatible `/v1/embeddings`; `/health` |
| qdrant | `http://qdrant:6333` | `127.0.0.1:6333` | Qdrant REST; one collection per app |

- **Network:** an external Docker network named `llm-net`, created by `compose.yml` with `name: llm-net`. Apps join it as `external: true`.
- **Model aliases:** `local-chat` and `local-embedding` are stable names. Apps send these as `model`, never a file name, so a profile change needs no app change.
- **Client env vars (same names in every app):** `LLAMA_CHAT_BASE_URL`, `LLAMA_EMBEDDING_BASE_URL`, `LLAMA_CHAT_MODEL`, `LLAMA_EMBEDDING_MODEL`, `QDRANT_URL`.
- **Collections:** named `<app>_<purpose>` (`rosie_documents`, `recipes_recipes`). The vector size must equal the profile's `embedding.dimensions`; switching embedding model means a new collection name and a re-index.
- **Capacity:** `chat.parallel` is the number of concurrent completions. With `parallel: 1` requests queue in arrival order, so batch jobs should run off-hours and set generous timeouts.
- **Context:** `chat.ctx_size` sizes the KV cache shared by all slots. With `parallel: 1` one request gets all 10,240 tokens; with more slots, plan for roughly ctx_size / parallel each, since how the pool is split depends on the llama.cpp build. Clients should budget prompt + output within it.
- **Versioning:** the contract is v1. A breaking change (renamed alias, port, network) bumps the repo's major version and is listed in the changelog.

## Migration from ROSIE

ROSIE keeps its app service and becomes a client; the model services, Qdrant and GPU host files move to llm-services. Qdrant data moves with its volume, so nothing is re-indexed.

| Item in ROSIE today | Destination |
| --- | --- |
| `llama-chat`, `llama-embeddings`, `qdrant` services in `docker-compose.yml` | llm-services `compose.yml` |
| `LLAMA_*` model and GPU settings in `.env.example` | P4 profile YAML |
| Model download steps in `README.md` | `llmctl download` + llm-services README |
| `deploy/host/p4-thermal.py`, `p4-thermal.service` | `host/nvidia-tesla-p4/` |
| `docs/rosie/operations/gpu-acceleration.md`, `p4-thermal-controller.md` | llm-services `docs/operations/` |
| `app` service, `LLAMA_*_BASE_URL`, `QDRANT_URL`, `gpu_status.py`, `/run/p4-thermal` read-only mount | Stays in ROSIE |
| `qdrant-data` volume | Re-declared in llm-services as `external` with the same name, or copied |

**Steps**

1. Stop ROSIE: `docker compose down` (volumes kept).
2. In llm-services: `llmctl use nvidia-tesla-p4-8gb__llama31-8b-q4km`, point `LLAMA_MODELS_PATH` at ROSIE's existing `models/` in `.env.local`, then `docker compose up -d`.
3. Attach the old Qdrant volume: declare `qdrant-data` as `external: true, name: rosie_qdrant-data` (Compose's project-prefixed name), so the existing `rosie_documents` collection is reused.
4. In ROSIE: delete the three services, add `networks: { llm-net: { external: true } }` to `app`, remove `depends_on` on them, keep the env defaults pointing at `llama-chat`, `llama-embeddings` and `qdrant`.
5. `docker compose up -d --build` in ROSIE; check `/api/health` and run one chat question.
6. Update ROSIE's README Quick Start: "start llm-services first", and link to its profiles doc.
7. Add an llm-services runbook to homelab.refol.us so ROSIE can answer questions about it.

**Rollback:** the old ROSIE `docker-compose.yml` still works on its own until step 4 is committed, since the volumes are unchanged.

## Testing, CI and shared profiles

CI validates every profile on every pull request; GPU behaviour is checked by hand on real hardware and recorded in the profile's `tested` block.

**Automated (pytest, GitHub Actions, no GPU)**

- `llmctl validate profiles/*.yaml` passes, including name-vs-content checks.
- Render tests: each profile renders the expected `.env` and `COMPOSE_FILE` (golden files).
- `detect` parsing against captured `nvidia-smi` / `rocm-smi` output.
- `docker compose config` succeeds for each backend override.
- A CPU smoke job: `cpu-any-0gb__*` profile with a tiny model, `docker compose up`, then one chat and one embedding call.

**Contributing a profile**

1. Copy the closest profile and rename it to `<vendor>-<card>-<vram>gb__<profile-name>.yaml`.
2. Run `llmctl use`, `llmctl download`, `docker compose up -d`, and the smoke script `python -m llmctl.smoke` (one chat, one embedding, prints tokens/s and VRAM).
3. Fill `tested` with the smoke output and open a PR. Reviewers check the source URLs, checksums and licence notes.

Profiles from others are data, not code: `llmctl` never runs commands taken from a profile, and `extra_args` are passed only to llama.cpp.

## Security and open items

The model servers have no authentication, so they are reachable only inside `llm-net`; Qdrant is published on `127.0.0.1` only.

- Any container that joins `llm-net` can use the models and read every Qdrant collection. Join only apps you trust.
- Downloads are HTTPS only and checked against `sha256` before use; a mismatch deletes the partial file.
- `extra_args` is passed as an argument list, never through a shell.

**Exposing it to the internet**

It can be exposed, but never by publishing the containers' ports. A single 8 GB card with `parallel: 1` can be tied up by one abusive client, so the real risk is denial of service and a free compute endpoint for strangers, on top of data exposure. Prefer the options in this order:

1. **Don't expose it; expose the app.** Publish ROSIE's or the recipe app's UI, and let the app call llm-services over `llm-net`. The app's own controls (ROSIE's Cloudflare Turnstile, login) then guard model use. This covers most needs.
2. **Private access for your own devices:** Tailscale or WireGuard to the host. Nothing is public, and remote apps reach the APIs as if on the LAN.
3. **Public API, only through a gateway.** Add an optional `compose.gateway.yml` running Nginx as the only container with a published port, behind Cloudflare Tunnel or with TLS on 443.

**Gateway requirements when the API is public**

| Control | How |
| --- | --- |
| Authentication | A per-client API key checked at the proxy; also start llama.cpp with `--api-key` as a second layer. No anonymous access. |
| Expose only what clients need | Route `/v1/chat/completions`, `/v1/embeddings` and `/v1/models` only. Block `/health` detail, `/metrics`, `/slots`, `/props` and every other path. |
| Never expose Qdrant | Qdrant stays on `llm-net` and `127.0.0.1`. If a remote app needs search, it goes through that app's own API. If Qdrant is ever reachable beyond the host, set its API key (`QDRANT__SERVICE__API_KEY`). |
| Rate and concurrency limits | Per key: requests per minute, and at most one in-flight request, so one client cannot hold the only GPU slot. |
| Size limits | Cap request body size and enforce a server-side `max_tokens` ceiling, so a single request cannot run for minutes. |
| Timeouts | Proxy timeout slightly above the longest legitimate request; drop idle connections. |
| Edge protection | Cloudflare (WAF, bot fight mode, geo or IP allow-lists) in front of the tunnel. |
| Logging and revocation | Log key, path, status, tokens and duration (not prompt text); revoke a key without restarting the models. |

**Gateway implementation: Nginx**

The gateway is the official `nginx` image in `compose.gateway.yml`, joined to `llm-net` and publishing one port. It uses the image's template feature: files in `/etc/nginx/templates/*.template` have `${VAR}` filled from the environment at start, which is how `LLAMA_INTERNAL_KEY` reaches the config.

| Control | Nginx feature |
| --- | --- |
| Per-client keys | `map $http_authorization $client` loaded from `clients.map`; empty `$client` returns 401 |
| Second-layer key | `proxy_set_header Authorization "Bearer ${LLAMA_INTERNAL_KEY}"`; llama.cpp started with `--api-key` set to the same value |
| Route allow-list | Exact `location` blocks for the three `/v1` paths; `location / { return 404; }` |
| Rate limit | `limit_req_zone $client` + `limit_req ... burst=N nodelay` |
| One in-flight request | `limit_conn_zone $client` + `limit_conn inflight 1` |
| Body size, timeouts | `client_max_body_size 256k`, `proxy_read_timeout 300s` |
| Streaming | `proxy_buffering off` on the chat route |
| Key revocation | Edit `clients.map`, then `docker compose exec gateway nginx -s reload` |

```nginx
# gateway/templates/llm.conf.template
map $http_authorization $client {
    default "";
    include /etc/nginx/clients.map;   # lines like: "Bearer rk_rosie_..." rosie;
}
limit_req_zone  $client zone=perkey:10m   rate=30r/m;
limit_conn_zone $client zone=inflight:10m;
limit_req_status 429;
limit_conn_status 429;

server {
    listen 8443;                       # behind Cloudflare Tunnel; add TLS if exposed directly
    client_max_body_size 256k;
    if ($client = "") { return 401; }

    location ~ ^/v1/(chat/completions|models)$ {
        limit_req  zone=perkey burst=5 nodelay;
        limit_conn inflight 1;
        proxy_set_header Authorization "Bearer ${LLAMA_INTERNAL_KEY}";
        proxy_buffering off;
        proxy_read_timeout 300s;
        proxy_pass http://llama-chat:8080;
    }
    location = /v1/embeddings {
        limit_req  zone=perkey burst=10 nodelay;
        limit_conn inflight 1;
        proxy_set_header Authorization "Bearer ${LLAMA_INTERNAL_KEY}";
        proxy_pass http://llama-embeddings:8081;
    }
    location / { return 404; }
}
```

- **max_tokens ceiling:** stock Nginx cannot read the JSON body. v1 relies on body size, one in-flight request per key and timeouts; a hard clamp can be added later with the njs module.
- **Internal callers are unaffected:** apps on `llm-net` keep calling `llama-chat` directly with `LLAMA_INTERNAL_KEY` as their API key once `--api-key` is on.
- **Logs:** a `log_format` with `$client`, `$request_uri`, `$status`, `$request_time`; no request bodies.

**Open items**

- [ ] Pin the llama.cpp image to a build tag per profile instead of `server-cuda`.
- [ ] Fill the real `sha256` values for the two P4 models.
- [ ] Decide whether Qdrant gets an API key once more than two apps share it.
- [ ] Optional: a Prometheus `/metrics` scrape of llama.cpp (`--metrics`) for the homelab dashboards.
