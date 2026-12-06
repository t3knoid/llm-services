# llm-services — agent instructions

Read these before changing anything in this repo.

## What this repo is

A self-hosted, OpenAI-compatible AI backend: one GPU host runs a llama.cpp chat
server, a llama.cpp embedding server and Qdrant on a Docker network named
`llm-net`. Apps (ROSIE first, then a recipe app) are plain API clients.
Everything specific to the video card lives in YAML profiles under `profiles/`.

Design documents (source of truth, read in this order):

1. `docs/design/HANDOFF.md` — decisions made so far and why
2. `docs/design/developer-spec.md` — what to build
3. `docs/design/implementation-plan.md` — build order (M1–M8) and acceptance criteria
4. `docs/design/api-usage.md` — how client apps call the services

## Working rules

- **Never commit.** Leave all changes uncommitted for the owner to review and commit.
- Work one milestone at a time, in plan order (M1 first). A milestone is done only
  when its "Done when" criteria pass.
- Each GitHub issue maps to one task in the plan; reference the issue number in your
  summary of the change.
- Python 3.12, Pydantic v2, pytest. Match ROSIE's style (t3knoid/ROSIE): FastAPI-era
  typing, `pydantic-settings`, small modules, tests under `tests/`.
- Profiles are data, never code: `llmctl` must not execute anything from a profile.
  `extra_args` is passed to llama.cpp as an argument list, never via a shell.
- Set every llama.cpp flag explicitly when rendering (`--n-gpu-layers`, `--ctx-size`,
  `--parallel`, ...). Newer llama.cpp defaults are `auto`, which hides behaviour.
- The P4 host is Pascal: use the CUDA 12 llama.cpp image, never CUDA 13.
- Do not invent checksums. Leave `sha256: <fill in>` until the owner supplies them.
- Keep the service contract stable: model aliases `local-chat` / `local-embedding`,
  env vars `LLAMA_CHAT_BASE_URL`, `LLAMA_EMBEDDING_BASE_URL`, `LLAMA_CHAT_MODEL`,
  `LLAMA_EMBEDDING_MODEL`, `QDRANT_URL`, network `llm-net`.
- Never publish model-server or Qdrant ports beyond `127.0.0.1`. Public access is
  only through the optional Nginx gateway (M8).

## Related repos

- t3knoid/ROSIE — first client; migrated in M5 (changes land in that repo).
- The current ROSIE `docker-compose.yml` and `.env.example` are the reference for
  the P4 profile's values.
