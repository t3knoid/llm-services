# llm-services — Implementation Plan

As of 2026-11-27

v0.1 is done when ROSIE runs unchanged on top of llm-services on the Tesla P4, configured from one YAML profile, with its existing Qdrant data and no re-index. It ships the CUDA and CPU backends only, in eight milestones, each small enough to review as one uncommitted change set. It builds what `developer-spec.md` defines; clients follow `api-usage.md`.

## Milestones

```text
 [M1 Profiles] ==> [M2 Render] ==> [M3 Compose] ==> [M5 ROSIE]      (critical path)
   schema +           use +          base +            moves onto
   validate           show           CUDA/CPU          the stack
      |                                 |
      +----> [M4 Download] ----------+  |
      |        fetch + sha256        |  v
      +----> [M6 Detect] ------> [M7 CI + docs] - - -> [M8 Gateway]
               detect + list       host extras moved    optional, Nginx
```

M1 unblocks everything. M4 and M6 can be built alongside M2 and M3. M7 closes v0.1 once M3, M4 and M6 are in, and the optional M8 gateway follows M7 only if you want a public API.

## Milestone details

Each milestone ends with passing tests and is left uncommitted for review before the next one starts.

### M1 · Repo skeleton, profile schema, `llmctl validate`

- [ ] Create `llm-services` with `pyproject.toml` (Python 3.12, `pydantic`, `pyyaml`, `httpx`; `pytest` as dev), `llmctl/` package and console script.
- [ ] Pydantic models for profile v1 from the spec's schema table; export `schema/profile.schema.json` from them so the two cannot drift.
- [ ] Naming check: file name ↔ `card` block, and backend rules (`cuda13` refused on `pascal`, no `cuda*` on AMD).
- [ ] First profile: `nvidia-tesla-p4-8gb__llama31-8b-q4km.yaml` with real `sha256` values.
- [ ] Tests: valid profile passes; one fixture per rule fails with a clear message.

**Done when** `llmctl validate profiles/*.yaml` exits 0, and each broken fixture exits non-zero naming the field.

### M2 · `llmctl use` and `llmctl show`

- [ ] Render a profile into `.env` with the keys listed in the spec, including `COMPOSE_FILE` and `LLM_PROFILE`.
- [ ] Merge `.env.local` on top; write `.llm-profile`.
- [ ] `show` prints the same output without writing.
- [ ] Golden-file tests per profile.

**Done when** `llmctl use nvidia-tesla-p4-8gb__llama31-8b-q4km` writes a `.env` whose values match ROSIE's current `.env.example` for every `LLAMA_*` key.

### M3 · Compose split: base + CUDA + CPU overrides

- [ ] `compose.yml`: `llama-chat`, `llama-embeddings`, `qdrant`, network `llm-net` (`name: llm-net`), all images and flags as `${VAR}`.
- [ ] `compose.cuda.yml`: the NVIDIA device reservation now in ROSIE's file. `compose.cpu.yml`: CPU image tags, no devices.
- [ ] Keep the embedding healthcheck from ROSIE; add one for `llama-chat`.

**Done when**, on the P4 host, `docker compose up -d` brings all three services up, `/health` returns 200 on both model servers from a container on `llm-net`, and `nvidia-smi` shows both models resident.

### M4 · `llmctl download`

- [ ] Fetch missing GGUF files to `LLAMA_MODELS_PATH` with resume (HTTP range), HTTPS only.
- [ ] Verify `sha256`; delete the file on mismatch and exit non-zero.
- [ ] Skip files already present with a matching hash.

**Done when** a second run downloads nothing, and a corrupted file is detected and removed.

### M5 · ROSIE migration (in the ROSIE repo, on a branch)

- [ ] Follow the spec's migration steps: remove the three services, join `llm-net` as external, keep env defaults.
- [ ] Point llm-services' `qdrant-data` at ROSIE's existing volume (confirm the name with `docker volume ls`).
- [ ] Update ROSIE's README Quick Start and `docs/rosie/architecture.md`.

**Done when** ROSIE's chat page answers a known question with the same sources as before, `GET /api/health` is healthy, and the `rosie_documents` collection keeps its point count.

### M6 · `llmctl detect` and `llmctl list`

- [ ] Parse `nvidia-smi --query-gpu=name,memory.total --format=csv,noheader`; no GPU or no tool → suggest `cpu-*` profiles.
- [ ] Match on `card.match` and VRAM; `use` refuses an oversized profile unless `--force`.
- [ ] Tests from captured `nvidia-smi` output.

**Done when** `llmctl detect` on the P4 host prints "Tesla P4, 8 GB" and lists the P4 profiles first.

### M7 · CI, docs and host extras

- [ ] GitHub Actions: `pytest`, `llmctl validate`, `docker compose config` per backend, CPU smoke test with `cpu-any-0gb__llama32-3b-q4km`.
- [ ] Move `p4-thermal.*` to `host/nvidia-tesla-p4/` and the GPU and thermal docs to `docs/operations/`; remove them from ROSIE.
- [ ] Write `docs/profiles.md` (how to contribute a profile) and the operations runbook for homelab.refol.us.

**Done when** CI is green on a pull request, and a broken profile in a pull request fails the validate job.

### M8 · Nginx gateway (optional public API)

- [ ] `compose.gateway.yml`: official `nginx` image on `llm-net`, the only service with a published port; not in `COMPOSE_FILE` unless enabled.
- [ ] `gateway/templates/llm.conf.template` from the spec: key map, route allow-list, `limit_req` and `limit_conn` per key, body size, timeouts, streaming.
- [ ] `llmctl gateway add-key <client>` / `revoke-key <client>`: writes `gateway/clients.map` (git-ignored) and reloads Nginx.
- [ ] Start both llama.cpp servers with `--api-key ${LLAMA_INTERNAL_KEY}`; update ROSIE and other internal apps to send that key instead of `not-needed`.
- [ ] Cloudflare Tunnel to the gateway port, with WAF and bot protection on the hostname.
- [ ] Tests: `nginx -t` in CI, plus a script that checks each control below against a running stack.

**Done when**, from outside the LAN through the tunnel: no key or a revoked key gets 401; `/metrics`, `/slots`, `/props` and any Qdrant path get 404; a second concurrent request on one key gets 429; a 1 MB body gets 413; and a valid key streams a chat completion. ROSIE still works on `llm-net` with the internal key.

## Out of scope and risks

**Not in v0.1:** ROCm and Vulkan overrides (no hardware to test on), more than one GPU, built-in authentication inside the model containers (M8 adds it at the gateway), a shared client library, a hard max_tokens clamp at the gateway (needs njs), and the recipe app itself, which gets its own spec once M5 is done.

| Risk | Effect | Mitigation |
| --- | --- | --- |
| Qdrant volume name differs from `rosie_qdrant-data` | ROSIE starts with an empty index | Check `docker volume ls` before M5; back up the volume first |
| A newer `server-cuda` image drops Pascal support | P4 stack fails to start | Pin the image to a known build tag in the P4 profile during M1 |
| llama.cpp changes a flag or default | Rendered command breaks or behaves differently | Set every flag explicitly; `tested.llama_cpp` records the build each profile was checked on |
| ROSIE and llm-services both running old and new Compose files | Two Qdrant or llama containers fight over the GPU | Stop ROSIE (`docker compose down`) before the first `up` in M3 |
