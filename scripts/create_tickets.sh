#!/usr/bin/env bash
# Creates the milestones, labels and issues for t3knoid/llm-services
# from the llm-services Implementation Plan (M1–M8).
#
# Requires: GitHub CLI (gh) logged in with repo scope.  Run:  bash create_llm_services_tickets.sh
# Safe to re-run: existing milestones and labels are reused; issues whose
# exact title already exists are skipped.
set -euo pipefail

REPO="${REPO:-t3knoid/llm-services}"
PLAN_URL="docs/design/implementation-plan.md (live: https://claude.ai/artifact/QVpk5W16UV5UCCfhSraAjF)"
SPEC_URL="https://claude.ai/artifact/Jkda9UiYfBnHx75rXd8663"
API_URL="https://claude.ai/artifact/7W4LuQ8Ny9935GzEkZYHwz"

# ---------- labels ----------
label() { # name color description
  gh label create "$1" --repo "$REPO" --color "$2" --description "$3" --force >/dev/null
}
label "profiles"   "1d76db" "GPU profile library, schema, validation"
label "llmctl"     "5319e7" "llmctl CLI"
label "compose"    "0e8a16" "Compose files and services"
label "migration"  "fbca04" "Moving ROSIE onto llm-services"
label "ci"         "bfdadc" "Tests and GitHub Actions"
label "docs"       "c5def5" "Documentation"
label "host"       "d4c5f9" "Host extras (systemd, thermal)"
label "gateway"    "b60205" "Nginx gateway / public API"
label "security"   "e99695" "Security-relevant change"

# ---------- milestones ----------
milestone() { # title description -> prints number
  local num
  num=$(gh api "repos/$REPO/milestones?state=all&per_page=100" \
        --jq ".[] | select(.title == \"$1\") | .number" | head -n1)
  if [[ -z "$num" ]]; then
    num=$(gh api "repos/$REPO/milestones" -f title="$1" -f description="$2" --jq .number)
  fi
  echo "$num"
}

M1="M1 · Repo skeleton, profile schema, llmctl validate"
M2="M2 · llmctl use and show"
M3="M3 · Compose split: base + CUDA + CPU"
M4="M4 · llmctl download"
M5="M5 · ROSIE migration"
M6="M6 · llmctl detect and list"
M7="M7 · CI, docs and host extras"
M8="M8 · Nginx gateway (optional public API)"

milestone "$M1" "Done when: llmctl validate profiles/*.yaml exits 0, and each broken fixture exits non-zero naming the field. Plan: $PLAN_URL" >/dev/null
milestone "$M2" "Done when: llmctl use nvidia-tesla-p4-8gb__llama31-8b-q4km writes a .env whose values match ROSIE's current .env.example for every LLAMA_* key. Depends on M1." >/dev/null
milestone "$M3" "Done when: on the P4 host, docker compose up -d brings all three services up, /health returns 200 on both model servers from a container on llm-net, and nvidia-smi shows both models resident. Depends on M2." >/dev/null
milestone "$M4" "Done when: a second run downloads nothing, and a corrupted file is detected and removed. Depends on M1." >/dev/null
milestone "$M5" "Done when: ROSIE answers a known question with the same sources as before, /api/health is healthy, and rosie_documents keeps its point count. Code changes land in t3knoid/ROSIE. Depends on M3." >/dev/null
milestone "$M6" "Done when: llmctl detect on the P4 host prints Tesla P4, 8 GB and lists the P4 profiles first. Depends on M1." >/dev/null
milestone "$M7" "Done when: CI is green on a pull request, and a broken profile in a pull request fails the validate job. Depends on M3, M4, M6. Closes v0.1." >/dev/null
milestone "$M8" "Optional. Done when, through the tunnel: no/revoked key -> 401; /metrics, /slots, /props, Qdrant -> 404; 2nd concurrent request on one key -> 429; 1 MB body -> 413; valid key streams chat. ROSIE still works on llm-net. Depends on M7." >/dev/null

# ---------- issues ----------
EXISTING_TITLES=$(gh issue list --repo "$REPO" --state all --limit 500 --json title --jq '.[].title')

issue() { # milestone-title labels title body
  if grep -Fxq -- "$3" <<<"$EXISTING_TITLES"; then
    echo "skip (exists): $3"; return
  fi
  gh issue create --repo "$REPO" --milestone "$1" --label "$2" --title "$3" \
    --body "$4

---
Implementation Plan: $PLAN_URL
Developer Spec: $SPEC_URL" >/dev/null
  echo "created: $3"
}

# M1
issue "$M1" "llmctl" "Create repo skeleton and llmctl package" \
"Create \`pyproject.toml\` (Python 3.12; deps: pydantic, pyyaml, httpx; dev: pytest), the \`llmctl/\` package with \`__main__.py\`, and an \`llmctl\` console script.

**Acceptance**
- [ ] \`pip install -e '.[dev]'\` works
- [ ] \`llmctl --help\` lists the planned subcommands
- [ ] \`pytest\` runs (even with no tests yet)"

issue "$M1" "profiles" "Pydantic models for profile schema v1 and exported JSON Schema" \
"Implement the profile v1 fields from the spec's schema table as Pydantic models. Generate \`schema/profile.schema.json\` from the models so the two cannot drift.

**Acceptance**
- [ ] Unknown top-level keys are errors
- [ ] \`n_gpu_layers\` accepts an int, \`auto\` or \`all\`
- [ ] URLs must be HTTPS; \`sha256\` must be 64 hex characters
- [ ] A test fails if the checked-in JSON Schema differs from the generated one"

issue "$M1" "profiles,llmctl" "llmctl validate: naming and backend rules" \
"Check that the file name \`<vendor>-<card>-<vram>gb__<profile>.yaml\` matches the \`card\` block, and enforce backend rules: no \`cuda*\` on AMD, \`cuda13\` refused when \`arch: pascal\`.

**Acceptance**
- [ ] \`llmctl validate [files...]\` exits non-zero on any error and names the field
- [ ] Defaults to \`profiles/*.yaml\` when no files are given"

issue "$M1" "profiles" "Add Tesla P4 profile with real checksums and a pinned image" \
"Add \`profiles/nvidia-tesla-p4-8gb__llama31-8b-q4km.yaml\` matching ROSIE's current settings. Fill real \`sha256\` values for both GGUF files and pin the llama.cpp image to a known CUDA 12 build tag (Pascal-safe).

**Acceptance**
- [ ] Passes \`llmctl validate\`
- [ ] \`tested\` block filled (by, date, llama_cpp build)"

issue "$M1" "profiles,ci" "Validation test fixtures" \
"One valid fixture, plus one broken fixture per validation rule.

**Acceptance**
- [ ] Each broken fixture fails with a message naming the field
- [ ] Tests run in \`pytest\`"

# M2
issue "$M2" "llmctl" "llmctl use: render profile to .env and COMPOSE_FILE" \
"Render the keys listed in the spec (\`LLM_PROFILE\`, \`COMPOSE_FILE\`, \`LLAMA_IMAGE\`, \`LLAMA_*\`) into \`.env\` with a generated-file header, and record the active profile in \`.llm-profile\`.

**Acceptance**
- [ ] Output for the P4 profile matches ROSIE's \`.env.example\` for every \`LLAMA_*\` key
- [ ] Refuses an invalid profile"

issue "$M2" "llmctl" "Merge .env.local overrides on top of the profile" \
"Values in \`.env.local\` (models path, ports) win over profile values so local paths never go into shared profiles.

**Acceptance**
- [ ] Override precedence is tested
- [ ] \`.env.local\` is git-ignored"

issue "$M2" "llmctl" "llmctl show: print resolved settings without writing" \
"Same rendering as \`use\`, printed to stdout, nothing written.

**Acceptance**
- [ ] No files change when \`show\` runs"

issue "$M2" "llmctl,ci" "Golden-file tests for rendering" \
"One expected \`.env\` per profile under \`tests/golden/\`.

**Acceptance**
- [ ] A rendering change shows up as a readable diff in test output"

# M3
issue "$M3" "compose" "compose.yml: card-agnostic base with llm-net" \
"Declare \`llama-chat\`, \`llama-embeddings\`, \`qdrant\` and the network \`llm-net\` (\`name: llm-net\`). Images, model files and flags come from \`\${VAR}\`; no device config here.

**Acceptance**
- [ ] \`docker compose config\` succeeds with the rendered P4 \`.env\`
- [ ] Qdrant published on \`127.0.0.1:6333\` only; model servers not published"

issue "$M3" "compose" "compose.cuda.yml and compose.cpu.yml overrides" \
"\`compose.cuda.yml\`: the NVIDIA device reservation from ROSIE's compose file. \`compose.cpu.yml\`: CPU image tags, no devices.

**Acceptance**
- [ ] \`docker compose config\` succeeds for both backends"

issue "$M3" "compose" "Healthchecks for both model servers" \
"Keep ROSIE's embeddings healthcheck and add one for \`llama-chat\`.

**Acceptance**
- [ ] \`docker compose ps\` shows both healthy once models load"

issue "$M3" "compose" "Bring-up test on the P4 host" \
"Stop ROSIE first (\`docker compose down\`) so the GPU is free.

**Acceptance**
- [ ] All three services up
- [ ] \`/health\` returns 200 on both model servers from a container on \`llm-net\`
- [ ] \`nvidia-smi\` shows both models resident"

# M4
issue "$M4" "llmctl" "llmctl download: resumable HTTPS fetch" \
"Fetch missing GGUF files into \`LLAMA_MODELS_PATH\` with HTTP range resume. HTTPS only.

**Acceptance**
- [ ] An interrupted download resumes
- [ ] Non-HTTPS URLs are refused"

issue "$M4" "llmctl,security" "Verify sha256 and skip files already present" \
"Check every file against the profile's \`sha256\`. Delete the file and exit non-zero on mismatch. Skip files already present with a matching hash.

**Acceptance**
- [ ] A second run downloads nothing
- [ ] A corrupted file is detected and removed"

# M5
issue "$M5" "migration" "Back up and attach ROSIE's existing Qdrant volume" \
"Confirm the volume name with \`docker volume ls\` (expected \`rosie_qdrant-data\`), back it up, then declare it \`external\` in llm-services.

**Acceptance**
- [ ] \`rosie_documents\` point count is unchanged after the switch"

issue "$M5" "migration" "ROSIE: remove model services and join llm-net" \
"Work happens in t3knoid/ROSIE on a branch. Remove \`llama-chat\`, \`llama-embeddings\` and \`qdrant\` from ROSIE's compose file, add \`llm-net\` as an external network on \`app\`, remove \`depends_on\` on the removed services, keep the env defaults.

**Acceptance**
- [ ] ROSIE answers a known question with the same sources as before
- [ ] \`GET /api/health\` is healthy"

issue "$M5" "migration,docs" "ROSIE: update README Quick Start and architecture doc" \
"Work happens in t3knoid/ROSIE. Add \"start llm-services first\" to the Quick Start, link to the llm-services profiles doc, and update \`docs/rosie/architecture.md\`.

**Acceptance**
- [ ] Docs no longer describe the model containers as part of ROSIE"

# M6
issue "$M6" "llmctl" "llmctl detect: parse nvidia-smi output" \
"Run \`nvidia-smi --query-gpu=name,memory.total --format=csv,noheader\`. With no GPU or no tool, suggest \`cpu-*\` profiles. (\`rocm-smi\` parsing can wait until there is AMD hardware.)

**Acceptance**
- [ ] On the P4 host prints \"Tesla P4, 8 GB\" and lists the P4 profiles first
- [ ] Tests use captured \`nvidia-smi\` output"

issue "$M6" "llmctl" "llmctl list and VRAM guard in use" \
"\`list [--card] [--vendor]\` groups profiles by card. \`use\` refuses a profile whose \`card.vram_gb\` exceeds the detected VRAM unless \`--force\`.

**Acceptance**
- [ ] Guard and \`--force\` are tested"

# M7
issue "$M7" "ci" "GitHub Actions: pytest, validate, compose config" \
"Run \`pytest\`, \`llmctl validate\`, and \`docker compose config\` for each backend on every pull request.

**Acceptance**
- [ ] A broken profile in a pull request fails the validate job"

issue "$M7" "ci,profiles" "CPU smoke test with a small profile" \
"Add \`cpu-any-0gb__llama32-3b-q4km.yaml\`. In CI: \`llmctl use\`, \`llmctl download\`, \`docker compose up -d\`, then one chat and one embedding call (\`python -m llmctl.smoke\`).

**Acceptance**
- [ ] Smoke job green; prints tokens/s"

issue "$M7" "host,docs" "Move p4-thermal and GPU docs from ROSIE" \
"Move \`deploy/host/p4-thermal.*\` to \`host/nvidia-tesla-p4/\`, and \`gpu-acceleration.md\` and \`p4-thermal-controller.md\` to \`docs/operations/\`. Remove them from ROSIE (keep ROSIE's read-only \`/run/p4-thermal\` mount and \`gpu_status.py\`).

**Acceptance**
- [ ] Thermal service still runs from the new path
- [ ] ROSIE's \`/api/health/gpu\` still works"

issue "$M7" "docs" "Write docs/profiles.md and the operations runbook" \
"\`docs/profiles.md\`: naming, schema and how to contribute a profile. Operations runbook (start, swap profile, upgrade llama.cpp, recover from a bad profile) for homelab.refol.us so ROSIE can index it. Link the API usage guide: $API_URL

**Acceptance**
- [ ] A new profile can be contributed by following the doc alone"

# M8
issue "$M8" "gateway,compose" "compose.gateway.yml with Nginx" \
"Official \`nginx\` image on \`llm-net\`, the only service with a published port; only included in \`COMPOSE_FILE\` when enabled.

**Acceptance**
- [ ] Stack runs unchanged when the gateway is disabled"

issue "$M8" "gateway,security" "Nginx config template: keys, routes, limits" \
"\`gateway/templates/llm.conf.template\` from the spec: key \`map\`, route allow-list (\`/v1/chat/completions\`, \`/v1/models\`, \`/v1/embeddings\`), per-key \`limit_req\` and \`limit_conn 1\`, \`client_max_body_size 256k\`, timeouts, \`proxy_buffering off\` for streaming, log format without bodies.

**Acceptance**
- [ ] \`nginx -t\` passes in CI"

issue "$M8" "gateway,llmctl" "llmctl gateway add-key / revoke-key" \
"Write \`gateway/clients.map\` (git-ignored) and reload Nginx without restarting the models.

**Acceptance**
- [ ] A revoked key gets 401 right after the command"

issue "$M8" "gateway,security,migration" "Enable --api-key on llama.cpp; send internal key from ROSIE" \
"Start both llama.cpp servers with \`--api-key \${LLAMA_INTERNAL_KEY}\`. Update ROSIE (and other internal apps) to send that key instead of \`not-needed\`.

**Acceptance**
- [ ] ROSIE still works on \`llm-net\`
- [ ] A request without the key gets 401 from llama.cpp"

issue "$M8" "gateway,security" "Cloudflare Tunnel, WAF and gateway test script" \
"Tunnel to the gateway port with WAF and bot protection on the hostname. Add a script that checks every control from outside the LAN.

**Acceptance**
- [ ] No or revoked key -> 401
- [ ] \`/metrics\`, \`/slots\`, \`/props\`, Qdrant paths -> 404
- [ ] Second concurrent request on one key -> 429
- [ ] 1 MB body -> 413
- [ ] Valid key streams a chat completion"

echo "Done."
