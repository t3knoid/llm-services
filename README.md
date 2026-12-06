# llm-services
llm-services runs a shared local model stack (chat, embeddings, vector store) on one GPU host.

## Development

```sh
python3.12 -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/llmctl validate            # checks profiles/*.yaml; --strict also fails on unfilled values
.venv/bin/llmctl schema --write      # regenerate schema/profile.schema.json after changing the models
.venv/bin/llmctl show <profile>      # print the .env `use` would write
.venv/bin/llmctl use <profile>       # write .env (+ .env.local overrides) and .llm-profile
.venv/bin/pytest
```
