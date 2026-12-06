from pathlib import Path

import pytest

from llmctl.profiles import check_file, slugify

REPO = Path(__file__).resolve().parent.parent
FIXTURES = Path(__file__).resolve().parent / "fixtures"

# Broken fixture directory -> the field its error must name.
INVALID_CASES = {
    "unknown-top-level-key": "imagee",
    "unknown-nested-key": "chat.ctx-size",
    "missing-required-field": "embedding.dimensions",
    "bad-schema-version": "schema_version",
    "bad-n-gpu-layers": "chat.n_gpu_layers",
    "zero-ctx-size": "chat.ctx_size",
    "string-ctx-size": "chat.ctx_size",
    "zero-parallel": "embedding.parallel",
    "http-url": "chat.url",
    "bad-sha256": "embedding.sha256",
    "model-file-with-path": "chat.file",
    "bad-backend": "backend",
    "bad-pooling": "embedding.pooling",
    "bad-tested-date": "tested.date",
    "extra-args-control-char": "chat.extra_args",
    "bad-file-name": "file name",
    "vendor-mismatch": "card.vendor",
    "model-mismatch": "card.model",
    "vram-mismatch": "card.vram_gb",
    "cuda13-on-pascal": "backend",
    "cuda-on-amd": "backend",
    "rocm-on-nvidia": "backend",
    "gpu-backend-on-cpu": "backend",
    "cuda13-image-on-cuda12": "image",
    "not-a-mapping": "(top level)",
    "invalid-yaml": "yaml",
}


def _fixture(case: str) -> Path:
    (path,) = (FIXTURES / "invalid" / case).glob("*.yaml")
    return path


def test_every_invalid_fixture_has_a_case():
    on_disk = {p.name for p in (FIXTURES / "invalid").iterdir() if p.is_dir()}
    assert on_disk == set(INVALID_CASES)


@pytest.mark.parametrize("path", sorted((FIXTURES / "valid").glob("*.yaml")), ids=lambda p: p.name)
def test_valid_fixtures_pass_without_issues(path):
    result = check_file(path)
    assert result.issues == []
    assert result.profile is not None


@pytest.mark.parametrize("case, field", INVALID_CASES.items(), ids=list(INVALID_CASES))
def test_invalid_fixture_fails_naming_the_field(case, field):
    result = check_file(_fixture(case))
    assert result.errors, f"{case} should fail"
    assert field in [issue.field for issue in result.errors], result.errors
    assert all(issue.message for issue in result.errors)


def test_repo_profiles_have_no_errors():
    paths = sorted((REPO / "profiles").glob("*.yaml"))
    assert paths
    for path in paths:
        assert check_file(path).errors == [], path


def test_p4_profile_matches_rosie_settings():
    profile = check_file(REPO / "profiles" / "nvidia-tesla-p4-8gb__llama31-8b-q4km.yaml").profile
    assert profile is not None
    assert profile.backend == "cuda12"
    assert profile.compose_family == "cuda"
    assert "cuda13" not in profile.image
    assert (profile.chat.alias, profile.embedding.alias) == ("local-chat", "local-embedding")
    assert (profile.chat.n_gpu_layers, profile.chat.ctx_size, profile.chat.parallel) == (99, 10240, 1)
    assert profile.chat.file == "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"
    assert profile.embedding.file == "nomic-embed-text-v1.5.Q4_K_M.gguf"
    assert (profile.embedding.pooling, profile.embedding.ubatch_size) == ("mean", 1024)
    assert profile.embedding.dimensions == 768


def test_placeholders_are_warnings_not_errors(tmp_path):
    text = (FIXTURES / "valid" / "nvidia-test-card-8gb__test-chat-q4.yaml").read_text()
    text = text.replace("a" * 64, "<fill in>").replace("llama_cpp: b1000", "llama_cpp: <build>")
    path = tmp_path / "nvidia-test-card-8gb__test-chat-q4.yaml"
    path.write_text(text)

    result = check_file(path)
    assert result.errors == []
    assert {i.field for i in result.warnings} == {"chat.sha256", "tested.llama_cpp"}


def test_unpinned_image_and_missing_tested_warn(tmp_path):
    text = (FIXTURES / "valid" / "nvidia-test-card-8gb__test-chat-q4.yaml").read_text()
    text = text.replace("server-cuda-b1000", "server-cuda").split("tested:")[0]
    path = tmp_path / "nvidia-test-card-8gb__test-chat-q4.yaml"
    path.write_text(text)

    result = check_file(path)
    assert result.errors == []
    assert {i.field for i in result.warnings} == {"image", "tested"}


def test_alias_defaults(tmp_path):
    text = (FIXTURES / "valid" / "nvidia-test-card-8gb__test-chat-q4.yaml").read_text()
    text = text.replace("  alias: local-chat\n", "").replace("  alias: local-embedding\n", "")
    path = tmp_path / "nvidia-test-card-8gb__test-chat-q4.yaml"
    path.write_text(text)

    profile = check_file(path).profile
    assert (profile.chat.alias, profile.embedding.alias) == ("local-chat", "local-embedding")


def test_missing_file_is_an_error(tmp_path):
    result = check_file(tmp_path / "nvidia-x-8gb__y.yaml")
    assert [i.field for i in result.errors] == ["file"]


@pytest.mark.parametrize(
    "name, slug",
    [("Tesla P4", "tesla-p4"), ("RTX 3060", "rtx-3060"), ("any", "any"), ("Radeon RX 6800 XT", "radeon-rx-6800-xt")],
)
def test_slugify(name, slug):
    assert slugify(name) == slug


@pytest.mark.parametrize(
    "image, pinned",
    [
        ("ghcr.io/ggml-org/llama.cpp:server-cuda12", False),
        ("ghcr.io/ggml-org/llama.cpp:server-cuda", False),
        ("ghcr.io/ggml-org/llama.cpp", False),
        ("ghcr.io/ggml-org/llama.cpp:server-cuda12-b4500", True),
        ("ghcr.io/ggml-org/llama.cpp:server-cuda-b1000", True),
        ("ghcr.io/ggml-org/llama.cpp@sha256:" + "c" * 64, True),
        ("localhost:5000/llama.cpp:1.2.3", True),
    ],
)
def test_image_pinning_warning(tmp_path, image, pinned):
    text = (FIXTURES / "valid" / "nvidia-test-card-8gb__test-chat-q4.yaml").read_text()
    text = text.replace("ghcr.io/ggml-org/llama.cpp:server-cuda-b1000", image)
    path = tmp_path / "nvidia-test-card-8gb__test-chat-q4.yaml"
    path.write_text(text)
    assert ("image" in {i.field for i in check_file(path).warnings}) is not pinned
