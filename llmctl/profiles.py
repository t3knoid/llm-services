"""Profile schema v1: Pydantic models, loading and validation rules.

A profile is data, never code: it is read with ``yaml.safe_load`` and nothing in it
is executed. ``schema/profile.schema.json`` is generated from the models below
(``llmctl schema --write``) so the two cannot drift.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
import datetime as dt
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import unquote, urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, StrictInt, ValidationError, field_validator

SCHEMA_VERSION = 1
SCHEMA_ID = "https://github.com/t3knoid/llm-services/schema/profile.schema.json"

# A value not known yet, such as `<fill in>`. Accepted with a warning; `--strict` refuses it.
PLACEHOLDER_PATTERN = r"^<[^<>]+>$"
SHA256_PATTERN = r"^[0-9a-fA-F]{64}$"
HTTPS_URL_PATTERN = r"^https://[^\s/]+/\S+$"
GGUF_FILE_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]*\.gguf$"
NAME_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]*$"
SLUG_PATTERN = r"^[a-z0-9]+(?:-[a-z0-9]+)*$"
IMAGE_PATTERN = r"^\S+$"

# profiles/<vendor>-<card>-<vram>gb__<profile-name>.yaml
FILE_NAME_RE = re.compile(
    r"^(?P<vendor>[a-z0-9]+)-(?P<card>[a-z0-9]+(?:-[a-z0-9]+)*)-(?P<vram>\d+)gb"
    r"__(?P<profile>[a-z0-9]+(?:-[a-z0-9]+)*)\.yaml$"
)

Vendor = Literal["nvidia", "amd", "intel", "apple", "cpu"]
Backend = Literal["cuda12", "cuda13", "rocm", "vulkan", "cpu"]
Pooling = Literal["none", "mean", "cls", "last", "rank"]

# NVIDIA architectures whose support CUDA 13 removed.
CUDA13_UNSUPPORTED_ARCHS = frozenset({"kepler", "maxwell", "pascal", "volta"})

Placeholder = Annotated[str, Field(pattern=PLACEHOLDER_PATTERN)]
Sha256 = Annotated[str, Field(pattern=SHA256_PATTERN)]
NGpuLayers = Annotated[StrictInt, Field(ge=0)] | Literal["auto", "all"]


def is_placeholder(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(PLACEHOLDER_PATTERN, value) is not None


def slugify(text: str) -> str:
    """`Tesla P4` -> `tesla-p4`: the form a card name takes in a profile file name."""
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


class _Block(BaseModel):
    # Unknown keys are errors at every level, so typos fail fast.
    model_config = ConfigDict(extra="forbid")


class Card(_Block):
    vendor: Vendor = Field(description="Must match the <vendor> part of the file name.")
    model: str = Field(
        min_length=1,
        description="Marketing name, e.g. `Tesla P4`; slugged, it must match the <card> part of the file name.",
    )
    vram_gb: Annotated[StrictInt, Field(ge=0)] = Field(
        description="Whole GB of VRAM; must match the <vram> part of the file name. 0 for CPU-only."
    )
    arch: Annotated[str, Field(pattern=SLUG_PATTERN)] | None = Field(
        default=None, description="GPU architecture, e.g. `pascal`, `ampere`, `rdna2`."
    )
    match: list[Annotated[str, Field(min_length=1)]] = Field(
        default_factory=list,
        description="Substrings matched against nvidia-smi / rocm-smi card names by `llmctl detect`.",
    )


class _ModelServer(_Block):
    file: str = Field(
        pattern=GGUF_FILE_PATTERN,
        description="GGUF file name inside LLAMA_MODELS_PATH (no directories). Rendered to --model.",
    )
    url: str = Field(pattern=HTTPS_URL_PATTERN, description="HTTPS download URL for `file`.")
    sha256: Sha256 | Placeholder = Field(
        description="SHA-256 of `file` (64 hex characters), or a `<fill in>` placeholder until known."
    )
    n_gpu_layers: NGpuLayers = Field(
        description="Layers kept in VRAM: a number, `auto` or `all`. Rendered to --n-gpu-layers."
    )
    ctx_size: Annotated[StrictInt, Field(gt=0)] = Field(
        description="Context size in tokens, shared by all slots. Rendered to --ctx-size."
    )
    parallel: Annotated[StrictInt, Field(ge=1)] = Field(
        description="Server slots (concurrent requests). Rendered to --parallel."
    )
    extra_args: list[str] = Field(
        default_factory=list,
        description="Extra llama.cpp arguments, passed as an argument list (never through a shell).",
    )

    @field_validator("sha256", mode="before")
    @classmethod
    def _check_sha256(cls, value: Any) -> Any:
        if isinstance(value, str) and (
            re.fullmatch(SHA256_PATTERN, value) or is_placeholder(value)
        ):
            return value
        raise ValueError("must be 64 hex characters, or a '<fill in>' placeholder until it is known")

    @field_validator("n_gpu_layers", mode="before")
    @classmethod
    def _check_n_gpu_layers(cls, value: Any) -> Any:
        if value in ("auto", "all"):
            return value
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
        raise ValueError("must be a whole number >= 0, 'auto' or 'all'")

    @field_validator("file", mode="before")
    @classmethod
    def _check_file(cls, value: Any) -> Any:
        if isinstance(value, str) and not re.fullmatch(GGUF_FILE_PATTERN, value):
            raise ValueError("must be a bare .gguf file name (letters, digits, '.', '_', '-'; no directories)")
        return value

    @field_validator("url", mode="before")
    @classmethod
    def _check_url(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.startswith("https://"):
            raise ValueError("must be an https:// URL")
        return value

    @field_validator("extra_args")
    @classmethod
    def _check_extra_args(cls, value: list[str]) -> list[str]:
        for arg in value:
            if not arg or any(ord(ch) < 32 for ch in arg):
                raise ValueError("arguments must be non-empty and contain no control characters")
        return value


class ChatModel(_ModelServer):
    alias: str = Field(
        default="local-chat",
        pattern=NAME_PATTERN,
        description="Model name apps send; rendered to --alias.",
    )


class EmbeddingModel(_ModelServer):
    alias: str = Field(
        default="local-embedding",
        pattern=NAME_PATTERN,
        description="Model name apps send; rendered to --alias.",
    )
    dimensions: Annotated[StrictInt, Field(ge=1)] = Field(
        description="Vector size; Qdrant collections must match it."
    )
    pooling: Pooling = Field(description="Rendered to --pooling.")
    ubatch_size: Annotated[StrictInt, Field(ge=1)] = Field(
        description="Physical batch size; one input must fit in it. Rendered to --ubatch-size."
    )


class Tested(_Block):
    by: str = Field(min_length=1, description="Who tested the profile.")
    date: dt.date = Field(description="When it was tested (YYYY-MM-DD).")
    llama_cpp: str = Field(min_length=1, description="llama.cpp build it was tested on, e.g. `b4500`.")
    vram_used_gb: Annotated[float, Field(ge=0)] | None = None
    tokens_per_sec: Annotated[float, Field(ge=0)] | None = None


class Profile(_Block):
    """One tested combination of card, backend and models."""

    model_config = ConfigDict(extra="forbid", title="llm-services GPU profile (schema v1)")

    schema_version: Literal[1]
    card: Card
    backend: Backend = Field(description="Selects compose.<family>.yml.")
    image: str = Field(
        pattern=IMAGE_PATTERN, description="llama.cpp server image; a pinned build tag is preferred."
    )
    chat: ChatModel
    embedding: EmbeddingModel
    tested: Tested | None = Field(default=None, description="Required for shared profiles.")
    notes: str | None = None

    @property
    def compose_family(self) -> str:
        """`cuda12` and `cuda13` both use compose.cuda.yml."""
        return "cuda" if self.backend.startswith("cuda") else self.backend


def json_schema() -> dict[str, Any]:
    schema = Profile.model_json_schema(mode="validation")
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", "$id": SCHEMA_ID, **schema}


def render_json_schema() -> str:
    return json.dumps(json_schema(), indent=2) + "\n"


# --------------------------------------------------------------------------- validation


@dataclass(frozen=True)
class Issue:
    level: Literal["error", "warning"]
    field: str
    message: str


@dataclass
class Result:
    path: Path
    issues: list[Issue]
    profile: Profile | None = None

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.level == "error"]

    @property
    def warnings(self) -> list[Issue]:
        return [i for i in self.issues if i.level == "warning"]


def _loc(loc: tuple[int | str, ...]) -> str:
    out = ""
    for part in loc:
        out += f"[{part}]" if isinstance(part, int) else (f".{part}" if out else str(part))
    return out or "(top level)"


def _pydantic_issues(exc: ValidationError) -> list[Issue]:
    issues = []
    for err in exc.errors(include_url=False):
        if err["type"] == "extra_forbidden":
            message = "unknown key (typo?)"
        elif err["type"] == "missing":
            message = "required field is missing"
        else:
            message = err["msg"].removeprefix("Value error, ")
        issues.append(Issue("error", _loc(err["loc"]), message))
    return issues


def _file_name_issue(path: Path) -> Issue | None:
    if FILE_NAME_RE.match(path.name):
        return None
    return Issue(
        "error",
        "file name",
        f"'{path.name}' is not <vendor>-<card>-<vram>gb__<profile-name>.yaml "
        "(lowercase, hyphen-separated)",
    )


def _name_issues(path: Path, card: Card) -> list[Issue]:
    m = FILE_NAME_RE.match(path.name)
    if not m:
        return [_file_name_issue(path)]
    issues = []
    if m["vendor"] != card.vendor:
        issues.append(
            Issue("error", "card.vendor", f"'{card.vendor}' does not match file name vendor '{m['vendor']}'")
        )
    if m["card"] != slugify(card.model):
        issues.append(
            Issue(
                "error",
                "card.model",
                f"'{card.model}' (slug '{slugify(card.model)}') does not match file name card '{m['card']}'",
            )
        )
    if int(m["vram"]) != card.vram_gb:
        issues.append(
            Issue("error", "card.vram_gb", f"{card.vram_gb} does not match file name VRAM '{m['vram']}gb'")
        )
    return issues


def _backend_issues(p: Profile) -> list[Issue]:
    vendor, backend, arch = p.card.vendor, p.backend, p.card.arch
    issues = []
    if vendor == "cpu":
        if backend != "cpu":
            issues.append(Issue("error", "backend", f"'{backend}' is not allowed for vendor 'cpu'; use 'cpu'"))
        if p.card.vram_gb != 0:
            issues.append(Issue("error", "card.vram_gb", "must be 0 for vendor 'cpu'"))
    if backend.startswith("cuda") and vendor != "nvidia":
        issues.append(Issue("error", "backend", f"'{backend}' requires an NVIDIA card, not '{vendor}'"))
    if backend == "rocm" and vendor != "amd":
        issues.append(Issue("error", "backend", f"'rocm' requires an AMD card, not '{vendor}'"))
    if backend == "cuda13" and arch in CUDA13_UNSUPPORTED_ARCHS:
        issues.append(
            Issue("error", "backend", f"CUDA 13 does not support arch '{arch}'; use 'cuda12'")
        )
    if backend == "cuda12" and "cuda13" in p.image:
        issues.append(Issue("error", "image", f"'{p.image}' is a CUDA 13 image but backend is 'cuda12'"))
    return issues


def _warnings(p: Profile) -> list[Issue]:
    issues = []
    for block_name, block in (("chat", p.chat), ("embedding", p.embedding)):
        if is_placeholder(block.sha256):
            issues.append(
                Issue("warning", f"{block_name}.sha256", "checksum not filled in; downloads cannot be verified")
            )
        url_file = unquote(urlsplit(block.url).path.rsplit("/", 1)[-1])
        if url_file != block.file:
            issues.append(
                Issue("warning", f"{block_name}.url", f"URL file name '{url_file}' differs from file '{block.file}'")
            )
    name_and_tag = p.image.split("@", 1)[0].rsplit("/", 1)[-1]
    tag = name_and_tag.split(":", 1)[1] if ":" in name_and_tag else ""
    # Pinned = a digest, a llama.cpp build number (`server-cuda12-b4500`) or a version (`1.2`).
    # `server-cuda12` has a digit but still floats.
    if "@" not in p.image and not re.search(r"(?:^|[-_.])b\d+(?:$|[-_.])|\d+\.\d+", tag):
        issues.append(
            Issue("warning", "image", f"tag '{tag or 'latest'}' is not pinned to a build; pin it for reproducibility")
        )
    if p.tested is None:
        issues.append(Issue("warning", "tested", "missing; required for shared profiles"))
    elif is_placeholder(p.tested.llama_cpp):
        issues.append(Issue("warning", "tested.llama_cpp", "llama.cpp build not filled in"))
    return issues


def check_file(path: Path) -> Result:
    """Run every validation rule on one profile file."""
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        return Result(path, [Issue("error", "file", f"cannot read: {exc.strerror or exc}")])
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        where = f" at line {mark.line + 1}, column {mark.column + 1}" if mark else ""
        problem = getattr(exc, "problem", None) or str(exc)
        return Result(path, [Issue("error", "yaml", f"not valid YAML{where}: {problem}")])
    if not isinstance(data, dict):
        return Result(path, [Issue("error", "(top level)", "profile must be a YAML mapping")])

    try:
        profile = Profile.model_validate(data)
    except ValidationError as exc:
        name_issue = _file_name_issue(path)
        return Result(path, ([name_issue] if name_issue else []) + _pydantic_issues(exc))

    issues = _name_issues(path, profile.card) + _backend_issues(profile)
    issues += _warnings(profile)
    return Result(path, issues, profile)
