"""llmctl command line: `llmctl <command> ...` or `python -m llmctl <command> ...`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from llmctl import __version__
from llmctl import render
from llmctl.profiles import Issue, check_file, render_json_schema

PROFILES_DIR = Path("profiles")
SCHEMA_PATH = Path("schema/profile.schema.json")

# Planned commands not built yet, with the milestone that adds them.
PLANNED = {
    "list": ("List profiles grouped by card", "M6"),
    "detect": ("Detect the GPU and suggest matching profiles", "M6"),
    "download": ("Fetch the profile's GGUF files and check sha256", "M4"),
}


def cmd_validate(args: argparse.Namespace) -> int:
    files = [Path(f) for f in args.files] or sorted(PROFILES_DIR.glob("*.yaml"))
    if not files:
        print(f"llmctl validate: no profiles found in {PROFILES_DIR}/", file=sys.stderr)
        return 1

    failed = 0
    for path in files:
        result = check_file(path)
        errors = result.errors + (result.warnings if args.strict else [])
        warnings = [] if args.strict else result.warnings
        for issue in errors:
            print(f"{path}: error: {issue.field}: {issue.message}")
        for issue in warnings:
            print(f"{path}: warning: {issue.field}: {issue.message}")
        if errors:
            failed += 1
        else:
            suffix = f" ({len(warnings)} warning{'s' if len(warnings) != 1 else ''})" if warnings else ""
            print(f"{path}: ok{suffix}")

    print(f"{len(files)} profile(s) checked, {failed} failed")
    return 1 if failed else 0


def cmd_schema(args: argparse.Namespace) -> int:
    text = render_json_schema()
    if args.write:
        SCHEMA_PATH.parent.mkdir(parents=True, exist_ok=True)
        SCHEMA_PATH.write_text(text, encoding="utf-8")
        print(f"wrote {SCHEMA_PATH}")
    else:
        sys.stdout.write(text)
    return 0


def _print_issues(prefix: str, issues: list[Issue], level: str) -> None:
    for issue in issues:
        print(f"{prefix}: {level}: {issue.field}: {issue.message}", file=sys.stderr)


def _build(ref: str) -> render.Rendered | None:
    try:
        rendered = render.build(ref, PROFILES_DIR)
    except render.RenderError as exc:
        print(f"llmctl: {exc}", file=sys.stderr)
        _print_issues(ref, exc.issues, "error")
        return None
    _print_issues(rendered.name, rendered.warnings, "warning")
    return rendered


def cmd_use(args: argparse.Namespace) -> int:
    rendered = _build(args.profile)
    if rendered is None:
        return 1
    try:
        render.write(rendered, force=args.force)
    except render.RenderError as exc:
        print(f"llmctl: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {render.ENV_PATH} and {render.ACTIVE_PROFILE_PATH} for {rendered.name}")
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    ref = args.profile or render.active_profile()
    if ref is None:
        print(f"llmctl show: no profile given and no {render.ACTIVE_PROFILE_PATH}; run `llmctl use <profile>`",
              file=sys.stderr)
        return 1
    rendered = _build(ref)
    if rendered is None:
        return 1
    sys.stdout.write(rendered.env_text)
    return 0


def cmd_planned(args: argparse.Namespace) -> int:
    _, milestone = PLANNED[args.command]
    print(f"llmctl {args.command}: not implemented yet (planned for {milestone})", file=sys.stderr)
    return 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llmctl", description="Turn a GPU profile into the files Docker Compose reads."
    )
    parser.add_argument("--version", action="version", version=f"llmctl {__version__}")
    sub = parser.add_subparsers(dest="command", required=True, metavar="<command>")

    p = sub.add_parser("validate", help="Check profiles against the schema, naming and backend rules")
    p.add_argument("files", nargs="*", help=f"profile files (default: {PROFILES_DIR}/*.yaml)")
    p.add_argument("--strict", action="store_true", help="treat warnings (e.g. unfilled sha256) as errors")
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("schema", help="Print the profile JSON Schema generated from the models")
    p.add_argument("--write", action="store_true", help=f"write it to {SCHEMA_PATH} instead")
    p.set_defaults(func=cmd_schema)

    p = sub.add_parser("use", help="Validate a profile, write .env and record it in .llm-profile")
    p.add_argument("profile", help="profile name (as in profiles/<name>.yaml) or path")
    p.add_argument("--force", action="store_true", help="replace a .env that llmctl did not write")
    p.set_defaults(func=cmd_use)

    p = sub.add_parser("show", help="Print the .env that `use` would write, without writing")
    p.add_argument("profile", nargs="?", help="profile name or path (default: the one in .llm-profile)")
    p.set_defaults(func=cmd_show)

    for name, (help_text, milestone) in PLANNED.items():
        p = sub.add_parser(name, help=f"{help_text} (not yet: {milestone})", add_help=False)
        p.add_argument("rest", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
        p.set_defaults(func=cmd_planned)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)
