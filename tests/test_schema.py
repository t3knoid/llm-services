import json
from pathlib import Path

from llmctl.profiles import json_schema, render_json_schema

SCHEMA_FILE = Path(__file__).resolve().parent.parent / "schema" / "profile.schema.json"


def test_checked_in_schema_matches_models():
    assert SCHEMA_FILE.read_text(encoding="utf-8") == render_json_schema(), (
        "schema/profile.schema.json is out of date; run `llmctl schema --write`"
    )


def test_schema_forbids_unknown_keys_everywhere():
    schema = json_schema()
    assert schema["additionalProperties"] is False
    for name, definition in schema["$defs"].items():
        assert definition["additionalProperties"] is False, name


def test_schema_required_top_level_fields():
    schema = json_schema()
    assert set(schema["required"]) == {"schema_version", "card", "backend", "image", "chat", "embedding"}
    assert json.dumps(schema)  # serialisable
