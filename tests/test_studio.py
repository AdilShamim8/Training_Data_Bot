"""Validation tests for the Training Data Studio.

The studio is a static, local-first page, so validation is structural and
cross-referential: JS syntax (via node), view completeness, and the wiring
contract — every element id the script references must exist in the HTML,
and the demo payload must match the record schema the script consumes.
"""
import json
import re
import subprocess
from pathlib import Path

import pytest

STUDIO = Path(__file__).resolve().parents[1] / "studio"
REQUIRED_VIEWS = [
    "pipeline", "explorer", "quality", "review", "preference",
    "lineage", "splits", "export", "research",
]


def test_studio_files_exist():
    for name in ("index.html", "studio.css", "studio.js", "generate_demo.py", "demo/demo-data.js"):
        assert (STUDIO / name).exists(), name


def test_javascript_parses():
    result = subprocess.run(
        ["node", "--check", str(STUDIO / "studio.js")],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr


def test_all_nine_views_present():
    html = (STUDIO / "index.html").read_text(encoding="utf-8")
    for view in REQUIRED_VIEWS:
        assert f'id="view-{view}"' in html, f"missing view: {view}"
        assert f'data-view="{view}"' in html, f"missing tab for: {view}"


def test_every_js_element_id_exists_in_html():
    js = (STUDIO / "studio.js").read_text(encoding="utf-8")
    html = (STUDIO / "index.html").read_text(encoding="utf-8")

    referenced = set(re.findall(r'\$\("([a-z0-9-]+)"\)', js))
    # ids created dynamically by the script itself are exempt
    dynamically_created = set()
    for match in re.findall(r'el\("([a-z]+)",\s*"[^"]*"\)', js):
        dynamically_created.add(match)
    defined = set(re.findall(r'id="([a-z0-9-]+)"', html))

    missing = referenced - defined
    assert not missing, f"studio.js references element ids missing from index.html: {sorted(missing)}"


def test_demo_payload_matches_the_script_schema():
    payload = json.loads((STUDIO / "demo" / "demo-dataset.json").read_text(encoding="utf-8"))
    assert payload["demo_label"].startswith("SYNTHETIC DEMO")
    assert payload["records"], "demo must contain records"
    for record in payload["records"]:
        for key in ("record_id", "task_family", "split", "source_ids", "quality"):
            assert key in record, key
    assert payload["pipeline_report"]["stages"], "demo carries the real run report"
    assert payload["split_audit"]["clean"] is True
    assert len(payload["experiments"]) >= 7, "all experiment results ship with the demo"


def test_demo_js_file_is_loadable_and_consistent():
    js = (STUDIO / "demo" / "demo-data.js").read_text(encoding="utf-8")
    assert js.startswith("// GENERATED")
    assert "window.STUDIO_DEMO" in js
    json_payload = json.loads((STUDIO / "demo" / "demo-dataset.json").read_text(encoding="utf-8"))
    embedded = json.loads(js.split("window.STUDIO_DEMO = ", 1)[1].rsplit(";", 1)[0])
    assert embedded["records"] == json_payload["records"]


def test_private_data_stays_local():
    """The script must contain no network calls — local-first is a contract."""
    js = (STUDIO / "studio.js").read_text(encoding="utf-8")
    for forbidden in ("fetch(", "XMLHttpRequest", "WebSocket", "navigator.sendBeacon"):
        assert forbidden not in js, f"network primitive {forbidden} found in the local-first studio"


def test_tablist_keyboard_pattern_is_implemented():
    """ARIA tablist contract: roving tabindex + arrow/Home/End handlers."""
    js = (STUDIO / "studio.js").read_text(encoding="utf-8")
    html = (STUDIO / "index.html").read_text(encoding="utf-8")
    assert 'role="tablist"' in html and 'aria-orientation="horizontal"' in html
    for key in ("ArrowRight", "ArrowLeft", "Home", "End"):
        assert f'"{key}"' in js, f"missing {key} handler"
    assert "tabIndex = selected ? 0 : -1" in js  # roving tabindex
    # tabs must carry role=tab for the pattern to be complete
    assert html.count('role="tab"') >= 9
