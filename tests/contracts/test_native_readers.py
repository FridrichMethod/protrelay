"""The stdlib lock readers that native drivers carry agree with each other and the registry.

Native drivers run in vendor environments that cannot import protrelay, so each carries a
verbatim copy of one reader. These tests keep the copies identical and make them refuse
every document protrelay.revisions refuses in the fields native code reads.
"""

import inspect
import json
import re
from pathlib import Path

import pytest

from protrelay import revisions
from protrelay.tools import TOOLS, adapter
from protrelay.tools.ensemble.bioemu2 import _bioemu2_driver as bioemu2
from protrelay.tools.fold.opendde import _opendde_driver as opendde
from protrelay.tools.sequence.ligandmpnn import _resident_ligandmpnn as ligandmpnn

DRIVERS = (opendde, bioemu2, ligandmpnn)
SHARED = ("read_lock_revisions", "_strict_pairs", "_strict_constant", "_strict_float")
SHA_A, SHA_B = "a" * 40, "b" * 40


def test_every_driver_carries_the_same_reader():
    for name in SHARED:
        sources = {inspect.getsource(getattr(module, name)) for module in DRIVERS}
        assert len(sources) == 1, name
    assert len({module._SHA.pattern for module in DRIVERS}) == 1


def base():
    return {
        "schema_version": 2,
        "entrypoint": "python",
        "revisions": [
            {
                "id": "v1",
                "adapter_api": 1,
                "source": {"url": "https://example.invalid/x.git", "sha": SHA_A},
                "models": [{"id": "m1"}],
                "artifacts": [{"id": "a.pt", "sha256": "1" * 64}],
            },
            {"id": "v2", "adapter_api": 2, "source": {"sha": SHA_B}},
        ],
    }


def edit(change):
    document = base()
    change(document)
    return json.dumps(document)


def first(document):
    return document["revisions"][0]


REFUSED = {
    "schema 1": edit(lambda d: d.update(schema_version=1)),
    "schema 3": edit(lambda d: d.update(schema_version=3)),
    "schema string": edit(lambda d: d.update(schema_version="2")),
    "schema float": edit(lambda d: d.update(schema_version=2.0)),
    "schema bool": edit(lambda d: d.update(schema_version=True)),
    "no schema": edit(lambda d: d.pop("schema_version")),
    "no revisions": edit(lambda d: d.pop("revisions")),
    "empty revisions": edit(lambda d: d.update(revisions=[])),
    "revisions object": edit(lambda d: d.update(revisions={})),
    "revision not object": edit(lambda d: d["revisions"].append(7)),
    "no id": edit(lambda d: first(d).pop("id")),
    "empty id": edit(lambda d: first(d).update(id="")),
    "integer id": edit(lambda d: first(d).update(id=5)),
    "repeated id": edit(lambda d: d["revisions"][1].update(id="v1")),
    "no adapter_api": edit(lambda d: first(d).pop("adapter_api")),
    "zero adapter_api": edit(lambda d: first(d).update(adapter_api=0)),
    "bool adapter_api": edit(lambda d: first(d).update(adapter_api=True)),
    "string adapter_api": edit(lambda d: first(d).update(adapter_api="1")),
    "float adapter_api": edit(lambda d: first(d).update(adapter_api=1.0)),
    "no source": edit(lambda d: first(d).pop("source")),
    "no sha": edit(lambda d: first(d)["source"].pop("sha")),
    "short sha": edit(lambda d: first(d)["source"].update(sha=SHA_A[:12])),
    "upper sha": edit(lambda d: first(d)["source"].update(sha=SHA_A.upper())),
    "integer sha": edit(lambda d: first(d)["source"].update(sha=7)),
    "repeated sha": edit(lambda d: d["revisions"][1]["source"].update(sha=SHA_A)),
    "models object": edit(lambda d: first(d).update(models={})),
    "model not object": edit(lambda d: first(d).update(models=["m1"])),
    "model without id": edit(lambda d: first(d).update(models=[{"name": "m1"}])),
    "model integer id": edit(lambda d: first(d).update(models=[{"id": 1}])),
    "artifact without id": edit(lambda d: first(d).update(artifacts=[{"sha256": None}])),
    "not an object": "[]",
    "not json": "{",
    "duplicate key": '{"schema_version": 2, "schema_version": 2, "revisions": []}',
    "nan": edit(lambda d: None).replace('"adapter_api": 2', '"adapter_api": NaN'),
    "overflow": edit(lambda d: None).replace('"adapter_api": 2', '"adapter_api": 1e999'),
}


@pytest.mark.parametrize("text", REFUSED.values(), ids=REFUSED)
def test_native_readers_refuse_what_the_registry_refuses(text, tmp_path):
    path = tmp_path / "lock.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        revisions.parse_lock(text, "toy")
    for module in DRIVERS:
        with pytest.raises(ValueError, match="Invalid revision lock"):
            module.read_lock_revisions(path)


def shipped_documents():
    seen = {}
    for tool in TOOLS:
        if revisions.lock(tool) is not None:
            seen.setdefault(revisions.lock_path(tool), tool)
    return [(tool, path) for path, tool in seen.items()]


@pytest.mark.parametrize(("tool", "path"), shipped_documents(), ids=lambda value: str(value))
def test_native_readers_accept_every_shipped_lock_as_the_registry_reads_it(tool, path):
    expected = [
        (revision.id, revision.sha, revision.adapter_api)
        for revision in revisions.load_lock(path, tool).revisions
    ]
    for module in DRIVERS:
        observed = module.read_lock_revisions(path)
        assert [(e["id"], e["source"]["sha"], e["adapter_api"]) for e in observed] == expected


def test_a_valid_two_revision_lock_reads_the_same_everywhere(tmp_path):
    text = edit(lambda d: None)
    path = tmp_path / "lock.json"
    path.write_text(text, encoding="utf-8")
    parsed = revisions.parse_lock(text, "toy")
    expected = [(r.id, r.sha, r.adapter_api) for r in parsed.revisions]
    for module in DRIVERS:
        rows = module.read_lock_revisions(path)
        assert [(e["id"], e["source"]["sha"], e["adapter_api"]) for e in rows] == expected


def test_every_registry_adapter_serves_its_registered_revisions():
    for tool in TOOLS:
        registry = revisions.lock(tool)
        if registry is None:
            continue
        served = adapter(tool).ADAPTER_API
        assert isinstance(served, frozenset) and served, tool
        assert all(type(level) is int and level >= 1 for level in served), tool
        assert {revision.adapter_api for revision in registry.revisions} <= served, tool
    assert opendde.ADAPTER_API is adapter("opendde").ADAPTER_API
    assert ligandmpnn.ADAPTER_API is adapter("ligandmpnn").ADAPTER_API


NOTICE_ROW = re.compile(
    r"^\| `vendor/[^`]+` \| \[(?P<repo>[^,\]]+), (?P<short>[0-9a-f]{12})\]"
    r"\(https://github\.com/(?P<path>[^)]+)/tree/(?P<sha>[0-9a-f]{40})\) \| (?P<license>.+) \|$"
)


def test_third_party_notices_list_every_registered_revision():
    notices = Path(__file__).resolve().parents[2] / "THIRD_PARTY_NOTICES.md"
    rows = set()
    for line in notices.read_text(encoding="utf-8").splitlines():
        if match := NOTICE_ROW.match(line):
            assert match["repo"] == match["path"] and match["short"] == match["sha"][:12], line
            rows.add((match["path"], match["sha"], match["license"]))
    registered = set()
    for tool in TOOLS:
        registry = revisions.lock(tool)
        for revision in registry.revisions if registry is not None else ():
            url = revision.source["url"]
            assert url.startswith("https://github.com/") and url.endswith(".git"), (tool, url)
            path = url.removeprefix("https://github.com/").removesuffix(".git")
            registered.add((path, revision.sha, revision.code_license))
    assert rows == registered

