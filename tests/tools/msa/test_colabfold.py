import subprocess
from pathlib import Path

import pytest

from protrelay.tools.msa import colabfold


def test_local_pairing_order_and_missing_partner(tmp_path):
    a, b = tmp_path / "a.a3m", tmp_path / "b.a3m"
    a.write_text(">query key=-1\nAA\n>server_row_3 key=3\nA-\n")
    b.write_text(">query key=-1\nGGG\n>server_row_3 key=3\nG-G\n")
    spec = {
        "mode": "paired",
        "chains": [
            {"id": "Z", "sequence": "AA", "a3m": str(a)},
            {"id": "J", "sequence": "GGG", "a3m": str(b)},
        ],
    }
    inv = colabfold.prepare(spec, tmp_path / "r")
    assert inv.settings["requested"] == {"mode": "paired"}
    assert "model" not in inv.settings
    import sys

    subprocess.run([sys.executable, *inv.argv], check=True, cwd=inv.cwd)
    result = colabfold.collect(inv, "p1")
    assert result.state == "complete"
    assert set(result.metadata) == {"cache_key", "mode", "chain_order", "sequences", "depths"}
    assert result.metadata["mode"] == "paired"
    assert result.metadata["chain_order"] == ["Z", "J"]
    assert result.metadata["depths"] == [2, 2]
    b.write_text(b.read_text().replace("key=3", "key=4"))
    with pytest.raises(ValueError, match="pair"):
        colabfold.prepare(spec, tmp_path / "changed")


def test_search_identity(tmp_path):
    params = {
        "server_url": "https://example.invalid",
        "db_revision": "DB1",
        "mode": "unpaired",
        "chains": [{"id": "T", "sequence": "AA"}],
        "search": True,
    }
    key = colabfold.prepare(params, tmp_path / "base").settings["cache_key"]
    for change in (
        {"db_revision": "DB2"},
        {"server_url": "https://else.invalid"},
        {"search_settings": {"use_filter": False}},
    ):
        assert (
            colabfold.prepare({**params, **change}, tmp_path / "other").settings[
                "cache_key"
            ]
            != key
        )


def test_supplied_paired_files_may_open_with_a_cardinality_line(tmp_path):
    import sys

    a, b = tmp_path / "a.a3m", tmp_path / "b.a3m"
    a.write_text("#2\t1\n>query key=-1\nAA\n>server_row_3 key=3\nA-\n")
    b.write_text("#3\t1\n>query key=-1\nGGG\n>server_row_3 key=3\nG-G\n")
    spec = {
        "mode": "paired",
        "chains": [
            {"id": "Z", "sequence": "AA", "a3m": str(a)},
            {"id": "J", "sequence": "GGG", "a3m": str(b)},
        ],
    }
    inv = colabfold.prepare(spec, tmp_path / "r")
    subprocess.run([sys.executable, "-I", *inv.argv], check=True, cwd=inv.cwd)
    assert colabfold.collect(inv, "p1").metadata["depths"] == [2, 2]
    written = Path(inv.expected["a3m_Z"]).read_text()
    assert written == ">query key=-1\nAA\n>server_row_3 key=3\nA-\n"


@pytest.mark.parametrize("mode", ["query-only", "unpaired"])
def test_per_chain_local_evidence(tmp_path, mode):
    import sys

    chain = {"id": "K", "sequence": "AC"}
    if mode == "unpaired":
        supplied = tmp_path / "with_hits.a3m"
        supplied.write_text(">first\nAC\n>hit\nAb-\n")
        chain["a3m"] = str(supplied)
    invocation = colabfold.prepare({"mode": mode, "chains": [chain]}, tmp_path / "w")
    assert invocation.settings["requested"] == {"mode": mode}
    subprocess.run([sys.executable, "-I", *invocation.argv], check=True)
    assert colabfold.collect(invocation, "m").metadata["depths"] == (
        [1] if mode == "query-only" else [2]
    )
    Path(invocation.expected["a3m_K"]).write_text(">query\nGD\n")
    assert colabfold.collect(invocation, "m").state == "failed"


def test_native_paired_response_preserves_incomplete_rows():
    import io
    import tarfile

    from protrelay.tools.msa.colabfold.transport import read_pair

    payload = (
        b">101\nAA\n>left\nA-\n>other\nGG\n\x00>102\nGC\n>right\nGC\n>missing\n--\n"
    )
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        obj = tarfile.TarInfo("pair.a3m")
        obj.size = len(payload)
        tar.addfile(obj, io.BytesIO(payload))
    alignments, rows = read_pair(buf.getvalue(), ["AA", "GC"])
    assert [r["retained"] for r in rows] == [True, False]
    assert "key=1" in alignments[1] and "key=2" not in alignments[1]


def test_verified_query_cache_is_reused_offline(tmp_path):
    import hashlib
    import io
    import json
    import sys
    import tarfile

    from protrelay.tools.msa.colabfold.quality import alignment_quality
    from protrelay.tools.msa.colabfold.transport import fingerprint

    cache = tmp_path / "retained"
    spec = {
        "mode": "unpaired",
        "search": True,
        "server_url": "https://unused.invalid",
        "db_revision": "tag",
        "search_settings": {"use_env": False},
        "chains": [{"id": "A", "sequence": "AC"}],
        "runtime": {"msa_cache": str(cache), "offline": True},
    }
    inv = colabfold.prepare(spec, tmp_path / "work")
    query = json.loads(Path(inv.argv[1]).read_text())["queries"][0]
    entry = cache / "entries" / fingerprint(query)
    entry.mkdir(parents=True)
    data = b">101\nAC\n>f1\nCC\n"
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        member = tarfile.TarInfo("uniref.a3m")
        member.size = len(data)
        tar.addfile(member, io.BytesIO(data))
    raw = buf.getvalue()
    (entry / "response.tar.gz").write_bytes(raw)
    (entry / "archive.json").write_text(
        json.dumps(
            {
                "identity": query,
                "ticket_id": "original",
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        )
    )
    subprocess.run([sys.executable, *inv.argv], check=True)
    assert colabfold.collect(inv, "q").metadata["depths"] == [2]
    quality = alignment_quality(Path(inv.expected["a3m_A"]), "AC")
    assert quality["rows"] == 2 and quality["neff"]["value"] == 2
    (entry / "response.tar.gz").write_bytes(b"changed")
    assert (
        subprocess.run([sys.executable, *inv.argv], capture_output=True).returncode != 0
    )
