"""Materialize explicit per-chain alignments in a CPU interpreter."""

import json
import sys
import time
from pathlib import Path

# Runtime bindings can isolate Python with -I. Resolve this driver's wheel sibling.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from transport import A3M, atomic_bytes, atomic_json, file_sha256, search


def run(request):
    data = json.loads(request.read_text())
    mode, chains = data["mode"], data["chains"]
    out = request.parent
    if data["queries"]:
        runtime = data["runtime"]
        timeout = runtime.get("msa_timeout", 1800)
        if not 0 < timeout <= 7200:
            raise ValueError("Invalid MSA search timeout")
        cache = Path(runtime.get("msa_cache", out / "cache"))
        deadline = time.monotonic() + timeout
        alignments, sources = [], []
        for query in data["queries"]:
            rows, receipt = search(query, runtime, cache, deadline)
            alignments.extend(rows)
            sources.append(receipt)
    else:
        sources = []
        alignments = []
        for chain in chains:
            if mode == "query-only":
                alignment = ">query\n" + chain["sequence"] + "\n"
            else:
                source = Path(chain["a3m"])
                if file_sha256(source) != chain["sha256"]:
                    raise ValueError("Supplied A3M changed after preparation")
                alignment = A3M["validate_a3m"](source.read_text(), chain["sequence"])
            alignments.append(alignment)
    records = []
    for chain, alignment in zip(chains, alignments, strict=True):
        name = f"{chain['id']}.a3m"
        atomic_bytes(out / name, A3M["validate_a3m"](alignment, chain["sequence"]).encode())
        records.append(
            dict(
                chain=chain["id"],
                sha256=file_sha256(out / name),
                depth=sum(s.startswith(">") for s in alignment.splitlines()),
            )
        )
    atomic_json(
        out / "msa.json",
        dict(
            schema_version=1,
            mode=mode,
            cache_key=data["cache_key"],
            records=records,
            sources=sources,
            db_revision_verified=False,
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
