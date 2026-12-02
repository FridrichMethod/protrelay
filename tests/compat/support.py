"""Read access to a written sample set and the checks that replay it with the installed build."""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import asdict
from pathlib import Path


class Sample:
    """One directory written by ``legacy_writer.py`` together with its manifest."""

    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory / "manifest.json").read_text())
        self.expected = self.manifest["expected"]
        self.logical_root = self.manifest["logical_root"]

    # -- files ---------------------------------------------------------------------------------

    def path(self, *parts: str) -> Path:
        return self.directory.joinpath(*parts)

    def verify_files(self) -> None:
        listed = self.manifest["files"]
        found = {
            p.relative_to(self.directory).as_posix()
            for p in self.directory.rglob("*")
            if p.is_file()
        } - {"manifest.json", ".gitattributes"}
        assert found == set(listed), sorted(found ^ set(listed))
        for name, digest in listed.items():
            assert hashlib.sha256(self.path(name).read_bytes()).hexdigest() == digest, name

    def by_digest(self) -> dict[str, Path]:
        """Every non-database file by content digest, for relocated readback."""
        table = {}
        for name, digest in sorted(self.manifest["files"].items()):
            if not name.endswith(".sqlite"):
                table.setdefault(digest, self.path(name))
        return table

    def logical(self, text: str) -> str:
        """Express a path that lies below this sample as a path of the writer's host."""
        return text.replace(str(self.directory), self.logical_root)

    # -- documents -----------------------------------------------------------------------------

    @property
    def tokens(self) -> list[str]:
        return self.expected["attempts"]

    def shard(self) -> dict:
        return json.loads(self.path("shard.json").read_text())

    def results_path(self, index: int) -> Path:
        return self.path("worker", self.tokens[index], "results.json")

    def envelope(self, index: int, relocated: dict | None = None) -> dict:
        """The verified return of one attempt as ``Coordinator.accept_return`` takes it."""
        from protrelay.pipeline import read_worker_results

        provenance, results = read_worker_results(
            self.results_path(index), relocated=relocated or self.by_digest()
        )
        return {"schema_version": 1, **provenance, "results": [asdict(r) for r in results]}

    def results(self, index: int) -> dict:
        from protrelay.pipeline import read_worker_results

        _, results = read_worker_results(self.results_path(index), relocated=self.by_digest())
        return {r.member_id: r for r in results}

    def copy(self, destination: Path) -> Sample:
        shutil.copytree(self.directory, destination)
        return Sample(destination)


def message(exc_info) -> str:
    return str(exc_info.value)
