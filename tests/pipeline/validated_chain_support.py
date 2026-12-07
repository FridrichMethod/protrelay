"""Runners for the validated whole-chain test: RFD4, LigandMPNN, four folds, two stability scores.

Every stage runs the real adapter `prepare` and `collect` and the shard machinery of the
installed distribution: the shard document, `task_identity`, `bind_shard`, `Coordinator.register`,
`preflight`, `run_worker`, the return checkpoint and its stored objects. Only the native tools
are replaced. `native_stub` writes the files each tool would leave behind from the invocation
and from the bytes it was given, so a changed input changes every file derived from it and the
connections between stages carry content. Fixture evidence on CPU: no model ran.

The chain starts at an annotated target file, RFD4 designs a binder A against target chain B,
LigandMPNN designs chain A, a fold backend predicts the designed complex and two absolute
stability variants score the folded structure.
"""

import json
import shutil
import sqlite3
import subprocess
from contextlib import closing
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from unittest import mock

from protrelay import runtime, tools
from protrelay.contracts import Artifact, NativeInvocation
from protrelay.execution import Coordinator, preflight, run_worker, settings_report, task_identity
from protrelay.execution.alignment import ERROR, align, check_observation
from protrelay.execution.checkpoints import object_locator
from protrelay.execution.protocol import bind_shard, model_asset_fingerprint
from protrelay.execution.worker import write_json
from protrelay.pipeline import declared_roles, read_checkpoint, read_worker_results
from protrelay.runtime import Run
from protrelay.runtime.policy import check_policy
from tests.input_evidence import input_evidence

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "handoff"
PROTOCOL = {"dtype": "fp32"}
FOLD_SETTINGS = {"dtype": "fp32"}
RFD4_SEED = 31
CAPABILITIES = {"clean": "tracked", "imports": "checkout", "assets": "consumed"}


def git(root, *args):
    return subprocess.run(
        ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t", *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def make_checkout(root):
    """A git checkout that stands in for the vendor source tree of every native tool."""
    root.mkdir(parents=True)
    git(root, "init", "-q")
    (root / "tracked.py").write_text("x = 1\n")
    git(root, "add", ".")
    git(root, "commit", "-qm", "base")
    return root


def write_target(path, extra=""):
    """The annotated file that RFD4 designs against; `extra` changes its bytes at one path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((FIXTURES / "identical_chains.cif").read_bytes() + extra.encode())
    return path


# Stand-in native outputs ----------------------------------------------------------------


def _annotated(text, digest):
    """The RFD4 fixture as the native writer leaves it, derived from the bytes it was given.

    The generated structure carries the `annotation_src-component_1_atom` column of the native
    writer, a data block named by the input digest and a coordinate shift taken from it, so a
    changed input gives a different design.
    """
    shift = (int(digest[:6], 16) % 997) / 1000
    out = []
    for line in text.splitlines():
        if line.startswith("data_"):
            line = f"data_rfd4_{digest[:12]}"
        elif line == "_atom_site.pdbx_PDB_model_num":
            line += "\n_atom_site.annotation_src-component_1_atom"
        elif line.startswith(("ATOM", "HETATM")):
            fields = line.split()
            fields[10] = f"{float(fields[10]) + shift:.3f}"
            line = " ".join(fields) + " ?"
        out.append(line)
    return "\n".join(out) + "\n"


def write_rfd4(invocation):
    work = Path(invocation.cwd)
    (member,) = invocation.settings["members"]
    replay = invocation.settings["replay"]
    stem = member["example"] + "_job0"
    generated = work / "native" / stem / (stem + "_generated.cif")
    generated.parent.mkdir(parents=True)
    source = (FIXTURES / "producers" / "rfd4_backbone.cif").read_text()
    generated.write_text(_annotated(source, member["input_digest"]))
    config = work / "hydra" / ".hydra" / "config.yaml"
    config.parent.mkdir(parents=True)
    config.write_text(json.dumps({"seed": replay["seed"], "batch_size": replay["batch_size"]}))
    tokens = 12
    Path(invocation.expected["batch_observation"]).write_text(
        json.dumps(
            {
                "checkpoint_loads": 1,
                "events": [],
                "native_batches": [
                    {
                        "example_ids": [member["example"]],
                        "batch_index": 0,
                        "tokens_per_member": [tokens],
                        "padded_tokens": tokens,
                        "precision": replay["requested_dtype"],
                    }
                ],
            }
        )
    )


def design_shift(digest):
    """The offset that makes the designed sequences depend on the design bytes."""
    return int(digest[:6], 16) % 17


def write_sequences(support, invocation):
    """The LigandMPNN FASTA of `support`, with sequences that depend on the design file."""
    record = tools.adapter("ligandmpnn").read_conversion(invocation)
    shift = design_shift(record.source["sha256"])
    original = support.designed_sequence
    with mock.patch.object(
        support,
        "designed_sequence",
        lambda group, draw, chain, size: original(group, draw, chain + shift, size),
    ):
        support.write_fasta(invocation)


def native_stub(support, invocation):
    if invocation.tool == "rfd4":
        write_rfd4(invocation)
    elif invocation.tool == "ligandmpnn":
        write_sequences(support, invocation)
    else:
        support.native_stub(invocation)


def native_run(invocation, dtype=None):
    """The `Run` a launcher returns: the resident record carries what the tool reports it did.

    Only a field that the tool's declaration lists as resident-sourced is reported, with the
    dtype the protocol states (`dtype`), so the observation is exactly as declared.
    """
    record = {}
    for field in tools.declaration(invocation.tool).observed:
        if field.source == "resident" and field.setting == "dtype":
            node = record
            *parents, leaf = field.path.split(".")
            for part in parents:
                node = node.setdefault(part, {})
            node[leaf] = dtype or PROTOCOL["dtype"]
    return Run(0, "", "", {"resident": record} if record else {})


def resolve(value, paths):
    """Replace each `$artifact` reference by the staged file of its role."""
    if isinstance(value, dict):
        if value.keys() == {"$artifact"}:
            return paths[value["$artifact"]]
        return {k: resolve(v, paths) for k, v in value.items()}
    if isinstance(value, list):
        return [resolve(v, paths) for v in value]
    return value


@dataclass
class Stage:
    """One executed stage: its shard document, identity, collected result and evidence."""

    name: str
    label: str
    tool: str
    shard: dict
    roles: list
    task_id: str
    result: object
    invocation: NativeInvocation
    run: Run
    envelope: dict

    def evidence(self):
        return input_evidence(self.shard, self.result)

    def policy(self):
        """The source policy of the run: recorded by a worker, checked directly otherwise."""
        if self.run is not None:
            return check_policy(
                self.tool, self.shard["binding"], tools.declaration(self.tool).guards
            )
        return self.result.metadata["execution"]["policy"]

    def report(self):
        run = self.run
        if "execution" in self.result.metadata:
            # The worker stored the provenance of the run it observed in the result.
            run = Run(0, "", "", dict(self.result.metadata["execution"]))
        return settings_report(
            self.tool, self.shard["protocol"], inv=self.invocation, result=self.result, run=run
        )


class Chain:
    """Run the stages of the chain in one way: `direct`, `worker` or `checkpoint`.

    `direct` binds the inputs of the
    shard document and calls the adapters in this process; `worker` registers the shard,
    preflights it and runs it with `run_worker`; `checkpoint` also publishes a return
    checkpoint, moves it and reads the result back from its stored objects.
    """

    def __init__(self, root, support, checkout, *, mode, opendde_binding=None, prefix=""):
        self.root, self.support = Path(root), support
        self.mode, self.checkout, self.prefix = mode, checkout, prefix
        self.opendde_binding = opendde_binding
        self.root.mkdir(parents=True, exist_ok=True)
        self.campaign = Coordinator(self.root / f"{prefix}campaign.sqlite")
        self.results = self.root / f"{prefix}results.sqlite"
        self.stages = {}
        # What the stand-in native process reports as its dtype; None is the protocol dtype.
        self.reported = None

    def launch(self, binding, invocations, **kwargs):
        """The stand-in for `runtime.run_resident`: write each tool's files, report each run."""
        runs = []
        for invocation in invocations:
            native_stub(self.support, invocation)
            runs.append(native_run(invocation, self.reported))
        return runs

    def binding(self, tool):
        native = {
            "source_dir": str(self.root / "src"),
            "weights": str(self.root),
            "cache": str(self.root),
            "foldseek": "/bin/true",
        }
        assets = {"checkpoint": self.support.record(self.root / "ligandmpnn.pt")}
        source = {"checkout": str(self.checkout), "capabilities": dict(CAPABILITIES)}
        if tool == "rfd4":
            native, assets = {"bundle_dir": str(self.root / "rfd4-bundle")}, {}
        if tool == "esmfold2-full":
            native = self.support.esmfold2_full_runtime(self.root / "snapshots")
            assets = native.pop("assets")
        if tool == "opendde":
            site = self.opendde_binding
            return {
                "source": source | site["source"],
                "native": site["native"],
                "assets": site["assets"],
            }
        return {"native": native, "source": source, "assets": assets}

    def document(self, name, tool, spec, inputs, roles, member=None):
        shard = {
            "kind": "shard",
            "schema_version": 2,
            "shard_id": name,
            "attempt": name,
            "tool": tool,
            "protocol": dict(PROTOCOL),
            "binding": self.binding(tool),
            "members": [{"member_id": member or name, "spec": spec}],
            "inputs": [asdict(a) for a in inputs],
            "requirements": {"size": 1, "stageable_sites": ["local"]},
            "output_dir": str(self.root / "out"),
            "timeout": 20,
        }
        if tool == "opendde":
            shard["protocol"]["model_assets"] = model_asset_fingerprint(shard["binding"])
        if self.mode == "checkpoint":
            shard["return_checkpoint"] = {
                "directory": str(self.root / "ck" / name),
                "roles": list(roles),
            }
        return shard

    # Execution modes ----------------------------------------------------------------

    def stage(self, label, tool, spec, inputs=(), roles=(), *, state="complete"):
        # The shard and its attempt carry the prefix; the member keeps its name, which is part
        # of the task identity.
        name = self.prefix + label
        shard = self.document(name, tool, spec, list(inputs), roles, label)
        if self.mode == "direct":
            stage = self.direct(name, label, tool, shard)
        else:
            stage = self.worked(name, label, tool, shard, state)
        stage.label, stage.roles = label, list(roles)
        self.stages[label] = stage
        return stage

    def direct(self, name, label, tool, shard):
        task_id = task_identity(shard)
        paths = {i["role"]: str(Artifact(**i).verify().resolve()) for i in shard["inputs"]}
        entries, _ = bind_shard(shard, strict=True)
        ((_, spec),) = entries
        prepared = resolve(spec, paths)
        binding = shard["binding"]
        runtime = binding["native"] | (
            {"assets": binding["assets"]} if binding.get("assets") else {}
        )
        prepared = prepared | {"runtime": runtime | prepared.get("runtime", {})}
        module = tools.adapter(tool)
        invocation = module.prepare(prepared, self.root / name / "member")
        diagnostics = align(tool, prepared, shard["protocol"], shard["binding"], invocation)
        assert [d for d in diagnostics if d.severity == ERROR] == []
        native_stub(self.support, invocation)
        run = native_run(invocation, self.reported)
        result = module.collect(invocation, label)
        assert result.state == "complete", result.metadata
        check_observation(tool, result, run, shard["protocol"])
        envelope = {"task_id": task_id}
        return Stage(name, "", tool, shard, [], task_id, result, invocation, run, envelope)

    def worked(self, name, label, tool, shard, state):
        document = {k: v for k, v in shard.items() if k not in {"attempt", "binding"}}
        self.campaign.register(document)
        diagnostics = preflight(shard, shard["binding"])
        assert [d for d in diagnostics if d.severity == ERROR] == [], diagnostics
        manifest = self.root / f"{name}.json"
        write_json(manifest, shard)
        with mock.patch.object(runtime, "run_resident", self.launch):
            run_worker(manifest)
        prepared = json.loads((self.root / "out" / name / "prepared" / f"{label}.json").read_text())
        invocation = NativeInvocation(**prepared["invocation"])
        if self.mode == "checkpoint":
            envelope, result = self.relocated(name)
        else:
            envelope, (result,) = read_worker_results(self.root / "out" / name / "results.json")
        assert result.state == state, result.metadata
        return Stage(
            name, "", tool, shard, [], envelope["task_id"], result, invocation, None, envelope
        )

    def relocated(self, name):
        """Move the published checkpoint, delete the worker output and read the moved copy."""
        moved = self.root / "moved" / name
        shutil.copytree((self.root / "ck" / name).resolve(), moved)
        shutil.rmtree(self.root / "ck")
        for native in (self.root / "out" / name).glob("native-*"):
            shutil.rmtree(native)
        shutil.rmtree(self.root / "out" / name / "objects", ignore_errors=True)
        envelope, (result,) = read_checkpoint(moved)
        native = {a["role"]: a["path"] for a in result.metadata["native_files"]}
        for artifact in result.artifacts:
            assert artifact.path == str(
                moved / object_locator(artifact.sha256, native[artifact.role])
            )
        return envelope, result

    def registered(self, label):
        """The task identity the coordinator froze at registration."""
        with closing(sqlite3.connect(self.campaign.database)) as db:
            row = db.execute(
                "SELECT task_id FROM shards WHERE shard_id=?", (self.prefix + label,)
            ).fetchone()
        return row[0]

    # Stages -------------------------------------------------------------------------

    def design_parts(self, target):
        """The specification, inputs and kept roles of the RFD4 stage for a target file."""
        spec = {
            "member_id": "design",
            "annotated_cif": {"$artifact": "target"},
            "binder_chain": "A",
            "seed": RFD4_SEED,
            "dtype": PROTOCOL["dtype"],
        }
        return (
            spec,
            [Artifact.from_path("target", target)],
            declared_roles("rfd4", kind="structure"),
        )

    def design(self, target):
        """RFD4: one member designs a binder A against the annotated target file."""
        return self.stage("design", "rfd4", *self.design_parts(target))

    def sequence(self, selected, backbone_input, draws):
        """LigandMPNN designs chain A on the design; the file serves two input roles."""
        backbone = selected.artifact
        spec = {
            **backbone_input,
            "backbone": {"$artifact": "backbone"},
            "chains_to_design": ["A"],
            "seed": self.support.SEED,
            "draw_plan": draws,
        }
        roles = declared_roles("ligandmpnn", kind="sequence") + ["structure_conversion"]
        inputs = [backbone, replace(backbone, role="design")]
        return self.stage("sequence", "ligandmpnn", spec, inputs, roles)

    def fold(self, label, molecule, *, state="complete"):
        spec = {
            "molecule": molecule.to_dict(),
            "name": "fold",
            "seed": 0,
            "settings": dict(FOLD_SETTINGS),
        }
        roles = declared_roles(label, kind="structure") + declared_roles(label, kind="confidence")
        return self.stage("fold", label, spec, roles=roles, state=state)

    def stability(self, label, selected):
        spec = {"structure": {"$artifact": "structure"}, "chain": "A"}
        artifact = replace(selected.artifact, role="structure")
        return self.stage(label, label, spec, [artifact], ["score"])
