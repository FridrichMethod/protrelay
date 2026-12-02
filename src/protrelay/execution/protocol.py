"""Bind scientific inputs and compare a frozen protocol with native settings."""

import hashlib
import json
import re
from pathlib import Path

from protrelay import revisions
from protrelay.contracts import identity


def portable(value, locators, roles):
    if isinstance(value, list):
        return [portable(v, locators, roles) for v in value]
    if isinstance(value, dict):
        if value.keys() == {"$artifact"}:
            if value["$artifact"] not in roles:
                raise ValueError("Undeclared artifact role")
            return value
        return {k: portable(v, locators, roles) for k, v in value.items()}
    if isinstance(value, str):
        if value in locators:
            return {"$artifact": locators[value]}
        if value.startswith(("/", "./", "../")):
            raise ValueError(f"Undeclared scientific file path: {value}")
    return value


LEGACY = "legacy"
VALIDATED = "validated"
NO_EVIDENCE = "no content-verification evidence"
VERIFIED = "declared file slots bound to input digests"
# Suffixes that mark a string inside an inline document as a reference to a scientific file.
FILE_SUFFIXES = frozenset(
    (".cif", ".mmcif", ".pdb", ".ent", ".a3m", ".a2m", ".sto", ".hhr", ".fasta", ".fa", ".faa")
    + (".sdf", ".mol2", ".yaml", ".yml", ".json", ".csv", ".tsv", ".txt")
    + (".npy", ".npz", ".pt", ".pth", ".pkl", ".pickle", ".ckpt", ".safetensors")
)
# A compression suffix after one of FILE_SUFFIXES marks the same file (``model.a3m.gz``).
COMPRESSION_SUFFIXES = frozenset((".gz", ".bz2", ".xz", ".zst"))


def execution_mode(shard):
    """Return the shard's execution mode: ``legacy`` unless ``execution_mode`` says otherwise."""
    mode = shard.get("execution_mode", LEGACY)
    if mode not in (LEGACY, VALIDATED):
        raise ValueError(f"Unknown execution mode {mode!r}")
    return mode


def _render(path):
    text = ""
    for part in path:
        text += f"[{part}]" if isinstance(part, int) else (f".{part}" if text else part)
    return text


def _input_table(shard):
    """Validate the digest-bearing inputs and map each locator to the roles that declare it."""
    inputs = shard.get("inputs", [])
    roles, by_path = {}, {}
    for item in inputs:
        role, digest = item.get("role"), item.get("sha256")
        if not isinstance(role, str) or not role:
            raise ValueError("Every input needs a role")
        if not isinstance(digest, str) or not re.fullmatch("[a-f0-9]{64}", digest):
            raise ValueError(f"Input {role} needs a sha256 digest")
        if role in roles:
            raise ValueError("Duplicate input artifact roles")
        roles[role] = digest
        by_path.setdefault(str(item["path"]), []).append(role)
    for path, owners in by_path.items():
        if len({roles[r] for r in owners}) > 1:
            raise ValueError(f"Locator {path} names different content under roles {owners}")
    return roles, by_path


def _is_reference(value):
    return isinstance(value, dict) and value.keys() == {"$artifact"}


def _slots(tool):
    from protrelay.tools import declaration

    try:
        return declaration(tool).inputs
    except ValueError:
        return ()


def _looks_like_path(text):
    """Decide by form: a path prefix, or a file suffix with an optional compression suffix."""
    if text.startswith(("/", "./", "../", "~")):
        return True
    path = Path(text)
    if path.suffix.lower() in COMPRESSION_SUFFIXES:
        path = path.with_suffix("")
    return path.suffix.lower() in FILE_SUFFIXES


def _check_inline_paths(value, by_path, where):
    """Reject file paths nested in an inline document unless a declared input names them.

    A path string inside the document is only tied to content when it is an ``$artifact``
    reference or equals the locator of a declared input; any other path-like string would
    leave the bytes it names outside the task identity.
    """
    if isinstance(value, list):
        for index, item in enumerate(value):
            _check_inline_paths(item, by_path, f"{where}[{index}]")
    elif isinstance(value, dict):
        if not _is_reference(value):
            for key, item in value.items():
                _check_inline_paths(item, by_path, f"{where}.{key}")
    elif isinstance(value, str) and value not in by_path and _looks_like_path(value):
        raise ValueError(
            f"Unbound scientific file input {where}: {value!r} inside an inline document is "
            "not a declared input locator; supply {'$artifact': role}"
        )


def _bind_spec(tool, spec, table, scope, evidence):
    """Replace every declared file locator of ``spec`` with an ``$artifact`` reference."""
    roles, by_path = table
    for slot in _slots(tool):
        if not slot.optional and not slot.locate(spec):
            raise ValueError(f"Missing declared file input {slot.field} of {scope}")

        def bind(path, value, slot=slot):
            where = f"{scope} {_render(path)}"
            if _is_reference(value):
                role = value["$artifact"]
                if role not in roles:
                    raise ValueError("Undeclared artifact role")
            elif isinstance(value, str):
                owners = by_path.get(value, [])
                if not owners:
                    raise ValueError(
                        f"Unbound scientific file input {where}: {value!r} is not a declared "
                        "input locator; supply {'$artifact': role}"
                    )
                if len(owners) > 1:
                    raise ValueError(
                        f"Locator {value!r} at {where} is ambiguous across roles {sorted(owners)}; "
                        "supply {'$artifact': role}"
                    )
                role = owners[0]
            elif slot.inline and isinstance(value, (dict, list)):
                _check_inline_paths(value, by_path, f"{scope} {_render(path)}")
                evidence.append(
                    {"scope": scope, "field": _render(path), "kind": slot.kind, "state": "inline"}
                )
                return value
            else:
                raise ValueError(
                    f"Scientific file input {where} must be an $artifact reference or a "
                    "declared input locator"
                )
            evidence.append(
                {
                    "scope": scope,
                    "field": _render(path),
                    "kind": slot.kind,
                    "state": "bound",
                    "role": role,
                    "sha256": roles[role],
                }
            )
            return {"$artifact": role}

        spec = slot.rewrite(spec, bind)
    return spec


def _reject_ambiguous(value, ambiguous):
    if isinstance(value, list):
        for v in value:
            _reject_ambiguous(v, ambiguous)
    elif isinstance(value, dict):
        for v in value.values():
            _reject_ambiguous(v, ambiguous)
    elif isinstance(value, str) and value in ambiguous:
        raise ValueError(f"Locator {value!r} is ambiguous; supply {{'$artifact': role}}")


def bind_shard(shard):
    """Bind every declared file slot of a validated shard to a digest-bearing input role.

    Returns the canonical member specifications (in order), the canonical unit specification
    and the binding evidence. Each declared slot value must already be an ``$artifact``
    reference or a locator that exactly one declared input carries. Other strings that name
    a declared locator become references too, and an undeclared absolute or dot-relative
    path anywhere in a specification is rejected.
    """
    table = _input_table(shard)
    roles, by_path = table
    ambiguous = {p for p, owners in by_path.items() if len(owners) > 1}
    locators = {p: owners[0] for p, owners in by_path.items() if p not in ambiguous}
    evidence = []

    def canonical(spec, scope):
        bound = _bind_spec(shard["tool"], spec, table, scope, evidence)
        _reject_ambiguous(bound, ambiguous)
        return portable(bound, locators, list(roles))

    members = [
        canonical(entry["spec"], f"members[{i}]") for i, entry in enumerate(shard["members"])
    ]
    unit = shard.get("unit_spec")
    if unit is not None:
        unit = canonical(unit, "unit_spec")
    return members, unit, evidence


def validated_identity(shard):
    """Hash a validated shard so that file content, never a locator, identifies its inputs."""
    members, unit, _ = bind_shard(shard)
    inputs = sorted(
        ({"role": i["role"], "sha256": i["sha256"]} for i in shard.get("inputs", [])),
        key=lambda x: x["role"],
    )
    return identity(
        {
            "tool": shard["tool"],
            "protocol": shard["protocol"],
            "members": [{**entry, "spec": spec} for entry, spec in zip(shard["members"], members)],
            "unit": unit,
            "inputs": inputs,
            "execution_mode": VALIDATED,
        }
    )


def check_bound_spec(tool, spec, roles):
    """Require every declared file slot of a validated specification to be bound."""
    for slot in _slots(tool):
        found = slot.locate(spec)
        if not slot.optional and not found:
            raise ValueError(f"Missing declared file input {slot.field}")
        for path, value in found:
            if _is_reference(value):
                if value["$artifact"] not in roles:
                    raise ValueError("Undeclared artifact role")
            elif slot.inline and isinstance(value, (dict, list)):
                _check_inline_paths(value, {}, _render(path))
            else:
                raise ValueError(f"Unbound scientific file input {_render(path)}")


def recorded_policy(result=None):
    """The source policy report a validated worker recorded for a member result.

    ``{"state": "recorded", "report": {...}}`` maps each capability to ``verified``,
    ``declared``, ``unverifiable`` or ``not declared``. Without a result the state is
    ``unavailable`` with reason ``not_run``; a result that carries no report (a legacy run, a
    recovered member or a failure before launch) is ``unavailable`` with reason
    ``not_recorded``. The report is read from ``metadata["execution"]["policy"]``, which no
    content digest covers.
    """
    if result is None:
        return {"state": "unavailable", "reason": "not_run"}
    execution = result.metadata.get("execution")
    report = execution.get("policy") if isinstance(execution, dict) else None
    if not isinstance(report, dict):
        return {"state": "unavailable", "reason": "not_recorded"}
    return {"state": "recorded", "report": report}


def input_evidence(shard, result=None):
    """Report how the declared file slots of a shard are bound.

    A legacy shard is always labeled ``no content-verification evidence``: its slots are
    listed for inspection, but nothing in its identity requires them to be bound. A validated
    shard that binds every slot carries the content-verification label; binding failures raise.
    ``policy`` shows the source policy a validated worker recorded in ``result``
    (see ``recorded_policy``).
    """
    mode = execution_mode(shard)
    if mode == VALIDATED:
        evidence = bind_shard(shard)[2]
        label = VERIFIED
    else:
        roles = {i["role"]: i.get("sha256") for i in shard.get("inputs", [])}
        owners = {}
        for item in shard.get("inputs", []):
            owners.setdefault(str(item["path"]), []).append(item["role"])
        evidence = []
        entries = [(f"members[{i}]", e["spec"]) for i, e in enumerate(shard["members"])]
        if shard.get("unit_spec") is not None:
            entries.append(("unit_spec", shard["unit_spec"]))
        for scope, spec in entries:
            for slot in _slots(shard["tool"]):
                for path, value in slot.locate(spec):
                    role = None
                    if _is_reference(value) and value["$artifact"] in roles:
                        role = value["$artifact"]
                    elif isinstance(value, str) and len(owners.get(value, [])) == 1:
                        role = owners[value][0]
                    row = {"scope": scope, "field": _render(path), "kind": slot.kind}
                    if role is None and slot.inline and isinstance(value, (dict, list)):
                        evidence.append({**row, "state": "inline"})
                    elif role is None:
                        evidence.append({**row, "state": "unbound"})
                    else:
                        evidence.append(
                            {**row, "state": "bound", "role": role, "sha256": roles[role]}
                        )
        label = NO_EVIDENCE
    # The digest of a bound document covers its bytes, not the files those bytes name.
    uncovered = [
        {"scope": row["scope"], "field": row["field"]}
        for row in evidence
        if row["kind"] == "document" and row["state"] == "bound"
    ]
    return {
        "mode": mode,
        "content_verification": label,
        "slots": evidence,
        "paths_named_inside_bound_documents_not_covered": uncovered,
        "policy": recorded_policy(result),
    }


def _dtype(v):
    text = str(v).lower().removeprefix("torch.")
    return {
        "float32": "fp32",
        "32": "fp32",
        "32-true": "fp32",
        "bfloat16": "bf16",
        "bf16-mixed": "bf16",
        "bf16-true": "bf16",
    }.get(text, text)


def _model_inventory(binding, *, deployed=False):
    source = binding.get("source", {})
    paths = binding.get("assets", {})
    pinned = source.get("asset_digests")
    manifest = binding.get("native", {}).get("asset_inventory")
    inventory = None
    if receipt := source.get("asset_receipt"):
        data = Path(receipt).read_bytes()
        if hashlib.sha256(data).hexdigest() != source.get("asset_receipt_sha256"):
            raise ValueError("Changed model asset receipt")
        record = json.loads(data)
        model = record.get("identity", record)
        for field, declared in (("source_sha", "revision"), ("name", "model_name")):
            if declared in source and model.get(field) != source[declared]:
                raise ValueError(
                    f"Model asset receipt conflicts with source {declared}"
                )
        inventory = model.get("assets")
        if not isinstance(inventory, dict):
            raise ValueError("Missing model asset inventory in receipt")
    elif not pinned:
        raise ValueError(
            "Model assets require registered role digests or a pinned receipt"
        )
    if not paths or any(
        table is not None
        and (not isinstance(table, dict) or table.keys() != paths.keys())
        for table in (pinned, inventory, manifest)
    ):
        raise ValueError("Registered and bound model asset roles differ")

    normalized = {}
    for role, locator in paths.items():
        path = Path(locator)
        observed_size = None
        if deployed or (inventory is None and manifest is None):
            if not path.is_file():
                raise FileNotFoundError(path)
            observed_size = path.stat().st_size
        digest = pinned[role] if pinned is not None else None
        size = observed_size
        for table in (inventory, manifest):
            if table is None:
                continue
            member = table[role]
            if not isinstance(member, dict):
                raise ValueError(f"Invalid inventory entry for {role}")
            if table is manifest and member.get("path") != locator:
                raise ValueError(f"Model asset path differs for {role}")
            if size is not None and size != member.get("size"):
                raise ValueError(f"Model asset size conflicts for {role}")
            if digest is not None and digest != member.get("sha256"):
                raise ValueError(f"Model asset digest conflicts for {role}")
            size, digest = member.get("size"), member.get("sha256")
        if (
            type(size) is not int
            or size < 0
            or not isinstance(digest, str)
            or not re.fullmatch("[a-f0-9]{64}", digest)
        ):
            raise ValueError(
                f"Invalid or conflicting registered size or digest for {role}"
            )
        normalized[role] = {"size": size, "sha256": digest}
    return normalized


def model_asset_fingerprint(binding: dict) -> str:
    """Hash the canonical role, size and SHA256 inventory across host bindings."""
    return identity(_model_inventory(binding))


def check_binding(binding, protocol, *, deployed=False):
    if protocol.get("binding_state") == "unbound":
        raise ValueError("Cannot execute an unbound planning protocol")
    source = binding.get("source", {})
    requested = protocol.get("model")
    if isinstance(requested, dict):
        for key, actual in (("name", "model_name"), ("source_sha", "revision")):
            if key in requested and requested[key] != source.get(actual):
                raise ValueError(f"Binding conflicts with protocol model {key}")
    elif requested and source.get("model_name") and requested != source["model_name"]:
        raise ValueError("Binding conflicts with protocol model name")
    if {"model_assets", "asset_digests", "weight_sha256"} & protocol.keys():
        inventory = _model_inventory(binding, deployed=deployed)
        if (
            "model_assets" in protocol
            and identity(inventory) != protocol["model_assets"]
        ):
            raise ValueError("Bound model assets conflict with protocol")
        declared = dict(protocol.get("asset_digests", {}))
        if "weight_sha256" in protocol:
            role = protocol.get("weight_role", "checkpoint")
            if role in declared and declared[role] != protocol["weight_sha256"]:
                raise ValueError("Declared checkpoint identities conflict")
            declared[role] = protocol["weight_sha256"]
        for role, digest in declared.items():
            if role not in inventory or digest != inventory[role]["sha256"]:
                raise ValueError(f"Bound {role} digest conflicts with protocol")
    for key, actual in (
        ("source_revision", "revision"),
        ("asset_receipt_sha256", "asset_receipt_sha256"),
    ):
        if key in protocol and protocol[key] != source.get(actual):
            raise ValueError(f"Binding conflicts with protocol {key}")


def check_source_revision(tool, binding, served=None):
    """Tie the binding's declared vendor revision to its checkout and to the tool's registry.

    ``source.revision`` is what launch compares with the checkout HEAD; ``native.source_sha``
    and ``native.model_name`` are what an adapter selects from the registry. Both declarations
    must agree, and a declared checkout revision must be registered at an adapter_api level the
    adapter serves. Returns the registered revision, or None when nothing is declared.
    """
    source = binding.get("source", {})
    native = binding.get("native", {})
    bound, declared = source.get("revision"), native.get("source_sha")
    if bound is not None and declared is not None and bound != declared:
        raise ValueError(
            f"{tool} binding native.source_sha {declared} differs from source.revision {bound}"
        )
    named, selected = source.get("model_name"), native.get("model_name")
    if named is not None and selected is not None and named != selected:
        raise ValueError(
            f"{tool} binding native.model_name {selected!r} differs from source.model_name "
            f"{named!r}"
        )
    registry = revisions.lock(tool)
    if registry is None or not source.get("checkout") or bound is None:
        return None
    revision = registry.select(bound)
    return revision if served is None else revision.require_api(served)


def check_invocation(inv, protocol, binding):
    request = inv.settings.get("resident", {}).get("request", {})
    effective = {
        **inv.settings.get("replay", {}),
        **request,
        **inv.settings,
        **request.get("settings", {}),
        **inv.settings.get("settings", {}),
    }
    declared = {**protocol.get("settings", {}), **protocol}
    for key in (*protocol.get("settings", {}), "dtype", "seed"):
        if key in declared and key in effective:
            expected, observed = declared[key], effective[key]
            if key == "dtype":
                expected, observed = _dtype(expected), _dtype(observed)
            if expected != observed:
                raise ValueError(f"Prepared native {key} differs from protocol")
    model = protocol.get("model")
    if isinstance(model, str) and not binding.get("source", {}).get("model_name"):
        native = request.get("model", {})
        if native.get("name") and model != native["name"]:
            raise ValueError("Prepared native model differs from protocol")


def check_observed(result, run, protocol):
    resident = run.provenance.get("resident", {})
    checks = (
        [result.metadata, resident] if isinstance(resident, dict) else [result.metadata]
    )
    for record in checks:
        for key in ("actual_dtype", "effective_dtype", "precision"):
            if record.get(key) is not None and _dtype(record[key]) != _dtype(
                protocol["dtype"]
            ):
                raise ValueError(f"Observed {key} differs from protocol")
