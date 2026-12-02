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
