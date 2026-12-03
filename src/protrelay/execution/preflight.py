"""Find diagnosable shard errors before submission, from declarations alone.

``preflight`` reads the shard document, the adapter declarations, the packaged revision
registry and, when supplied, a binding document. It opens no mount or asset and starts no
process. A validated shard whose settings document is bound to a file that the checking host
holds with the declared digest is the one input file it reads, to list the files that document
names; a host without the file proceeds on the declarations and the ``document_not_inspected``
diagnostic says so, so a workstation can run it without any server-side file. The host that
runs the job verifies files and mounts. Every call ends with one ``not_checked`` diagnostic per
check it did not make.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from .alignment import ERROR, INFO, WARNING, Diagnostic, align
from .protocol import (
    VALIDATED,
    _input_table,
    _is_reference,
    _slots,
    bind_shard,
    check_binding,
    check_source_revision,
    execution_mode,
    input_evidence,
)

# Protocol keys whose comparison with a binding reads files on the host.
ASSET_KEYS = frozenset({"model_assets", "asset_digests", "weight_sha256", "weight_role"})

# Codes that a validated worker refuses and a legacy worker does not.
LEGACY_WARNINGS = frozenset({"field_misplaced", "protocol_spelling"})

NOT_CHECKED = (
    ("input_files", "Existence, readability and digests of the input files"),
    ("mounts", "Mounts, the working directory and the writability of the output directory"),
    ("assets", "Model asset files, sizes and digests, and the deployment receipt"),
    ("checkout", "The source checkout, its HEAD and its cleanliness"),
    ("prepare", "Specification fields the declarations do not name, and native option rules"),
    ("launch", "The executable, container, scheduler and GPU"),
)


def _schema(shard, add):
    from protrelay.tools import TOOLS

    from .worker import members_of

    if not isinstance(shard, dict):
        add("schema", ERROR, "shard", "A shard is a JSON mapping")
        return False
    try:
        members_of(shard)
        execution_mode(shard)
        json.dumps(shard, allow_nan=False)
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        add("schema", ERROR, "shard", f"Invalid shard: {type(error).__name__}: {error}")
        return False
    if shard["tool"] not in TOOLS:
        add("schema", ERROR, "tool", f"Unknown tool {shard['tool']!r}")
        return False
    timeout = shard.get("timeout")
    if timeout is None:
        add("worker_fields", WARNING, "timeout", "The worker needs a finite positive timeout")
    elif (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not (math.isfinite(timeout) and timeout > 0)
    ):
        add("schema", ERROR, "timeout", "Expected a finite positive timeout")
    output = shard.get("output_dir")
    if output is None:
        add("worker_fields", WARNING, "output_dir", "The worker needs an absolute output_dir")
    elif not isinstance(output, str) or not Path(output).is_absolute():
        add("schema", ERROR, "output_dir", "An absolute output directory is required")
    requirements = shard.get("requirements")
    if requirements is None:
        add("worker_fields", WARNING, "requirements", "Registration needs requirements")
    elif (
        not isinstance(requirements, dict)
        or not requirements.get("stageable_sites")
        or type(requirements.get("size")) is not int
        or requirements["size"] < 1
    ):
        add("schema", ERROR, "requirements", "Declare stageable sites and a positive size")
    return True


def _inputs(shard, add):
    """Check the declared slots, roles and digests; return the specifications to compare."""
    entries = [(f"members[{i}]", m["spec"]) for i, m in enumerate(shard["members"])]
    if shard.get("unit_spec") is not None:
        entries = [("unit_spec", shard["unit_spec"])]
    if execution_mode(shard) != VALIDATED:
        try:
            _input_table(shard)
        except ValueError as error:
            add("inputs", ERROR, "inputs", str(error))
        report = input_evidence(shard)
        add("evidence", INFO, "inputs", report["content_verification"])
        for row in report["slots"]:
            if row["state"] == "unbound":
                add(
                    "file_slot",
                    WARNING,
                    f"{row['scope']} {row['field']}",
                    "The slot is not bound to a declared input, so its content is outside "
                    "the task identity",
                )
        return entries
    try:
        _input_table(shard)
        members, unit, evidence = bind_shard(shard)
    except ValueError as error:
        add("file_slot", ERROR, "inputs", str(error))
        return entries
    add("evidence", INFO, "inputs", input_evidence(shard)["content_verification"])
    for row in evidence:
        if row.get("inspection") == "declared_only":
            add(
                "document_not_inspected",
                INFO,
                f"{row['scope']} {row['field']}",
                f"The files named inside document {row['role']!r} are declared only: this host "
                f"did not inspect it ({row['reason']}); the host that runs the job reads it",
            )
    for row in evidence:
        named = row.get("named_not_read")
        if named:
            fields = [n["field"] for n in named]
            shown = ", ".join(fields[:5]) + (", ..." if len(fields) > 5 else "")
            add(
                "path_named_not_read",
                INFO,
                f"{row['scope']} {row['field']}",
                f"Document {row['role']!r} names {len(fields)} path-like string(s) that no "
                f"field of the adapter reads ({shown}); the files they name, if any, are "
                "outside the task identity",
            )
    paths = {item["role"]: str(item["path"]) for item in shard.get("inputs", [])}
    bound = (
        [("unit_spec", unit)]
        if unit is not None
        else [(f"members[{i}]", spec) for i, spec in enumerate(members)]
    )
    for scope, spec in bound:
        for slot in _slots(shard["tool"]):
            for path, value in slot.locate(spec):
                if not (_is_reference(value) and slot.formats):
                    continue
                suffix = Path(paths.get(value["$artifact"], "")).suffix.lower()
                if suffix and suffix not in slot.formats:
                    add(
                        "format",
                        WARNING,
                        f"{scope} {slot.field}",
                        f"Input {value['$artifact']!r} ends in {suffix!r}; the adapter reads "
                        f"{list(slot.formats)!r}",
                    )
    return bound


def _binding(shard, binding, add):
    tool, protocol = shard["tool"], shard["protocol"]
    if binding is None:
        add("binding_absent", INFO, "binding", "No binding supplied; binding checks were skipped")
        return
    stated = ASSET_KEYS & protocol.keys()
    try:
        check_binding(binding, {k: v for k, v in protocol.items() if k not in ASSET_KEYS})
    except ValueError as error:
        add("binding", ERROR, "binding", str(error))
    if stated:
        add(
            "not_checked",
            INFO,
            "assets",
            f"Protocol keys {sorted(stated)} are compared with the host's asset inventory",
        )
    try:
        from protrelay.tools import adapter

        served = getattr(adapter(tool), "ADAPTER_API", None)
    except Exception:  # noqa: BLE001 - an adapter that cannot import leaves the level unchecked
        served = None
    try:
        check_source_revision(tool, binding, served)
    except ValueError as error:
        add("binding", ERROR, "binding", str(error))


def preflight(shard: dict, binding: dict | None = None) -> list[Diagnostic]:
    """Return the diagnostics a shard, and optionally its binding, show before submission.

    The result lists errors the worker would raise, warnings about values that cannot be
    proven or settings that are not applied, and informational entries. It ends with one
    ``not_checked`` entry per check that needs the host.
    """
    found: list[Diagnostic] = []

    def add(code, severity, subject, message):
        found.append(Diagnostic(code, severity, subject, message))

    if _schema(shard, add):
        specs = _inputs(shard, add)
        _binding(shard, binding, add)
        validated = execution_mode(shard) == VALIDATED
        for scope, spec in specs:
            for diagnostic in align(shard["tool"], spec, shard["protocol"], binding):
                severity = diagnostic.severity
                if diagnostic.code in LEGACY_WARNINGS and not validated:
                    # A legacy worker runs the shard: it ignores a misplaced field and compares
                    # a protocol spelling with the prepared one through the dtype normalizer.
                    severity = WARNING
                found.append(
                    Diagnostic(
                        diagnostic.code,
                        severity,
                        f"{scope} {diagnostic.subject}",
                        diagnostic.message,
                    )
                )
    for name, text in NOT_CHECKED:
        add("not_checked", INFO, name, text)
    return found
