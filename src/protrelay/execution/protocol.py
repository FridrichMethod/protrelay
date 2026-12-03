"""Bind scientific inputs and compare a frozen protocol with native settings."""

import functools
import hashlib
import json
import marshal
import math
import re
from pathlib import Path
from typing import NamedTuple

from protrelay import revisions
from protrelay.contracts import file_digest, identity
from protrelay.contracts.settings import normalize_dtype as _dtype


def _declares(roles, role):
    """Whether ``role`` names one of ``roles``; a list or mapping names none."""
    return isinstance(role, str) and role in roles


def _undeclared_role(role, where, roles):
    """The refusal of an ``$artifact`` reference to a role that no input declares."""
    return ValueError(
        f"Undeclared artifact role {role!r} at {where}; declared roles: {sorted(roles)!r}"
    )


def _check_references(value, roles, where):
    """Every explicit reference in the specification must name a declared input."""
    if isinstance(value, list):
        for index, item in enumerate(value):
            _check_references(item, roles, f"{where}[{index}]")
    elif isinstance(value, dict):
        if "$artifact" in value:
            if not _is_reference(value) or not _declares(roles, value["$artifact"]):
                raise _undeclared_role(value["$artifact"], where, roles)
        else:
            for key, item in value.items():
                _check_references(item, roles, f"{where}.{key}")


VERIFIED = "declared file slots bound to input digests"
# The hard bound on a settings document that is read to list the files it names. A real RFD4
# contract grows about 2 KB per residue (1.4 MB at 700 residues); a document file above the
# bound is refused as ``too_large`` by every entry that holds it.
MAX_DOCUMENT_BYTES = 32 << 20
# Reasons a held, digest-matching document is refused rather than left to the host that runs
# the job: they depend on the bytes alone, not on which host looks.
REFUSED_REASONS = frozenset({"too_large", "unparseable"})


class _Included:
    """The step from an included specification file to the file that its root names."""


# A path part: ``native.entities[0].file.path`` ``INCLUDED`` ``path`` renders as
# ``native.entities[0].file.path>path``.
INCLUDED = _Included()


def _render(path):
    text = ""
    for part in path:
        if part is INCLUDED:
            text += ">"
        elif isinstance(part, int):
            text += f"[{part}]"
        else:
            text += part if not text or text.endswith(">") else f".{part}"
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
    return roles


def _is_reference(value):
    return isinstance(value, dict) and value.keys() == {"$artifact"}


def _slots(tool):
    from protrelay.tools import declaration

    try:
        return declaration(tool).inputs
    except ValueError:
        return ()


def _constant(name):
    raise ValueError(f"the number {name} is not a finite JSON number")


def _finite_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"the number {text} is out of range for a JSON float")
    return value


# marshal writes a float as its eight bytes in little-endian order, so the infinities and the
# NaN that the JSON decoder builds (a NaN with a clear sign bit) are these byte strings in the dump.
_NON_FINITE_BYTES = tuple(b"\x00" * 6 + tail for tail in (b"\xf0\x7f", b"\xf0\xff", b"\xf8\x7f"))


def _holds_non_finite(content):
    """Whether a float of the parsed JSON ``content`` is a NaN or an infinity, at C speed.

    A false answer is exact. A true answer may be wrong (some other value dumps to the same
    eight bytes) or may mean that the content is too deeply nested to dump, so the caller
    confirms it by parsing the text again with the hooks that name the number.
    """
    try:
        dump = marshal.dumps(content)
    except ValueError:
        return True
    return any(pattern in dump for pattern in _NON_FINITE_BYTES)


def _non_finite_floats(value):
    """The NaNs and infinities inside ``value``, in the order of the parsed document."""
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, float):
            if not math.isfinite(item):
                yield item
        elif isinstance(item, dict):
            stack.extend(reversed(list(item.values())))
        elif isinstance(item, list):
            stack.extend(reversed(item))


def _named_refusal(text, content, replaced):
    """Refuse the first non-finite number of ``text`` outside the ``replaced`` top-level keys.

    ``content`` is the parsed text. The text is parsed again with hooks that name each such
    number in the order of the text, and a number is skipped when it belongs to a replaced
    key; the number of such numbers must then agree with the document, which a key that the
    text repeats can upset, and the first one outside the keys is named from the document then.
    """
    named = []

    def constant(name):
        named.append(f"the number {name} is not a finite JSON number")
        return json.loads(name)

    def real(literal):
        value = float(literal)
        if not math.isfinite(value):
            named.append(f"the number {literal} is out of range for a JSON float")
        return value

    json.loads(text, parse_constant=constant, parse_float=real)
    owners = [key for key, value in content.items() for _ in _non_finite_floats(value)]
    if len(owners) == len(named):
        for key, message in zip(owners, named, strict=True):
            if key not in replaced:
                raise ValueError(message)
        return
    for key, value in content.items():
        for number in _non_finite_floats(value) if key not in replaced else ():
            name = "NaN" if math.isnan(number) else ("Infinity" if number > 0 else "-Infinity")
            raise ValueError(f"the number {name} is not a finite JSON number")


def _json_finite(text, replaced=()):
    """``json.loads(text)`` for text that holds no NaN, infinity or float beyond the range.

    The C scanner reads the text without a callback per number, and a refusal is found in the
    result; only a document that may hold one is read again with the hooks that raise the
    ``ValueError`` naming the first such number in the text. The top-level keys ``replaced`` are
    not checked: the tool sets them itself before it writes the document out.
    """
    content = json.loads(text)
    checked = content
    if replaced and isinstance(content, dict):
        checked = {k: v for k, v in content.items() if k not in replaced}
    if not _holds_non_finite(checked):
        return content
    if not replaced or not isinstance(content, dict):
        return json.loads(text, parse_constant=_constant, parse_float=_finite_float)
    _named_refusal(text, content, replaced)
    return content


def _describe(content):
    if isinstance(content, dict):
        return "a mapping"
    return "a list" if isinstance(content, list) else "a scalar or null"


def _load_document(path, parse, finite, shape, replaced=()):
    """``(sha256, content, error)`` of one settings document file; ``error`` is text or "".

    The file is read every time it is asked for, because only its bytes say what it holds: a
    path can carry documents of one size and modification time in turn within a process, as
    staging a file of a release archive preserves the one time the archive gives its files.

    The text is decoded as UTF-8 and parsed as the adapter does (``json.load`` or
    ``yaml.safe_load`` of the text, so a byte-order mark or UTF-16 is no document of the JSON
    rule), refuses a non-finite number when ``finite`` (outside the top-level keys ``replaced``)
    and a root that the adapter takes no document with (``shape``: a mapping, or a mapping or a
    list).
    """
    import yaml

    data = Path(path).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    rule = parse or ("json" if Path(path).suffix.lower() == ".json" else "yaml")
    try:
        text = data.decode("utf-8")
        if rule == "boltzgen_yaml":
            from protrelay.tools.design.boltzgen._yaml import load_yaml

            content = load_yaml(text)
        elif rule != "json":
            content = yaml.safe_load(text)
        elif finite:
            content = _json_finite(text, replaced)
        else:
            content = json.loads(text)
    except RecursionError:
        return digest, None, "nesting too deep"
    except (ValueError, yaml.YAMLError) as error:
        return digest, None, (str(error).splitlines() or [type(error).__name__])[0]
    if not isinstance(content, (dict, list) if shape == "container" else dict):
        taken = "a mapping or a list" if shape == "container" else "a mapping"
        return digest, None, f"the document is {_describe(content)}, not {taken}"
    return digest, content, ""


def _real(text):
    try:
        return str(Path(text).expanduser().resolve())
    except (OSError, RuntimeError, ValueError):
        return text


class _Declared:
    """The declared input files of a shard, found by the text of a locator or by real path.

    Only an absolute path has a real path: a relative one would resolve against the working
    directory of the process that asks, and the answer must not depend on it.
    """

    def __init__(self, files, digests=None):
        self.files, self.digests = dict(files), dict(digests or {})
        self.text, self.real = {}, {}
        for role, path in files.items():
            self.text.setdefault(path, []).append(role)
            if path.startswith("/"):
                self.real.setdefault(_real(path), []).append(role)

    def owners(self, value):
        if value in self.text:
            return self.text[value]
        return self.real.get(_real(value), []) if value.startswith("/") else []

    def digest(self, role):
        """The sha256 of the declared input ``role``: its declared digest, else the file's own.

        The worker holds the staged files and no declared digests (it has verified every input
        before it checks a specification); None when the file cannot be read.
        """
        if role not in self.digests:
            try:
                self.digests[role] = file_digest(Path(self.files[role]))
            except OSError:
                return None
        return self.digests[role]


class _Named(NamedTuple):
    """One native file read from a bound document, possibly through an included YAML."""

    path: tuple
    kind: str
    role: str
    via: str | None = None
    inspection: str | None = None


def _followed(slot, file, located):
    """Whether the file ``file`` bound at ``slot`` (located at ``located``) is a specification.

    The tool reads a file again by its suffix, and every element of a list of files whatever its
    suffix when the slot's ``Include.elements`` says so.
    """
    include = slot.include
    if include is None:
        return False
    return (include.elements and slot.is_element(located)) or (
        Path(file).suffix in include.suffixes
    )


def _inspect_included(slot, role, declared, show, *, strict, element=False):
    """Inspect one included YAML using the native parser's root-relative path rules."""
    file = declared.files[role]
    content, reason, detail = _read_document(file, declared.digests.get(role), "boltzgen_yaml")
    if reason and (strict or reason in REFUSED_REASONS):
        raise ValueError(
            f"Document {role!r} at {show(())} cannot be inspected: {reason}"
            + (f" ({detail})" if detail else "")
            + (
                "; the tool opens every element of a list as a YAML specification"
                if element
                else ""
            )
        )
    if reason:
        return reason, []
    if not isinstance(content.get("path"), str) or not content["path"]:
        raise ValueError(f"Included specification {role!r} at {show(())} requires a path string")
    named = _named_files(
        content,
        declared,
        [slot.included()],
        lambda sub: show((INCLUDED, *sub)),
        str(file),
        strict=strict,
        follow=False,
        relative=True,
    )
    return "", [row._replace(path=(INCLUDED, *row.path), via=role) for row in named]


def _named_files(
    content,
    declared,
    nested,
    show,
    document,
    *,
    strict=False,
    follow=True,
    relative=False,
    tool=None,
):
    """Bind the file fields the native parser actually reads, including included YAML."""
    found = {}

    def absolute(path, value):
        if not value.startswith("/"):
            raise ValueError(
                f"{show(path)} names {value!r} inside the document file {document!r}: an "
                "adapter resolves a relative or ~ path against the process that reads it, "
                "which no host can check in advance; name the declared input by its "
                "absolute path"
            )

    def owner(path, value):
        if relative and not Path(value).is_absolute():
            value = str(Path(document).parent / value)
        absolute(path, value)
        owners = declared.owners(value)
        if len(owners) > 1:
            raise ValueError(
                f"Locator {value!r} named at {show(path)} is ambiguous across roles "
                f"{sorted(owners)}"
            )
        if not owners:
            raise ValueError(
                f"Unbound scientific file input {show(path)}: {value!r} is named inside the "
                f"document file {document!r} but is not a declared input locator; declare "
                "it as an input"
            )
        return owners[0]

    inspected = {}
    for slot in nested:
        for path, value in slot.locate(content, once=True):
            if isinstance(value, str):
                role = owner(path, value)
                found[path] = (slot.kind, role)
                if follow and _followed(slot, declared.files[role], path):
                    inspected[path] = _inspect_included(
                        slot,
                        role,
                        declared,
                        lambda sub, path=path: show((*path, *sub)),
                        strict=strict,
                        element=slot.is_element(path),
                    )
            elif _is_artifact(value) and (
                (tool == "rfd4" and slot.field == "*.input")
                or (tool == "bindcraft2" and slot.field == "targets[].target_path")
            ):
                absolute(path, value["path"])
                named = owner(path, value["path"])
                if declared.digest(named) != value["sha256"]:
                    raise ValueError(
                        f"{show(path)} states sha256 {value['sha256']} for {value['path']!r} "
                        f"inside the document file {document!r}, but the declared input "
                        f"{named!r} that the path names has sha256 {declared.digest(named)}: "
                        "state the digest of the declared file"
                    )
                found[path] = (slot.kind, named)
            else:
                raise ValueError(
                    f"{show(path)} must be a file path string or a {{role, path, sha256}} "
                    f"mapping inside the document file {document!r}, not {value!r}"
                )

    named = []
    for path, (kind, role) in found.items():
        if path not in inspected:
            named.append(_Named(path, kind, role))
            continue
        inspection, inner = inspected[path]
        named.append(_Named(path, kind, role, inspection=inspection))
        named.extend(row._replace(path=(*path, *row.path)) for row in inner)
    return named


def _is_artifact(value):
    """Whether ``value`` is the ``{role, path, sha256}`` mapping that ``Artifact`` verifies."""
    return (
        isinstance(value, dict)
        and value.keys() == {"role", "path", "sha256"}
        and all(isinstance(v, str) for v in value.values())
        and re.fullmatch("[a-f0-9]{64}", value["sha256"]) is not None
    )


def _read_document(path, digest=None, parse=None, *, finite=False, shape="mapping", replaced=()):
    """``(content, reason, detail)`` of a settings document file.

    ``parse``, ``finite``, ``shape`` and ``replaced`` are the rules of the adapter that reads the
    file (``FileSlot.parse``, ``finite``, ``shape`` and ``replaced``). The reason
    is set when the document is not read: the host does not hold the file (``absent``), holds
    it with other bytes than the declared digest (``digest_differs``), the file exceeds
    ``MAX_DOCUMENT_BYTES`` (``too_large``) or its bytes are no document of that rule
    (``unparseable``, with the parser's ``detail``).
    """
    path = Path(path)
    try:
        stat = path.stat()
        if not path.is_file():
            return None, "absent", ""
        if stat.st_size > MAX_DOCUMENT_BYTES:
            return None, "too_large", ""
        found, content, error = _load_document(str(path.resolve()), parse, finite, shape, replaced)
    except (OSError, ValueError):
        return None, "absent", ""
    if digest is not None and found != digest:
        return None, "digest_differs", ""
    if error:
        return None, "unparseable", error
    return content, "", ""


def _document_files(tool, slot, base, scope, role, path, digest, declared, *, strict=False):
    """Inspect a bound settings file and return the nested inputs the native tool reads."""
    where = f"{scope} {_render(base)}"
    if slot.kind != "document":
        reason, rows = _inspect_included(
            slot,
            role,
            declared,
            lambda sub: f"{scope} {_render((*base, *sub))}",
            strict=strict,
            element=slot.is_element(base),
        )
        return rows, reason
    content, reason, detail = _read_document(
        path, digest, slot.parse, finite=slot.finite, shape=slot.shape, replaced=slot.replaced
    )
    if reason and (strict or reason in REFUSED_REASONS):
        raise ValueError(
            f"Document {role!r} at {where} cannot be inspected: {reason}"
            + (f" ({detail})" if detail else "")
        )
    if reason:
        return [], reason
    nested = [s for found in _slots(tool) if (s := found.within(slot.field)) is not None]
    slot.validate_document(content, where)
    named = _named_files(
        content,
        declared,
        nested,
        lambda sub: f"{scope} {_render((*base, *sub))}",
        str(path),
        strict=strict,
        relative=slot.parse == "boltzgen_yaml",
        tool=tool,
    )
    return named, ""


def _named_row(scope, base, document, roles, item):
    """The evidence row of a file that the document ``document`` at ``base`` names."""
    row = {
        "scope": scope,
        "field": _render((*base, *item.path)),
        "kind": item.kind,
        "state": "bound",
        "role": item.role,
        "sha256": roles.get(item.role),
        "document": item.via or document,
    }
    if item.inspection is not None:
        reason = item.inspection
        row["inspection"] = "declared_only" if reason else "inspected"
        if reason:
            row["reason"] = reason
    return row


def _inspect_spec(tool, spec, declared, scope, *, strict):
    """Inspect declared slots and followed documents without rewriting scientific values."""
    evidence = []
    for slot in _slots(tool):
        found = slot.locate(spec)
        if not slot.optional and not found:
            raise ValueError(f"Missing declared file input {slot.field} of {scope}")
        for path, value in found:
            field = _render(path)
            row = {"scope": scope, "field": field, "kind": slot.kind}
            if _is_reference(value):
                role = value["$artifact"]
                if not _declares(declared.files, role):
                    raise _undeclared_role(role, f"{scope} {field}", declared.files)
                row.update(state="bound", role=role, sha256=declared.digests.get(role))
                evidence.append(row)
                if slot.kind == "document" or _followed(slot, declared.files[role], path):
                    named, reason = _document_files(
                        tool,
                        slot,
                        path,
                        scope,
                        role,
                        declared.files[role],
                        declared.digests.get(role),
                        declared,
                        strict=strict,
                    )
                    row["inspection"] = "declared_only" if reason else "inspected"
                    if reason:
                        row["reason"] = reason
                    evidence.extend(
                        _named_row(scope, path, role, declared.digests, item) for item in named
                    )
            elif slot.inline and isinstance(value, (dict, list)):
                slot.validate_document(value, f"{scope} {field}")
                evidence.append({**row, "state": "inline"})
            else:
                raise ValueError(
                    f"Unbound scientific file input {scope} {field}: supply {{'$artifact': role}}"
                )
    _check_references(spec, declared.files, scope)
    return evidence


# These standalone prepare arguments are local deployment locators. In a shard
# their native equivalents come from the selected site's binding.
_DIRECT_LOCATORS = {
    "rfd4": {"model_snapshot"},
    "ligandmpnn": {"source_dir", "checkpoint"},
    "esm3dg": {"weights", "cache"},
    "saprotdg": {"weights", "cache", "foldseek"},
}


def _portable_spec(tool, spec, scope):
    for key in sorted(_DIRECT_LOCATORS.get(tool, set()).intersection(spec)):
        raise ValueError(f"{scope}.{key} must be provided by the runtime binding")
    runtime = spec.get("runtime", {})
    if runtime:
        from protrelay.tools import declaration

        declared = declaration(tool)
        selectors = {
            path.removeprefix("runtime.")
            for field in (*declared.model, *declared.settings)
            for path in field.spec
            if path.startswith("runtime.")
        }
        for key in sorted(runtime.keys() - selectors):
            raise ValueError(f"{scope}.runtime.{key} must be provided by the runtime binding")


def bind_shard(shard, *, strict=False):
    """Inspect every specification once against the digest-bearing inputs on this host."""
    roles = _input_table(shard)
    declared = _Declared({i["role"]: str(i["path"]) for i in shard.get("inputs", [])}, roles)
    if "unit_spec" in shard:
        entries = [("unit_spec", shard["unit_spec"])]
    else:
        entries = [(f"members[{i}].spec", row["spec"]) for i, row in enumerate(shard["members"])]
    evidence = []
    for scope, spec in entries:
        _portable_spec(shard["tool"], spec, scope)
        evidence.extend(_inspect_spec(shard["tool"], spec, declared, scope, strict=strict))
    return entries, evidence


def shard_identity(shard):
    """Hash the validated role references, scientific settings and ordered members."""
    return identity(
        {
            "tool": shard["tool"],
            "protocol": shard["protocol"],
            "members": shard["members"],
            "unit": shard.get("unit_spec"),
            "inputs": sorted((i["role"], i["sha256"]) for i in shard.get("inputs", [])),
        }
    )


def check_bound_spec(tool, spec, roles):
    """Inspect a specification on the host that holds its staged files."""
    _inspect_spec(tool, spec, _Declared(roles), "specification", strict=True)


def recorded_policy(result=None):
    """The source policy report a validated worker recorded for a member result.

    ``{"state": "recorded", "report": {...}}`` maps each capability to ``verified``,
    ``declared``, ``unverifiable`` or ``not declared``. Without a result the state is
    ``unavailable`` with reason ``not_run``; a recovered member or a failure before launch is ``unavailable`` with reason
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
    """Return the inspected slots and the source policy recorded at execution."""
    from .worker import members_of

    members_of(shard)
    _, evidence = bind_shard(shard)
    return {
        "content_verification": VERIFIED,
        "slots": evidence,
        "paths_named_inside_bound_documents_not_covered": [
            {"scope": row["scope"], "field": row["field"], "reason": row["reason"]}
            for row in evidence
            if row.get("inspection") == "declared_only"
        ],
        "policy": recorded_policy(result),
    }


@functools.cache
def _model_aliases():
    """``{spelling: canonical}`` over every model name the adapter declarations group."""
    from protrelay.tools import TOOLS, declaration

    canonical = {}
    for label in sorted(TOOLS):
        for field in declaration(label).model:
            if field.kind != "name":
                continue
            for group in field.equivalents:
                for spelling in group:
                    if canonical.setdefault(spelling, group[0]) != group[0]:
                        raise ValueError(f"Model name {spelling!r} belongs to two alias groups")
    return canonical


def canonical_model(name, groups=()):
    """The one spelling of a model name that every declared alias of it maps to.

    ``groups`` are further alias groups, tried first; the first spelling of a group is its
    canonical name. A name that no declaration groups, and anything that is not a string,
    is returned as it is. Preflight, the worker's checks, ``check_binding`` and
    ``settings_report`` all compare model names through this function.
    """
    if not isinstance(name, str):
        return name
    for group in groups:
        if name in group:
            return group[0]
    return _model_aliases().get(name, name)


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
                raise ValueError(f"Model asset receipt conflicts with source {declared}")
        inventory = model.get("assets")
        if not isinstance(inventory, dict):
            raise ValueError("Missing model asset inventory in receipt")
    elif not pinned:
        raise ValueError("Model assets require registered role digests or a pinned receipt")
    if not paths or any(
        table is not None and (not isinstance(table, dict) or table.keys() != paths.keys())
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
            raise ValueError(f"Invalid or conflicting registered size or digest for {role}")
        if deployed and file_digest(path) != digest:
            raise ValueError(f"Model asset digest conflicts for {role}")
        normalized[role] = {"size": size, "sha256": digest}
    return normalized


def model_asset_fingerprint(binding: dict) -> str:
    """Hash the canonical role, size and SHA256 inventory across host bindings."""
    return identity(_model_inventory(binding))


def _same_model(key, left, right):
    """Whether two stated model names (``key == "name"``) or revisions name one model."""
    if key == "name":
        return canonical_model(left) == canonical_model(right)
    return left == right


def check_binding(binding, protocol, *, tool=None, deployed=False):
    if protocol.get("binding_state") == "unbound":
        raise ValueError("Cannot execute an unbound planning protocol")
    source = binding.get("source", {})
    requested = protocol.get("model")
    if isinstance(requested, dict):
        for key, actual in (("name", "model_name"), ("source_sha", "revision")):
            resolved = source.get(
                actual,
                binding.get("native", {}).get("model_name" if key == "name" else "source_sha"),
            )
            if key == "name" and resolved is None and tool == "opendde":
                # Adapter alignment compares the revision default at preflight and prepare.
                continue
            if key in requested and not _same_model(key, requested[key], resolved):
                raise ValueError(f"Binding conflicts with protocol model {key}")
    elif (
        requested
        and source.get("model_name")
        and not _same_model("name", requested, source["model_name"])
    ):
        raise ValueError("Binding conflicts with protocol model name")
    if {"model_assets", "asset_digests", "weight_sha256"} & protocol.keys():
        inventory = _model_inventory(binding, deployed=deployed)
        if "model_assets" in protocol and identity(inventory) != protocol["model_assets"]:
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
    if named is not None and selected is not None and not _same_model("name", named, selected):
        raise ValueError(
            f"{tool} binding native.model_name {selected!r} differs from source.model_name "
            f"{named!r}"
        )
    registry = revisions.lock(tool)
    if registry is None or not source.get("checkout") or bound is None:
        return None
    revision = registry.select(bound)
    return revision if served is None else revision.require_api(served)


def bound_native(tool, binding):
    """Resolve the native options passed to the adapter from the installation binding."""
    native = dict(binding.get("native", {}))
    if tool == "opendde":
        check_source_revision(tool, binding)
        source = binding.get("source", {})
        for key, source_key in (("source_sha", "revision"), ("model_name", "model_name")):
            if source_key in source:
                native.setdefault(key, source[source_key])
    return native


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
        if native.get("name") and not _same_model("name", model, native["name"]):
            raise ValueError("Prepared native model differs from protocol")


def check_observed(result, run, protocol):
    resident = run.provenance.get("resident", {})
    checks = [result.metadata, resident] if isinstance(resident, dict) else [result.metadata]
    if "dtype" not in protocol:
        return
    for record in checks:
        for key in ("actual_dtype", "effective_dtype", "precision"):
            if record.get(key) is not None and _dtype(record[key]) != _dtype(protocol["dtype"]):
                raise ValueError(f"Observed {key} differs from protocol")
