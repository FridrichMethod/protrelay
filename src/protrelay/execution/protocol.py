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


def _declares(roles, role):
    """Whether ``role`` names one of ``roles``; a list or mapping names none."""
    return isinstance(role, str) and role in roles


def _undeclared_role(role, where, roles):
    """The refusal of an ``$artifact`` reference to a role that no input declares."""
    return ValueError(
        f"Undeclared artifact role {role!r} at {where}; declared roles: {sorted(roles)!r}"
    )


def portable(value, locators, roles, where=None):
    """Map declared locators to references; ``where`` names ``value`` in a refusal.

    Without ``where``, a list is the shard's ``members`` and a mapping is its ``unit_spec``.
    """
    if where is None:
        where = "members" if isinstance(value, list) else "unit_spec"
    if isinstance(value, list):
        return [portable(v, locators, roles, f"{where}[{i}]") for i, v in enumerate(value)]
    if isinstance(value, dict):
        if value.keys() == {"$artifact"}:
            if not _declares(roles, value["$artifact"]):
                raise _undeclared_role(value["$artifact"], where, roles)
            return value
        return {k: portable(v, locators, roles, f"{where}.{k}") for k, v in value.items()}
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
# The hard bound on a settings document that is read to list the files it names. A real RFD4
# contract grows about 2 KB per residue (1.4 MB at 700 residues); a document file above the
# bound is refused as ``too_large`` by every entry that holds it.
MAX_DOCUMENT_BYTES = 32 << 20
# Reasons a held, digest-matching document is refused rather than left to the host that runs
# the job: they depend on the bytes alone, not on which host looks.
REFUSED_REASONS = frozenset({"too_large", "unparseable"})


def execution_mode(shard):
    """Return the shard's execution mode: ``legacy`` unless ``execution_mode`` says otherwise."""
    mode = shard.get("execution_mode", LEGACY)
    if mode not in (LEGACY, VALIDATED):
        raise ValueError(f"Unknown execution mode {mode!r}")
    return mode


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
    if "." not in text:
        return False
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


def _check_document(slot, content, base, scope=""):
    """Refuse a document whose own fields the tool cannot take; return the paths it reads as names.

    ``slot.names`` are the fields whose value the tool turns into the path of a file of its own
    installation (a preset as ``<tier>/<name>.json``, a checkpoint as ``<name>.npz``). A name with
    a path separator makes the tool read the file it spells, which no declared input binds, so
    only a bare name is a name; a ``slot.directories`` field is also joined as a directory, where
    the bare ``..`` is the parent of that directory and is refused too (a lone ``.`` stays inside
    it). ``slot.mappings`` are the fields that the tool takes as a mapping whenever they are
    present. ``base`` is the place of the document in ``scope``, for the message.
    """
    lead = f"{scope} " if scope else ""
    for path, value in slot.unmapped(content):
        where = _render((*base, *path))
        raise ValueError(
            f"{lead}{where} is {_clip(repr(value), 60)}, not a mapping: the tool reads it as a "
            "mapping of parameters and raises a TypeError when it builds its settings; omit the "
            "key or give a mapping"
        )
    named = slot.named(content)
    parents = frozenset(slot.parents(content)) if any(n == ".." for _, n in named) else ()
    for path, name in named:
        if "/" in name or "\\" in name:
            where = _render((*base, *path))
            raise ValueError(
                f"{lead}{where} names {name!r}, a path: the tool builds the path of a file of "
                "its own installation from this field, so a path would make it read the file it "
                "spells, which no declared input binds; give the bare name of a file the tool "
                "ships (no '/' or '\\')"
            )
        if path in parents:
            where = _render((*base, *path))
            raise ValueError(
                f"{lead}{where} names '..', the parent directory: the tool joins this field as a "
                "directory of a path of its own installation, so '..' would make it read a file "
                "outside that directory, which no declared input binds; give the bare name of a "
                "file the tool ships"
            )
    return frozenset(path for path, _ in named)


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
        if rule != "json":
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
    """One file a settings document names through a read field.

    ``role`` is the declared input that carries it, or None for an ``{role, path, sha256}``
    mapping whose path no input declares (``digest`` is the one the document states). ``via``
    is the role of the included specification that names the file, ``inspection`` the
    ``(reason, unread)`` of reading a file that is itself an included specification.
    """

    path: tuple
    kind: str
    role: str | None
    digest: str | None
    via: str | None = None
    inspection: tuple | None = None


def _followed(slot, file, located):
    """Whether the file ``file`` bound at ``slot`` (located at ``located``) is a specification.

    The tool reads a file again by its suffix, and every element of a list of files whatever its
    suffix when the slot's ``Include.elements`` says so.
    """
    include = slot.include
    if include is None:
        return False
    return (include.elements and slot.is_element(located)) or (
        Path(file).suffix.lower() in include.suffixes
    )


def _inspect_included(slot, role, declared, show, *, strict, element=False):
    """Read the included specification ``role`` of ``slot`` and list the file its root names.

    Returns ``((reason, unread), rows)``: ``reason`` is empty when the file was read (else see
    ``_read_document``), ``unread`` the strings of its content that nothing reads, and ``rows``
    the ``_Named`` file it names. All paths are relative to the specification file, behind
    ``INCLUDED``; ``show`` renders a path relative to the file's slot value in a message.
    The tool follows an inclusion once, so the file it names is not read again. ``element`` marks
    an element of a list, which the tool opens as a YAML specification whatever its suffix.
    """
    file = declared.files[role]
    content, reason, detail = _read_document(file, declared.digests.get(role), "yaml")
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
        return (reason, []), []
    named, unread = _named_files(
        content,
        declared,
        [slot.included()],
        lambda sub: show((INCLUDED, *sub)),
        str(file),
        strict=strict,
        follow=False,
    )
    return (
        ("", [((INCLUDED, *sub), text) for sub, text in unread]),
        [row._replace(path=(INCLUDED, *row.path), via=role) for row in named],
    )


# The types of a parsed document that hold no string and no list or mapping.
_NAMELESS = frozenset((int, float, bool, type(None)))


_NESTED = frozenset((list, dict))


def _holds_no_string(node, kind, levels=2):
    """Whether the list or mapping ``node`` holds no string and no reference, ``levels`` deep.

    Numbers, booleans and nulls hold none. A list or mapping inside ``node`` is looked into while
    ``levels`` allow it, and counts as holding one when it is not looked into.
    """
    if kind is dict and len(node) == 1 and "$artifact" in node:
        return False
    items = node if kind is list else node.values()
    types = set(map(type, items))
    if types <= _NAMELESS:
        return True
    if levels < 2 or not types <= _NAMELESS | _NESTED:
        return False
    return all(
        _holds_no_string(item, type(item), levels - 1) for item in items if type(item) in _NESTED
    )


def _unread_strings(content, declared, skip):
    """``(path, text)`` for each string of ``content`` that names a file or a declared input.

    ``skip`` holds the paths that a slot reads: neither they nor what lies below them is
    listed. The walk is iterative, so the depth of a document is no limit, and visits each list
    and mapping once: YAML aliases share one object among many places, and a walk of every place
    takes time exponential in the depth of the aliases. A string in a shared node is listed at
    the first place that reaches it, in document order. A value that holds no string, such as a
    list of numbers, is passed by without a path being built for it.
    """
    leading = {path[:i] for path in skip for i in range(len(path))}
    owners = declared.owners
    unread, seen, pending = [], set(), []

    def expand(value, path):
        guarded = path in leading
        if type(value) is list:
            items = enumerate(value)
        elif len(value) == 1 and "$artifact" in value:
            unread.append((path, f"$artifact reference {value['$artifact']!r}"))
            return
        else:
            items = value.items()
        children, siblings = [], set()
        for key, item in items:
            kind = type(item)
            if guarded and (*path, key) in skip:
                continue
            if kind is str:
                if not (owners(item) or _looks_like_path(item)):
                    continue
            elif kind is list or kind is dict:
                # A node that was walked, or that an earlier sibling holds, comes first there.
                ident = id(item)
                if ident in seen or ident in siblings:
                    continue
                if _holds_no_string(item, kind):
                    seen.add(ident)
                    continue
                siblings.add(ident)
            else:
                continue
            children.append((item, (*path, key)))
        children.reverse()
        pending.extend(children)

    if type(content) in (list, dict):
        seen.add(id(content))
        expand(content, ())
    while pending:
        value, path = pending.pop()
        if type(value) is str:
            unread.append((path, value))
        elif id(value) not in seen:
            seen.add(id(value))
            expand(value, path)
    return unread


def _named_files(
    content, declared, nested, show, document, *, strict=False, follow=True, names=frozenset()
):
    """The files a settings document reads, and the strings it names that nothing reads.

    Returns ``(named, unread)``. ``named`` lists a ``_Named`` for every value that the
    adapter's nested file slots select: a path string must equal a declared input
    (``digest`` is None), an ``{role, path, sha256}`` mapping states the digest of its file, which
    is ``digest``, and names ``role`` when its path is a declared input (else ``role`` is None; a
    stated digest that differs from the declared one is refused), and any other value is refused.
    A file of a slot that includes a specification (``FileSlot.include``) is read when ``follow``
    and the file it names comes next in ``named``. ``unread`` lists ``(path, text)`` for every
    other string that has the form of a file path or equals a declared input. The adapter does
    not read those fields, so they are evidence of what the document says, never a refusal.
    ``show`` renders a path inside the document for an error message; ``strict`` refuses an
    included specification that this host cannot read. A path in ``names`` is a field the tool
    reads as a name (``FileSlot.names``), so it is not listed.
    """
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
                found[path] = (slot.kind, role, None)
                if follow and _followed(slot, declared.files[role], path):
                    inspected[path] = _inspect_included(
                        slot,
                        role,
                        declared,
                        lambda sub, path=path: show((*path, *sub)),
                        strict=strict,
                        element=slot.is_element(path),
                    )
            elif _is_artifact(value):
                absolute(path, value["path"])
                named = owner(path, value["path"]) if declared.owners(value["path"]) else None
                if named is not None and declared.digest(named) not in (None, value["sha256"]):
                    raise ValueError(
                        f"{show(path)} states sha256 {value['sha256']} for {value['path']!r} "
                        f"inside the document file {document!r}, but the declared input "
                        f"{named!r} that the path names has sha256 {declared.digest(named)}: "
                        "state the digest of the declared file"
                    )
                found[path] = (slot.kind, named, value["sha256"])
            else:
                raise ValueError(
                    f"{show(path)} must be a file path string or a {{role, path, sha256}} "
                    f"mapping inside the document file {document!r}, not {value!r}"
                )

    unread = _unread_strings(content, declared, found.keys() | names)
    named = []
    for path, (kind, role, stated) in found.items():
        if path not in inspected:
            named.append(_Named(path, kind, role, stated))
            continue
        inspection, inner = inspected[path]
        named.append(_Named(path, kind, role, stated, None, inspection))
        named.extend(row._replace(path=(*path, *row.path)) for row in inner)
    return named, unread


def _clip(text, limit=200):
    """``text`` shortened for evidence."""
    return text if len(text) <= limit else text[: limit - 3] + "..."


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
    """The files the settings document ``path`` (slot value at ``base`` of ``scope``) names.

    A file of a slot that includes a specification (``FileSlot.include``) is read the same way,
    and the one file it names is listed behind ``INCLUDED``.

    Returns ``(rows, unread, reason)``: the ``_Named`` files and the strings that
    no field reads (see ``_named_files``), or nothing and the reason
    this host did not read the document (see ``_read_document``). A strict call raises
    ``ValueError`` for any such reason. A call that is not strict leaves a document that this
    host cannot hold (``absent``, ``digest_differs``) to the host that runs the job, and
    raises for ``too_large`` and ``unparseable``, which the held bytes decide for every host.
    A file named there that no declared input carries raises ``ValueError`` in either mode.
    """
    where = f"{scope} {_render(base)}"
    if slot.kind != "document":
        (reason, unread), rows = _inspect_included(
            slot,
            role,
            declared,
            lambda sub: f"{scope} {_render((*base, *sub))}",
            strict=strict,
            element=slot.is_element(base),
        )
        return rows, unread, reason
    content, reason, detail = _read_document(
        path, digest, slot.parse, finite=slot.finite, shape=slot.shape, replaced=slot.replaced
    )
    if reason and (strict or reason in REFUSED_REASONS):
        raise ValueError(
            f"Document {role!r} at {where} cannot be inspected: {reason}"
            + (f" ({detail})" if detail else "")
        )
    if reason:
        return [], [], reason
    nested = [s for found in _slots(tool) if (s := found.within(slot.field)) is not None]
    named, unread = _named_files(
        content,
        declared,
        nested,
        lambda sub: f"{scope} {_render((*base, *sub))}",
        str(path),
        strict=strict,
        names=_check_document(slot, content, base, scope),
    )
    return named, unread, ""


def _unread_fields(base, unread):
    return [{"field": _render((*base, *sub)), "named": _clip(text)} for sub, text in unread]


def _named_row(scope, base, document, roles, item):
    """The evidence row of a file that the document ``document`` at ``base`` names."""
    row = {
        "scope": scope,
        "field": _render((*base, *item.path)),
        "kind": item.kind,
        **(
            {"state": "bound", "role": item.role, "sha256": roles[item.role]}
            if item.role
            else {"state": "verified_by_document", "sha256": item.digest}
        ),
        "document": item.via or document,
    }
    if item.inspection is not None:
        reason, unread = item.inspection
        row["inspection"] = "declared_only" if reason else "inspected"
        if reason:
            row["reason"] = reason
        if unread:
            row["named_not_read"] = _unread_fields((*base, *item.path), unread)
    return row


def _bind_spec(tool, spec, table, scope, evidence, files=None):
    """Replace every declared file locator of ``spec`` with an ``$artifact`` reference."""
    roles, by_path = table
    for slot in _slots(tool):
        if not slot.optional and not slot.locate(spec):
            raise ValueError(f"Missing declared file input {slot.field} of {scope}")

        def bind(path, value, slot=slot):
            where = f"{scope} {_render(path)}"
            if _is_reference(value):
                role = value["$artifact"]
                if not _declares(roles, role):
                    raise _undeclared_role(role, where, roles)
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
                _check_document(slot, value, path, scope)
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
            row = {
                "scope": scope,
                "field": _render(path),
                "kind": slot.kind,
                "state": "bound",
                "role": role,
                "sha256": roles[role],
            }
            evidence.append(row)
            if files is not None and (
                slot.kind == "document" or _followed(slot, files[role]["path"], path)
            ):
                named, unread, reason = _document_files(
                    tool,
                    slot,
                    path,
                    scope,
                    role,
                    files[role]["path"],
                    roles[role],
                    _Declared({r: str(f["path"]) for r, f in files.items()}, roles),
                )
                row["inspection"] = "declared_only" if reason else "inspected"
                if reason:
                    row["reason"] = reason
                evidence.extend(_named_row(scope, path, role, roles, item) for item in named)
                if unread:
                    row["named_not_read"] = _unread_fields(path, unread)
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
    files = {item["role"]: item for item in shard.get("inputs", [])}
    ambiguous = {p for p, owners in by_path.items() if len(owners) > 1}
    locators = {p: owners[0] for p, owners in by_path.items() if p not in ambiguous}
    evidence = []

    def canonical(spec, scope):
        bound = _bind_spec(shard["tool"], spec, table, scope, evidence, files)
        _reject_ambiguous(bound, ambiguous)
        where = scope if scope == "unit_spec" else f"{scope}.spec"
        return portable(bound, locators, list(roles), where)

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
    """Require every declared file slot of a validated specification to be bound.

    ``roles`` maps each staged input role to its file. A settings document bound to a file
    is read, and every file it names must be one of those inputs.
    """
    declared = None
    for slot in _slots(tool):
        found = slot.locate(spec)
        if not slot.optional and not found:
            raise ValueError(f"Missing declared file input {slot.field}")
        for path, value in found:
            if _is_reference(value):
                role = value["$artifact"]
                if not _declares(roles, role):
                    raise _undeclared_role(role, f"specification {_render(path)}", roles)
                if slot.kind == "document" or _followed(slot, roles[role], path):
                    declared = declared or _Declared({r: str(p) for r, p in roles.items()})
                    _document_files(
                        tool,
                        slot,
                        path,
                        "specification",
                        role,
                        roles[role],
                        None,
                        declared,
                        strict=True,
                    )
            elif slot.inline and isinstance(value, (dict, list)):
                _check_document(slot, value, path)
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
                    if _is_reference(value) and _declares(roles, value["$artifact"]):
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
    # The digest of a bound document covers its bytes, not the files those bytes name: a host
    # that did not inspect it lists it, and every path-like string that no adapter field reads
    # is listed with the reason ``named_not_read``.
    uncovered = []
    for row in evidence:
        if row["state"] != "bound" or (row["kind"] != "document" and "inspection" not in row):
            continue
        if row.get("inspection") != "inspected":
            uncovered.append(
                {
                    "scope": row["scope"],
                    "field": row["field"],
                    **({"reason": row["reason"]} if "reason" in row else {}),
                }
            )
        uncovered += [
            {
                "scope": row["scope"],
                "field": named["field"],
                "reason": "named_not_read",
                "named": named["named"],
            }
            for named in row.get("named_not_read", [])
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


def _same_model(key, left, right):
    """Whether two stated model names (``key == "name"``) or revisions name one model."""
    if key == "name":
        return canonical_model(left) == canonical_model(right)
    return left == right


def check_binding(binding, protocol, *, deployed=False):
    if protocol.get("binding_state") == "unbound":
        raise ValueError("Cannot execute an unbound planning protocol")
    source = binding.get("source", {})
    requested = protocol.get("model")
    if isinstance(requested, dict):
        for key, actual in (("name", "model_name"), ("source_sha", "revision")):
            if key in requested and not _same_model(key, requested[key], source.get(actual)):
                raise ValueError(f"Binding conflicts with protocol model {key}")
    elif (
        requested
        and source.get("model_name")
        and not _same_model("name", requested, source["model_name"])
    ):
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
    checks = (
        [result.metadata, resident] if isinstance(resident, dict) else [result.metadata]
    )
    for record in checks:
        for key in ("actual_dtype", "effective_dtype", "precision"):
            if record.get(key) is not None and _dtype(record[key]) != _dtype(
                protocol["dtype"]
            ):
                raise ValueError(f"Observed {key} differs from protocol")
