# Reading archived results

Use `protrelay.archive` to verify data against an existing record. The caller
supplies the physical root, member name and expected identity. Resolve historical
names through the consuming project's placement table before calling the reader.
An archive member uses a canonical relative path. The reader rejects symlinks
in the physical path. An existing worker can continue to use
`protrelay.contracts.Artifact.verify()` to verify the path recorded by the worker.

## Files and ranges

`ByteIdentity(size, sha256)` binds a nonnegative byte count and a lowercase
64-character SHA-256 digest. Construct it from the recorded values.

```python
from protrelay.archive import ByteIdentity, read_range, verify_file, verify_gzip

identity = ByteIdentity(row["size_bytes"], row["sha256"])
path = verify_file(root, row["path"], identity)
verify_gzip(
    root,
    compressed["path"],
    stored=ByteIdentity(compressed["size_bytes"], compressed["sha256"]),
    decoded=ByteIdentity(compressed["original_size"], compressed["original_sha256"]),
)
record = read_range(
    root,
    index["path"],
    offset=index["offset"],
    expected=ByteIdentity(index["length"], index["sha256"]),
)
```

`verify_file` returns the verified physical path. `verify_gzip` streams and
checks both representations of one file, including the gzip trailer, and
returns `None`. `read_range` returns the verified raw bytes. Offsets begin
at zero, and the recorded length includes any line ending. A zero-length
range at EOF is valid.

## Local Git objects

`read_git_blob(repository, oid=..., expected=...)` returns bytes for a full blob
object ID. `read_git_file(repository, commit=..., relative_path=..., expected=...)`
looks up a regular file in the tree of a full commit ID. Both use the local
object database with replacement objects disabled. A Git object ID identifies
the stored object. The expected SHA-256 hashes the literal file bytes.

Pass a `ByteIdentity` for records with a byte count. For historical commit/path
records that bind only the file digest, `read_git_file` also accepts the recorded
SHA-256 string as `expected`. The caller can parse the returned bytes after
verification.

## Directory inventories and isolated recovery

`inventory_tree(root)` returns a dictionary with `entries`, `bytes` and
`content_sha256`. Entries are sorted by relative path, including the root
directory `.` and empty directories. Each entry records `path`, `type`,
permission `mode` and `size`. Regular files also carry `sha256`. A symlink
records its literal `link_target` and the byte length of that text. Its target
must be a canonical relative path pointing directly to a recorded regular
file. Directory sizes are zero. The top-level byte count sums regular files.

The content digest is `protrelay.contracts.identity(entries)`. A consumer
can separately hash the serialization of its own versioned manifest, including
any trailing newline.

```python
from protrelay.archive import restore_tree, validate_tree_manifest, verify_tree

validate_tree_manifest(manifest)
source_check = verify_tree(manifest, root)
recovery = restore_tree(manifest, root, destination)
```

`validate_tree_manifest` checks the records and content identity in memory.
`verify_tree` inventories the physical directory and requires an exact match.
`restore_tree` requires an absent destination in an existing directory,
outside the source tree. It checks the source before copying, reproduces the
files, modes and registered links, and verifies the source and copy before
returning. A failed copy remains at its destination for inspection. Use a
fresh destination on retry. Missing sources raise `FileNotFoundError`;
invalid references, unsafe paths and identity mismatches raise `ValueError`.
