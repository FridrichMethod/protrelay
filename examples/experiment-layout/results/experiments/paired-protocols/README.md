# Paired protocols on one fixture input

This worked example illustrates how a missing result affects a paired
comparison. The sampling unit is one input processed by one protocol. Among
two planned units the fixture contains one value, so a paired difference
cannot be computed. All values are synthetic. Scientific observations: zero.

- [Plan](PLAN.md) and [handoff](HANDOFF.md)
- [Report](report.md) and [manifest with provenance and file identity](manifest.json)
- [Synthetic response table](payload/responses.tsv)

With ProtRelay installed, run in this study directory. The payload binding
can point to a separate copy of the same files.

```bash
STUDY_PAYLOAD_ROOT="$PWD/payload" python - <<'PY'
import json
import os
from pathlib import Path

from protrelay.archive import ByteIdentity, verify_file

member = json.loads(Path("manifest.json").read_text())["response_table"]
root = Path(os.environ["STUDY_PAYLOAD_ROOT"])
print(verify_file(root, member["path"], ByteIdentity(member["size_bytes"], member["sha256"])))
PY
```
