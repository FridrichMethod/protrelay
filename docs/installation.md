# Install the CPU package and optional native tools

In the consuming project's Python 3.11+ environment, install from the public
Git default branch:

```sh
python -m pip install "protrelay @ git+https://github.com/FridrichMethod/protrelay.git"
```

A fresh install resolves the current commit on `main`. To refresh an existing
environment even when the package version is unchanged, add `--force-reinstall`
to the command. The installed `direct_url.json` records the resolved Git
revision for run provenance.
You can also install a built wheel directly. For development, run
`make check` to build and install a wheel in an isolated test environment. To
test a particular wheel, run `make WHEEL=/absolute/path/to/protrelay.whl check`
using its full distribution filename. CPU installation includes adapter code,
native drivers and small input resources. Supply upstream sources, model weights,
databases and any required license separately.

`protrelay install TOOL` prints the adapter's native installation instructions, its
`lock`, the registered source `revisions` (id, source sha, adapter API level and
profiles) and the pre-resolved profiles any revision provides, as described in
[native revisions](revisions.md). Existing local installations
or Apptainer images can be bound directly as described in [environments](environments.md).
Record actual source, assets, dtype, device and runtime provenance for each run.

For RFD4 and BindCraft2 an operator can install a hash-locked Conda environment
from an existing, clean upstream checkout. A destination is dedicated to that
source and package resolution. This operation invokes Conda and uv and may
download large dependencies. Run it only during explicit deployment.

```sh
protrelay install rfd4 --profile local-blackwell --source /deploy/RFD4-Proteina \
  --destination /deploy/envs/rfd4 --apply
```

`--apply` selects the registered revision whose source sha equals the checkout's HEAD
and refuses a profile that revision does not declare or a HEAD that no revision
registers. The returned binding names the interpreter prefix and entry point. Complete its
native and asset fields from the chosen adapter's guide. Keep the source checkout
at its declared path for the editable upstream installation. Installing or
updating the CPU wheel and running an ordinary worker do not run this recipe.
