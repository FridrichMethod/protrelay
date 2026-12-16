# ProtRelay

ProtRelay is a Python toolkit for composing protein design, sequence design, and
structure prediction workflows on a workstation or a Slurm cluster. Run a native
tool through its own environment, pass its products to the next stage, and trace
each measurement back to the model, inputs, and parent structure that produced it.

A campaign can start from a backbone, a sequence, or an existing prediction.
When two designs produce the same sequence, they can share a fold and still be
scored against their own parent geometries. Workers record completed, rejected,
failed, and missing results individually so interrupted shards can resume.

## Quick start

Build the CPU wheel from this checkout with `make wheel` and find it in `dist/`.
Install the wheel in your project's Python 3.11+ environment on Linux.
The wheel supplies both the Python API and the CLI.

```sh
python -m pip install ./dist/protrelay-0.2.0-py3-none-any.whl
protrelay tools
```

To run a local worker, download the [query-only example](examples/query_only.py)
and run `python query_only.py`. It writes alignments for two supplied protein
chains on CPU, without model weights, a GPU, or a network MSA search. Inspect
`query-only-output/example-1/results.json` for the member's disposition,
output paths, and checksums. The two A3M query sequences are `AGT` and `SEP`.

To run a supplied shard on your workstation or inside a Slurm allocation, use
`protrelay worker /path/to/shard.json`. The same CPU installation works in
both places. Submit the [minimal batch script](examples/slurm/worker.sh)
with your site's Slurm tools. Workers, controllers and container launchers
run without sherlock-kit.

## Supported workflow stages

| Stage | Tools or measurements |
| --- | --- |
| Backbone design | RFD4, BindCraft2, BoltzGen, PXDesign |
| Sequence design and MSAs | LigandMPNN, ColabFold |
| Structure prediction | OpenDDE, ESMFold2 Fast and Full, Boltz, Protenix |
| Ensembles and stability | BioEmu2, ESM3dG, SaProtdG |
| Analysis | Directional ipSAE, contacts, fitted RMSD, TM-align, Foldseek clustering |

Install native tools separately. `protrelay install TOOL` shows the upstream
recipe, the registered source revisions, and the source/model lock. For a
tool with a `resolution_backend`, such as RFD4, `protrelay install TOOL --apply`
builds a hash-locked Conda environment from a frozen resolution you supply;
the repository keeps a standard set in
[examples/resolutions](examples/resolutions/). Bind an executable, venv,
Conda prefix, or Apptainer image for each deployed tool. For optional remote
dispatch, monitoring and collection through sherlock-kit, put `shk >= 0.13`
on `PATH` and supply a site profile. The [Slurm guide](docs/slurm.md)
describes executable selection and links the Sherlock and Marlowe templates.
Keep runtime bindings and deployment settings in the project running the workflow.

## Documentation and tests

- [Installation and native tools](docs/installation.md)
- [Runtime bindings](docs/environments.md) and [Slurm deployment](docs/slurm.md)
- [Worker execution and recovery](docs/execution.md)
- [Pipeline composition](docs/pipeline.md) and [analysis](docs/analysis.md)
- [All guides](docs/README.md)

With uv installed, `make check` builds the wheel, installs it in an isolated
environment, and runs the CPU suite. The real Apptainer smoke test also needs
a local Python SIF specified by `PROTRELAY_TEST_SIF`. The checks against real
BoltzGen and LigandMPNN checkouts need `PROTRELAY_TEST_VENDOR_ROOT`, a
directory holding `boltzgen` and `ligandmpnn` checkouts at their registered
revisions.

ProtRelay's own code is distributed under the [MIT license](LICENSE).
Upstream software, model weights, and data have their own licensing and access
terms. See the [third-party notices](THIRD_PARTY_NOTICES.md).
