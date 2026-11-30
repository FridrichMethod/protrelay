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

With Python 3.11 or newer on Linux, run the following from a shell:

```sh
git clone https://github.com/FridrichMethod/protrelay.git
cd protrelay
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
protrelay tools
python examples/query_only.py
```

The example writes query-only alignments for two supplied protein chains on
CPU. It runs without model weights, a GPU, or a network MSA search. Inspect
`query-only-output/example-1/results.json` for the member's disposition,
output paths, and checksums.

## Supported workflow stages

| Stage | Tools or measurements |
| --- | --- |
| Backbone design | RFD4, BindCraft2, BoltzGen, PXDesign |
| Sequence design and MSAs | LigandMPNN, ColabFold |
| Structure prediction | OpenDDE, ESMFold2 Fast and Full, Boltz, Protenix |
| Ensembles and stability | BioEmu2, ESM3dG, SaProtdG |
| Analysis | Directional ipSAE, contacts, fitted RMSD, TM-align, Foldseek clustering |

Install native tools separately. `protrelay install TOOL` shows the upstream
recipe, supported profiles, and source/model lock. Bind an executable, venv,
Conda prefix, or Apptainer image for each deployed tool. Local workers launch
directly. Slurm execution uses an external `shk` CLI (sherlock-kit 0.13 or
newer), with example profiles for Sherlock and Marlowe.

## Documentation and tests

- [Installation and native tools](docs/installation.md)
- [Runtime bindings](docs/environments.md) and [Slurm deployment](docs/slurm.md)
- [Worker execution and recovery](docs/execution.md)
- [Pipeline composition](docs/pipeline.md) and [analysis](docs/analysis.md)
- [All guides](docs/README.md)

With uv installed, `make check` builds the wheel, installs it in an isolated
environment, and runs the CPU suite. The real Apptainer smoke test also needs
a local Python SIF specified by `PROTRELAY_TEST_SIF`.

ProtRelay's own code is distributed under the [MIT license](LICENSE).
Upstream software, model weights, and data have their own licensing and access
terms. See the [third-party notices](THIRD_PARTY_NOTICES.md).
