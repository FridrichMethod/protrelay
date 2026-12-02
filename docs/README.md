# ProtRelay documentation

| Guide | Coverage |
| --- | --- |
| [Architecture](architecture.md) and [interfaces](interfaces.md) | Contracts, scientific identity, native invocation and readback; declared inputs, settings and output roles |
| [Design](design.md) | RFD4, BindCraft2, BoltzGen, PXDesign and native generation replay |
| [Folding](fold.md) | OpenDDE, ESMFold2, Boltz and Protenix |
| [Sequence, MSA, ensembles and stability](aux-tools.md) | LigandMPNN, ColabFold, BioEmu2 and absolute stability prediction |
| [Environments](environments.md) and [installation](installation.md) | Executable, venv, Conda, Apptainer and optional upstream provisioning |
| [Native revisions](revisions.md) | Per-tool registry of supported source revisions in `lock.json`, selection, launch checks and adding a revision |
| [Execution](execution.md) and [Slurm](slurm.md) | Standalone workers, validated execution mode, preflight, execution backends, shard reconciliation, batch scripts and optional sherlock-kit dispatch |
| [Pipeline](pipeline.md) | Lineage, supplied inputs, stage entry, structure and sequence handoff, checkpoints, transported-artifact views, selective export |
| [Experiment directory layout](experiment-layout.md) | Study plans, handoffs, reports and payload locators |
| [Archive readback](archive.md) | File and Git identities, indexed byte ranges, directory verification and isolated recovery |
| [Analysis](analysis.md) | Explicit selections, confidence, geometry, diversity and measurements |
| [Compatibility gate](compatibility.md) | Frozen identities and bytes, the legacy baselines, archived samples, replay, vocabulary snapshots and refused documents |

Consult each upstream's source/model lock with `protrelay install TOOL`.
The [third-party notices](../THIRD_PARTY_NOTICES.md) describe the applicable software.
