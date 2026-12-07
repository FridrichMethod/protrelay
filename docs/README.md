# ProtRelay documentation

| Guide | Coverage |
| --- | --- |
| [Architecture](architecture.md) and [interfaces](interfaces.md) | Contracts, scientific identity, native invocation and readback; declared inputs, settings and output roles |
| [Design](design.md) | RFD4, BindCraft2, BoltzGen, PXDesign and native generation replay |
| [Folding](fold.md) | OpenDDE, ESMFold2, Boltz and Protenix |
| [Sequence, MSA, ensembles and stability](aux-tools.md) | LigandMPNN, ColabFold, the A3M rules of every alignment input, BioEmu2 and absolute stability prediction |
| [Environments](environments.md) and [installation](installation.md) | Executable, venv, Conda, Apptainer, [container images](environments.md#container-images) and optional upstream provisioning |
| [Native revisions](revisions.md) | Per-tool registry of supported source revisions in `lock.json`, selection, launch checks, provisioning from frozen resolutions and adding a revision |
| [Execution](execution.md) and [Slurm](slurm.md) | Standalone workers, scientific input verification, preflight, execution backends, shard reconciliation, batch scripts, optional sherlock-kit dispatch and [container deployment](slurm.md#container-deployment) |
| [Pipeline](pipeline.md) | Lineage, supplied inputs, stage entry, structure and sequence handoff, checkpoints, transported-artifact views, selective export |
| [Experiment directory layout](experiment-layout.md) | Study plans, handoffs, reports and payload locators |
| [Archive readback](archive.md) | File and Git identities, indexed byte ranges, directory verification and isolated recovery |
| [Analysis](analysis.md) | Explicit selections, confidence, geometry, diversity and measurements |

Consult each upstream's source/model lock with `protrelay install TOOL`.
The [third-party notices](../THIRD_PARTY_NOTICES.md) describe the applicable software.
