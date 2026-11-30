# Third-party notices

The wheel distributes workflow code and native driver resources under the project
license. Each upstream checkout, model, dataset and chemical-component resource
retains its own terms. Every tool package includes a source/model lock and an
installation guide. Use `protrelay install TOOL` to read these from the wheel.

| Source checkout | Repository at the pinned revision | Code license |
|---|---|---|
| `vendor/boltzgen` | [HannesStark/boltzgen, bbf7e8ff0011](https://github.com/HannesStark/boltzgen/tree/bbf7e8ff0011620d8d3529f3b931af2d7d7fc8ce) | MIT |
| `vendor/pxdesign` | [bytedance/PXDesign, f788441313c8](https://github.com/bytedance/PXDesign/tree/f788441313c84c3074fe9596ac2433f96b15c763) | Apache-2.0 |
| `vendor/ligandmpnn` | [dauparas/LigandMPNN, 26ec57ac976a](https://github.com/dauparas/LigandMPNN/tree/26ec57ac976ade5379920dbd43c7f97a91cf82de) | MIT |
| `vendor/boltz` | [jwohlwend/boltz, b1ebfc46ecf5](https://github.com/jwohlwend/boltz/tree/b1ebfc46ecf57f5414e0d1a6f9027bbb122c53bc) | MIT |
| `vendor/protenix` | [bytedance/Protenix, 85767b811c40](https://github.com/bytedance/Protenix/tree/85767b811c40ed46e73a9b39519cf6bfca8701ba) | Apache-2.0 |
| `vendor/esmfold2` | [Biohub/esm, 8f0834cbc350](https://github.com/Biohub/esm/tree/8f0834cbc350aeaf507f755475873f7c61fa44a1) | MIT |
| `vendor/absolute-stability-predictor` | [yehlincho/absolute-stability-predictor, c55db530f67d](https://github.com/yehlincho/absolute-stability-predictor/tree/c55db530f67dcaefb083954750af66212e4da76b) | MIT |
| `vendor/rfd4-proteina` | [RosettaCommons/RFD4-Proteina, 834392d06fd7](https://github.com/RosettaCommons/RFD4-Proteina/tree/834392d06fd78883edb2b4ef358abdbbc39f3dd6) | BSD-3-Clause |
| `vendor/bindcraft2` | [PacesaLab/BindCraft2, 8c1a858fdc1b](https://github.com/PacesaLab/BindCraft2/tree/8c1a858fdc1bfc94c60846ff11a0d01c9aa44136) | BindCraft2 Source-Available License (Hosting-Restricted) |
| `vendor/opendde` | [aurekaresearch/OpenDDE, 9d0d9c975178](https://github.com/aurekaresearch/OpenDDE/tree/9d0d9c975178074c1ce722d2d6eefac8b7057062) | Apache-2.0 |
| `vendor/bioemu2` | [microsoft/bioemu2, 8d4a2b723871](https://github.com/microsoft/bioemu2/tree/8d4a2b7238716a94543ceaf411dfe32f99c1ae7c) | MIT |

Boltz, standalone Protenix and ESMFold2 use their official repositories.
Historical fork source objects and receipts are retained for frozen evidence.
Foundry/RFD3 is retired from the active inventory; its historical source remains
[RosettaCommons/foundry at d078b24d6d0e](https://github.com/RosettaCommons/foundry/tree/d078b24d6d0e6f8607e9a0311128f4a897f83953),
under BSD-3-Clause. Existing historical model/source receipts retain their terms.

## Model and dependency inventories

- BindCraft2: 12 bundled ProteinMPNN/HyperMPNN parameter files are included in
  upstream source and hashed in the source-only inventory. External AF2 parameters
  are declared separately in the adapter inventory. Its hosting-restricted license is not an MIT or OSI license;
  retain the upstream LICENSE and third-party notices.

- RFD4-Proteina: the active lock declares its five-file model bundle and exact
  asset identities. Source and model terms remain distinct.

- Historical Foundry: RFD3 `rfd3_foundry_2025_12_01_remapped.ckpt`, stored under the local
  `rfd3_latest.ckpt` alias. Other Foundry models are not implied by this selection.

- BoltzGen: distinct `boltzgen1_diverse` and `boltzgen1_adherence` checkpoints, plus
  the separately pinned inference molecule dataset.

- PXDesign: `pxdesign_v0.1.0` and upstream-required legacy Protenix evaluator assets.
  Its dependency stack includes separately pinned old Protenix, PXDesignBench and
  ColabDesign sources. Optional evaluator components retain their own terms.

- LigandMPNN: selected `ligandmpnn_v_32_020_25` parameters from its official release.

- Boltz-2: confidence-model checkpoint and inference chemistry data; the active
  protein-binder pipeline does not rely on the small-molecule affinity checkpoint.

- Protenix: `protenix-v2`, plus `protenix_base_20250630_v1.0.0` as a regression model;
  chemical-component and template metadata are separate prerequisites.

- ESMFold2: [ESMFold2-Fast](https://huggingface.co/biohub/ESMFold2-Fast),
  [ESMFold2](https://huggingface.co/biohub/ESMFold2) and
  [ESMC-6B](https://huggingface.co/biohub/ESMC-6B), each pinned independently.

- Stability: ESM3-DeltaG/SaProt-DeltaG augmented ensembles from
  [Yehlin/absolute-stability](https://huggingface.co/Yehlin/absolute-stability), with
  separately pinned [ESM3 base](https://huggingface.co/EvolutionaryScale/esm3-sm-open-v1)
  and [SaProt base](https://huggingface.co/westlake-repl/SaProt_650M_AF2).
  ESM3 access requires the provider's applicable model terms and access approval.
  SaProt also uses Foldseek; its executable/version and terms must be recorded.

Direct-download assets may lack a published checksum. This is recorded as `null`,
not a verified upstream digest. The local receipt attests the downloaded bytes,
while model cards, source licenses and data-provider terms remain the authoritative
licensing sources.

## Structural data and protocol references

Reference structures are obtained from the [RCSB PDB](https://www.rcsb.org/) and their
associated experimental publications. Derived targets preserve source accession,
revision/hash, exact construct mapping and chemistry. They are not newly determined
experimental structures.

The MSA transport follows the public protocol used by
[ColabFold](https://github.com/sokrypton/ColabFold) and the pinned Boltz client.
The ColabFold adapter provides a standard-library transport and recovery/cache layer.
Public MSA service terms and availability are separate from local source licenses.
