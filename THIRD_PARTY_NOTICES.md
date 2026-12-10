# Third-party notices

The wheel distributes workflow code and native driver resources under the project
license. Each upstream checkout, model, dataset and chemical-component resource
retains its own terms. Every tool package includes a source/model lock and an
installation guide. Use `protrelay install TOOL` to read these from the wheel.

| Source checkout | Repository at the pinned revision | Code license |
|---|---|---|
| `vendor/boltzgen` | [HannesStark/boltzgen, 6472b44e8072](https://github.com/HannesStark/boltzgen/tree/6472b44e8072187e6eaa51271ae6838245206013) | MIT |
| `vendor/pxdesign` | [bytedance/PXDesign, f788441313c8](https://github.com/bytedance/PXDesign/tree/f788441313c84c3074fe9596ac2433f96b15c763) | Apache-2.0 |
| `vendor/ligandmpnn` | [dauparas/LigandMPNN, 26ec57ac976a](https://github.com/dauparas/LigandMPNN/tree/26ec57ac976ade5379920dbd43c7f97a91cf82de) | MIT |
| `vendor/boltz` | [jwohlwend/boltz, b1ebfc46ecf5](https://github.com/jwohlwend/boltz/tree/b1ebfc46ecf57f5414e0d1a6f9027bbb122c53bc) | MIT |
| `vendor/protenix` | [bytedance/Protenix, 85767b811c40](https://github.com/bytedance/Protenix/tree/85767b811c40ed46e73a9b39519cf6bfca8701ba) | Apache-2.0 |
| `vendor/esmfold2` | [Biohub/esm, 0e49787c701f](https://github.com/Biohub/esm/tree/0e49787c701f63416d39b0007a2ee4269e740620) | MIT |
| `vendor/absolute-stability-predictor` | [yehlincho/absolute-stability-predictor, ace72f01697b](https://github.com/yehlincho/absolute-stability-predictor/tree/ace72f01697bb0cb841326f040e804a2811fd747) | MIT |
| `vendor/rfd4-proteina` | [RosettaCommons/RFD4-Proteina, db115afc6ebd](https://github.com/RosettaCommons/RFD4-Proteina/tree/db115afc6ebd9e00157e22151dda3dea94b8f183) | BSD-3-Clause |
| `vendor/bindcraft2` | [PacesaLab/BindCraft2, b972681f4910](https://github.com/PacesaLab/BindCraft2/tree/b972681f4910fd4e343f06b70d6b86cde0b22896) | BindCraft2 Source-Available License (Hosting-Restricted) |
| `vendor/opendde` | [aurekaresearch/OpenDDE, c6e3cdb41795](https://github.com/aurekaresearch/OpenDDE/tree/c6e3cdb41795fed8948e68999991c8779a642131) | Apache-2.0 |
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

- OpenDDE: `opendde_v1` (`opendde.pt`) is Apache-2.0. `opendde_v2` (`opendde_v2.pt` and
  `opendde_v2_co.pt`) is under the OpenDDE-v2 Community License, `LICENSE-OpenDDE-v2.md` of the
  pinned source revision. It permits research and internal use without charge, including drug
  discovery. A service run for parties outside the organization, or commissioned research,
  needs a written agreement with Aureka or a notice under the license's interim authorization.
  Published discovery methods for a drug candidate that the model materially contributed to
  need an acknowledgment. The weights revision pinned in the lock does not carry the license
  file; read the license of the source revision before use.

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

- ESMFold2: [ESMFold2.1-Fast](https://huggingface.co/biohub/ESMFold2.1-Fast) and
  [ESMFold2.1](https://huggingface.co/biohub/ESMFold2.1), each with its ESMC-6B language
  model in the same checkpoint, and the chemical-component dictionary `ccd.pkl` of
  [ESMFold2](https://huggingface.co/biohub/ESMFold2), each pinned independently.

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
