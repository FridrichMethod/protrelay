"""Declared inputs, model, settings, observations and emitted roles of the BindCraft2 adapter."""

from protrelay.contracts.roles import (
    Capability,
    Declaration,
    FileSlot,
    Misplaced,
    ModelField,
    OutputRole,
    SettingField,
)


def overrides(seed, project_folder):
    """The settings that the adapter sets itself before it writes the settings document out."""
    return {"campaign_seed": seed, "project_folder": project_folder}


# The keys of the document that preparation replaces, taken from the mapping it applies; a
# non-finite number there is never written (the adapter's ``settings.update``).
REPLACED = tuple(overrides(None, None))

# The native settings object is a file or an inline document. The vendor opens three kinds of
# its fields as structure files: each target (settings.py read_settings and
# resolve_prepared_states), the binder scaffold (BinderSettings, resolved against the settings
# file) and the ``scaffold`` parameter of the two scaffold filters (filters.py
# scaffold_framework_correspondence). The vendor builds the path of a file of its own
# installation from four more fields, which are names and never paths: ``core``, ``target`` and
# ``modality`` name presets (settings.py read_preset reads ``<tier>/<name>.json``, so an absolute
# or nested name would read another file as a full settings layer) and ``mpnn_model`` names a
# checkpoint (proteinmpnn.py joins ``<name>.npz``). Every other field is a number, a name, a chain
# or residue selection, or an output location the adapter overrides. A null or an empty
# ``binder_scaffold`` or filter ``scaffold`` is no scaffold (the shipped core preset spells it
# null), and the vendor takes each entry of ``filters`` and its ``params`` as a mapping
# (merge_setting_entry builds ``{**base, **entry}``, so a null is a TypeError when it builds the
# settings).
DECLARATION = Declaration(
    "bindcraft2",
    inputs=(
        FileSlot(
            "native",
            "document",
            (".json",),
            inline=True,
            parse="json",
            finite=True,
            names=("core", "target", "modality", "mpnn_model"),
            mappings=("filters.*", "filters.*.params"),
            replaced=REPLACED,
        ),
        FileSlot(
            "native.targets[].target_path",
            "structure",
            (".pdb", ".cif"),
            optional=True,
        ),
        FileSlot(
            "native.binder_scaffold", "structure", (".pdb", ".cif"), optional=True, nullable=True
        ),
        *(
            FileSlot(
                f"native.filters.{name}.params.scaffold", "structure", (".pdb", ".cif"),
                optional=True, nullable=True,
            )
            for name in ("Scaffold_Framework_RMSD", "Scaffold_Sequence_Retained_Fraction")
        ),
    ),
    # The executed source revision; the native document names the models it runs.
    model=(
        ModelField(
            "revision",
            applied=("source_sha", "resident.request.runtime.source_sha"),
            spec=("runtime.source_sha",),
        ),
    ),
    # The run has no precision setting: JAX picks it, and a receipt reports it only when
    # the compute driver is selected with use_kernels="auto".
    settings=(
        SettingField("seed", spec=("seed",), applied=("seed", "resident.request.seed")),
        SettingField(
            "endpoint",
            spec=("endpoint",),
            default="generation",
            values=("generation", "ranked"),
            applied=("endpoint", "resident.compatibility.endpoint"),
        ),
        SettingField(
            "use_kernels",
            spec=("use_kernels",),
            default="auto",
            values=(None, False, "auto"),
            applied=("resident.compatibility.use_kernels",),
        ),
    ),
    capabilities=(
        Capability(
            "use_kernels",
            True,
            "unsupported",
            "Only use_kernels='auto' selects the compute driver; True changes nothing",
        ),
    ),
    # Ligand and motif conditioning that no BindCraft2 input takes.
    misplaced=tuple(
        Misplaced(field, reason="BindCraft2 supports protein constraints and residue templates")
        for field in ("required_ccds", "motif_atoms", "atom_constraints")
    ),
    outputs=(
        OutputRole("receipt", "document", "receipt", formats=(".json",)),
        OutputRole("trajectories", "table", "raw_native", formats=(".csv",)),
        OutputRole("state", "document", "raw_native", formats=(".json",)),
        OutputRole("campaign_metadata", "document", "raw_native", formats=(".json",)),
        # Present when the native trajectory geometry exists.
        OutputRole("backbone", "structure", "raw_native", optional=True, formats=(".cif",)),
        # The ranking and the ranked structures exist for the full-campaign endpoint.
        OutputRole("ranking", "table", "raw_native", optional=True, formats=(".csv",)),
        OutputRole(
            "ranked_structure_{index}",
            "structure",
            "raw_native",
            optional=True,
            formats=(".cif",),
        ),
    ),
)
