"""Declared inputs, model, settings, observations and emitted roles of the RFD4 adapter."""

from protrelay.contracts.roles import (
    Declaration,
    FileSlot,
    GuardFacts,
    ModelField,
    ObservedField,
    OutputRole,
    SettingField,
)
from protrelay.tools._precision import DTYPES

# The driver joins each of these codes into ``mirror / code[0] / code / (code + ".cif")`` of the
# locked CCD mirror (``_resolve_unknown_charges`` and ``_ccd_evidence`` of ``_rfd4_driver.py``, and
# atomworks ``atom_array_from_ccd_code`` for a required code). A code is a name, and as a directory
# of that path the bare ``..`` is the parent of the mirror.
CCD_CODES = ("params.required_ccds", "source_inventory.atoms[].residue_name")


def _row(prefix):
    return (
        FileSlot(prefix + "annotated_cif", "structure", (".cif",), optional=True),
        FileSlot(
            prefix + "source_spec",
            "document",
            (".json",),
            optional=True,
            inline=True,
            parse="json",
            finite=True,
        ),
        FileSlot(
            prefix + "contract",
            "document",
            (".json",),
            optional=True,
            inline=True,
            parse="json",
            finite=True,
            names=CCD_CODES,
            directories=CCD_CODES,
        ),
        FileSlot(
            prefix + "source_spec.*.input",
            "structure",
            (".cif",),
            optional=True,
            artifact_locator=True,
        ),
    )


# A member is a single row or an ordered list of rows under "members"; each row supplies
# either an annotated CIF or a native source specification with its optional contract.
OUTPUTS = (
    # The generated structure of the member (mmCIF) with the native sequence of its chains.
    OutputRole("backbone", "structure", "raw_native", formats=(".cif",)),
    OutputRole("native_config", "document", "raw_native", formats=(".yaml",)),
    OutputRole("batch_observation", "document", "receipt", formats=(".json",)),
    # Present when the member carries a native source contract.
    OutputRole("materialization", "document", "receipt", optional=True, formats=(".json",)),
    OutputRole("chemistry", "document", "receipt", optional=True, formats=(".json",)),
)

# A member is a single row or an ordered list of rows under "members"; each row supplies
# either an annotated CIF or a native source specification with its optional contract.
DECLARATION = Declaration(
    "rfd4",
    inputs=_row("") + _row("members[].") + (
        FileSlot("kernel_selection", "document", (".json",), optional=True, parse="json"),
    ),
    model=(
        ModelField(spec=("model_identity", "runtime.model_name")),
        ModelField("revision", spec=("runtime.source_sha",)),
    ),
    settings=(
        SettingField(
            "dtype",
            spec=("dtype",),
            default="bf16",
            values=DTYPES,
            normalize="dtype",
        ),
        SettingField("seed", spec=("seed",)),
        SettingField("batch_size", spec=("batch_size",), default=1),
        SettingField("recycle_strategy", spec=("recycle_strategy",), default="medium/front_loaded"),
        SettingField(
            "use_kernels",
            spec=("use_kernels",),
            default="auto",
            values=(None, False, "auto"),
        ),
    ),
    # The native trainer reports its precision per batch; the adapter copies it into the result.
    observed=(ObservedField("dtype", "metadata", "precision"),),
    outputs=OUTPUTS,
    guards=GuardFacts(download="env"),
    ordered_units=True,
    direct_locators=frozenset({"model_snapshot"}),
)
