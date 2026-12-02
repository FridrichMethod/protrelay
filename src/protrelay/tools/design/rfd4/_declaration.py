"""Scientific file inputs of the RFD4 adapter."""

from protrelay.contracts.roles import Declaration, FileSlot


def _row(prefix, cardinality):
    return (
        FileSlot(prefix + "annotated_cif", "structure", (".cif",), cardinality, optional=True),
        FileSlot(
            prefix + "source_spec",
            "document",
            (".json",),
            cardinality,
            optional=True,
            inline=True,
        ),
        FileSlot(
            prefix + "contract",
            "document",
            (".json",),
            cardinality,
            optional=True,
            inline=True,
        ),
        FileSlot(
            prefix + "source_spec.*.input",
            "structure",
            (".cif",),
            "many",
            optional=True,
        ),
    )


# A member is a single row or an ordered list of rows under "members"; each row supplies
# either an annotated CIF or a native source specification with its optional contract.
DECLARATION = Declaration("rfd4", inputs=_row("", "one") + _row("members[].", "many"))
