"""The precision spellings the adapters accept, as one table for declarations and validators.

A declaration lists them as the ``values`` of its ``dtype`` setting and an adapter's
``prepare`` checks the same tuple, so the public precision answer, preflight and the worker
cannot disagree. Code that runs in a vendor environment cannot import this module; the tests
compare its own whitelists with these values.
"""

# Fold and design adapters name the dtype of the native process.
DTYPES = ("bf16", "fp32")

# BioEmu2 names the Lightning trainer precision of its sampling profile.
TRAINER_PRECISIONS = ("32-true", "bf16-mixed")
