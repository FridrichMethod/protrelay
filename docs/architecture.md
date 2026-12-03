# Architecture

A campaign builds a molecular request from exact protein or ligand instances
and target-independent native settings. A tool family prepares native files
and an invocation. The runtime translates that invocation to the selected host,
while the worker owns attempt state and reads the adapter's validated products.
Every completed output has an explicit role and content digest.

Compose stages using ordinary Python. A prediction is keyed by its effective
inputs, including dtype, weights, seeds, templates and MSAs. A score also depends
on evaluator parameters and the structures selected for comparison. Source
identity, job identity and biological parentage have separate fields. A change
of filename preserves scientific identity when the content and role match.

```python
from protrelay.contracts import Component, Molecule
from protrelay.execution import model_asset_fingerprint
from protrelay.pipeline import prediction_id

molecule = Molecule((Component("A", "protein", "MSTK", "query"),))
# binding is the selected deployment's binding dictionary.
protocol = {
    "tool": "opendde",
    "model": {
        "source_sha": binding["source"]["revision"],
        "name": binding["source"]["model_name"],
    },
    "model_assets": model_asset_fingerprint(binding),
    "seed": 7,
    "dtype": "fp32",
    "samples_per_seed": 1,
}
prediction_key = prediction_id(molecule, protocol)
```

For a prediction cache bind the concrete model revision, weights, input MSAs and
all effective inference settings. The small example illustrates the component
and protocol interfaces. Each [tool guide](README.md) specifies the native input
and outputs it supports. A project scoring on the folding resource invokes its
own installed evaluator with the returned native output and each verified parent.
