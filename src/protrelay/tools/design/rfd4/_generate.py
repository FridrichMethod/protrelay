"""Run a complete ordered native RNG unit inside the RFD4 interpreter."""

import json
import hashlib
import os
import runpy
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    config = json.loads(Path(sys.argv[1]).read_text())
    directory = Path(config["directory"])
    bundle = Path(config["model_snapshot"])
    if (bundle / "model.safetensors").stat().st_size <= 0:
        raise ValueError("Empty RFD4 checkpoint")
    description = json.loads((bundle / "config.json").read_text())
    if description["model_type"] != "rfd4_proteina" or not description["config"].get(
        "autoencoder_config"
    ):
        raise ValueError(
            "Expected an RFD4-Proteina bundle with its matching autoencoder"
        )
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    if config.get("ccd_mirror"):
        os.environ["CCD_MIRROR_PATH"] = config["ccd_mirror"]
    selection = config.get("kernel_selection")
    if selection:
        import torch

        policy = runpy.run_path(str(HERE.parents[2] / "runtime/native/_kernel_policy.py"))
        record = json.loads(Path(selection).read_text())
        if record["device"] != policy["allocated_device"](torch):
            raise ValueError("RFD4 kernel_selection belongs to a different allocated device")
    elif (
        config.get("use_kernels") == "auto" or config["dtype"] == "fp32"
    ):
        selection = str(directory / "kernel-selection.json")
        policy = runpy.run_path(
            str(HERE.parents[2] / "runtime/native/_kernel_policy.py")
        )
        record = policy["decision"]("rfd4", config["dtype"], Path(selection))
    if selection:
        # The native entry runs the selected precision, so another request would be
        # refused only at collection, after the whole forward.
        policy["require_selected_dtype"](record, config["dtype"])
    inputs = directory / "inputs"
    inputs.mkdir()
    driver = runpy.run_path(str(HERE / "_rfd4_driver.py"))
    for member in config["members"]:
        destination = inputs / (member["example"] + ".cif")
        if "annotated_cif" in member:
            shutil.copyfile(member["annotated_cif"], destination)
            if (
                hashlib.sha256(destination.read_bytes()).hexdigest()
                != member["input_digest"]
            ):
                raise ValueError("Staged native CIF changed after preparation")
        else:
            original = Path(member["spec"]).parent
            annotated = original / "annotated.cif"
            driver["materialize"](
                Path(member["spec"]),
                Path(member["contract"]),
                annotated,
                original / "materialization.json",
            )
            shutil.copyfile(annotated, destination)
    observer = HERE / "_rfd4_shard_observer.py"
    argv = [
        str(observer),
        str(directory / "batches.json"),
        str(HERE / "_rfd4_insertion_observer.py"),
        sys.argv[1],
    ]
    if selection:
        argv.extend(["--kernel-selection", selection])
    sys.argv = [*argv, *config["native_argv"]]
    runpy.run_path(str(observer), run_name="__main__")


if __name__ == "__main__":
    main()
