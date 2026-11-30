"""Select and observe BindCraft2's native JAX operator paths."""

from __future__ import annotations

import argparse
import ctypes
import importlib.metadata
import inspect
import json
import re
import subprocess
import sys
import time
from collections import Counter
from functools import wraps
from pathlib import Path
from uuid import UUID
from weakref import WeakKeyDictionary

_DTYPE = {"bf16": "bfloat16", "f16": "float16", "f32": "float32", "f64": "float64"}
_TENSOR_DTYPE = re.compile(r"(?:[x<])(bf16|f16|f32|f64)(?=[>,])")


def allocated_device():
    """Match the sole visible CUDA device to its actual UUID and properties."""
    cuda = ctypes.CDLL("libcuda.so.1")

    def call(operation, *args):
        if code := getattr(cuda, operation)(*args):
            raise RuntimeError(f"{operation} failed with CUDA status {code}")

    count, device = ctypes.c_int(), ctypes.c_int()
    call("cuInit", 0)
    call("cuDeviceGetCount", ctypes.byref(count))
    if count.value != 1:
        raise RuntimeError(f"Expected one visible CUDA device, got {count.value}")
    call("cuDeviceGet", ctypes.byref(device), 0)
    uuid_bytes = (ctypes.c_ubyte * 16)()
    call("cuDeviceGetUuid_v2", ctypes.byref(uuid_bytes), device)
    uuid = f"GPU-{UUID(bytes=bytes(uuid_bytes))}"
    result = subprocess.run(
        [
            "nvidia-smi",
            "--id",
            uuid,
            "--format=csv,noheader,nounits",
            "--query-gpu=uuid,name,compute_cap,memory.total,driver_version",
        ],
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    ).stdout.strip()
    observed_uuid, name, capability, memory, driver = [
        field.strip() for field in result.split(",")
    ]
    if observed_uuid != uuid or "MIG" in name.upper():
        raise RuntimeError(
            "BC2 requires one full GPU with matching CUDA and NVML identity"
        )
    return {
        "name": name,
        "cc": [int(field) for field in capability.split(".")],
        "uuid": uuid,
        "total_mib": int(memory),
        "driver_version": driver,
        "python": sys.executable,
    }


def resolve_policy(device, probe):
    """Require the reference path and measure each modern fused option separately."""
    observations, errors = {}, {}
    candidates = ["reference"]
    if device["cc"][0] >= 8:
        candidates.extend(("cudnn", "cuequivariance"))
    for operator in candidates:
        try:
            result = probe(operator)
            if result["device"] != device or not result["operators"]:
                raise RuntimeError("Probe GPU or operator evidence differs")
            observations[operator] = result
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
            errors[operator] = str(error)
            if operator == "reference":
                break
    attention = "cudnn" if "cudnn" in observations else "chunked"
    triangles = "cuequivariance" in observations
    return {
        "device": device,
        "requested_kernel_policy": "auto",
        "requested_dtype": "bfloat16",
        "selected_dtype": "bfloat16" if "reference" in observations else None,
        "reference_smoke_ok": "reference" in observations,
        "selected_kernel_backend": (
            "fused" if attention == "cudnn" or triangles else "reference"
        )
        if "reference" in observations
        else None,
        "selected_components": {"attention_backend": attention, "use_cueq": triangles},
        "probe_errors": errors,
        "probes": observations,
    }


def select_policy(source):
    """Run each operator probe in a separate, bounded process."""
    device = allocated_device()
    deadline = time.monotonic() + 180

    def probe(operator):
        result = subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                str(Path(__file__).resolve()),
                "--source",
                str(source),
                "--operator",
                operator,
            ],
            capture_output=True,
            text=True,
            timeout=max(1, deadline - time.monotonic()),
            check=False,
        )
        if result.returncode:
            raise RuntimeError(
                result.stderr.strip()[-12000:] or f"Exit {result.returncode}"
            )
        return json.loads(result.stdout.strip().splitlines()[-1])

    return resolve_policy(device, probe)


def _graph_observations(lowering, components):
    """Describe operator operands and results in the actual callable's static graph."""
    observations = set()
    for line in lowering.splitlines():
        if "stablehlo.dot_general" in line:
            operation = "jax.dot_general"
        elif components["attention"] == "cudnn" and "@__cudnn$fmha" in line:
            operation = "attention:cudnn_custom_call"
        elif (
            components["triangle"] == "cuequivariance" and "@triton_kernel_call" in line
        ):
            operation = "triangle:cuequivariance_triton_custom_call"
        else:
            continue
        operands, _, result = line.partition(" -> ")
        inputs = tuple(
            sorted({_DTYPE[dtype] for dtype in _TENSOR_DTYPE.findall(operands)})
        )
        for dtype in {_DTYPE[value] for value in _TENSOR_DTYPE.findall(result)}:
            observations.add((operation, inputs, dtype))
    return sorted(observations)


class NativeTrace:
    """Record the graph of successfully synchronized native JAX invocations."""

    def __init__(self, synchronize, publish=None):
        self.synchronize = synchronize
        self.publish = publish
        self.calls: Counter[tuple] = Counter()
        self.forwards: Counter[str] = Counter()
        self.shapes: WeakKeyDictionary = WeakKeyDictionary()

    def wrap(self, function, stage, components):
        """Expose the existing compile interface and observe only actual calls."""

        def execute(*args, **kwargs):
            output = function(*args, **kwargs)
            observed = self.shapes.setdefault(function, set())
            signature = (
                tuple(sorted(components.items())),
                tuple(
                    (tuple(leaf.shape), str(leaf.dtype))
                    for leaf in _array_leaves((args, kwargs))
                ),
            )
            if signature not in observed:
                self.synchronize(output)
                graph = function.lower(*args, **kwargs).as_text()
                self.calls.update(_graph_observations(graph, components))
                self.forwards[stage] += 1
                observed.add(signature)
                if self.publish is not None:
                    self.publish(self.record())
            return output

        execute.lower = function.lower
        return execute

    def hook(self, method, stage):
        """Read route arguments from the pinned model's actual callable factory."""
        signature = inspect.signature(method)

        @wraps(method)
        def observed(model, *args, **kwargs):
            bound = signature.bind(model, *args, **kwargs).arguments
            components = {
                "attention": bound.get("attention_backend") or model.attention_backend,
                "triangle": "cuequivariance" if model.use_cueq else "jax",
            }
            return self.wrap(method(model, *args, **kwargs), stage, components)

        return observed

    def record(self):
        """Return effective evidence compatible with the portability receipt reader."""
        dtypes = sorted(
            {dtype for _, inputs, output in self.calls for dtype in (*inputs, output)}
        )
        fused = any("custom_call" in operator for operator, _, _ in self.calls)
        return {
            "model_import_ok": True,
            "completed_forwards": sum(self.forwards.values()),
            "compute_dtypes": dtypes,
            "effective_dtype": dtypes[0]
            if len(dtypes) == 1
            else "mixed"
            if dtypes
            else None,
            "effective_kernel_backend": "mixed"
            if fused
            else "reference"
            if self.calls
            else None,
            "operator_observations": [
                {
                    "operation": operator,
                    "input_dtypes": list(inputs),
                    "output_dtype": dtype,
                    "synchronized_executable_shapes": count,
                }
                for (operator, inputs, dtype), count in sorted(self.calls.items())
            ],
            "component_calls": dict(self.forwards),
            "observation_method": "lowering_of_synchronized_native_executable_shapes",
        }


def _array_leaves(value):
    if isinstance(value, dict):
        value = tuple(value[key] for key in sorted(value))
    if isinstance(value, (list, tuple)):
        for child in value:
            yield from _array_leaves(child)
    elif hasattr(value, "shape") and hasattr(value, "dtype"):
        yield value


def install_observer(model, publish):
    """Track native prediction and gradient executables on the same JAX GPU."""
    import jax

    available = jax.devices("gpu")
    if len(available) != 1 or available[0].platform != "gpu":
        raise RuntimeError("Expected one visible JAX GPU for the native BC2 model")

    def synchronize(value):
        devices(jax.block_until_ready(value), available[0])

    observer = NativeTrace(synchronize, publish)
    model._compiled_complex_prediction = observer.hook(
        model._compiled_complex_prediction, "prediction"
    )
    model._compiled_sequence_gradients = observer.hook(
        model._compiled_sequence_gradients, "sequence_gradients"
    )
    return observer


def devices(value, device):
    """Require every dynamic result leaf to reside on the selected device."""
    import jax

    if any(leaf.devices() != {device} for leaf in jax.tree.leaves(value)):
        raise RuntimeError("JAX result escaped the selected device")


def probe_device(device):
    """Run a dynamic GPU matmul and check its synchronized result."""
    import jax
    import jax.numpy as jnp

    ones = jnp.ones((16, 16), dtype=jnp.float32)
    identity = jnp.eye(16, dtype=jnp.float32)
    result = jax.jit(jnp.matmul)(ones, identity).block_until_ready()
    devices(result, device)
    total = float(result.sum())
    if not bool(jnp.array_equal(result, ones)):
        raise RuntimeError("Incorrect JAX identity matmul")
    return {
        "operator": "jax.matmul",
        "dtype": str(result.dtype),
        "shape": list(result.shape),
        "sum": total,
    }


def check_gradient(name, operation, activation, dtype, device, marker=None):
    """Check shape, dtype, placement, execution and optional custom-call lowering."""
    import jax
    import jax.numpy as jnp

    def objective(inputs):
        result = operation(inputs)
        return jnp.mean(jnp.square(result.astype(jnp.float32))), result

    lowered = jax.jit(jax.value_and_grad(objective, has_aux=True)).lower(activation)
    if marker is not None and marker not in lowered.as_text():
        raise RuntimeError(f"{name} did not lower to {marker}")
    (loss, result), gradient = jax.block_until_ready(lowered.compile()(activation))
    devices((loss, result, gradient), device)
    for value in (result, gradient):
        if value.shape != activation.shape or value.dtype != dtype:
            raise RuntimeError(
                f"Unexpected shape or dtype for {name}: {value.shape} {value.dtype}"
            )
        if not bool(jnp.isfinite(value).all()) or not bool(jnp.any(value != 0)):
            raise RuntimeError(f"{name} returned non-finite or identically zero data")
    if not bool(jnp.isfinite(loss)):
        raise RuntimeError(f"{name} returned a non-finite loss")
    return {
        "operator": name,
        "dtype": str(dtype),
        "shape": list(result.shape),
        "lowering": marker,
    }


def probe_attention(accel, backend, dtype, device):
    """Use the exact BindCraft2 attention wrapper with pair bias and gradients."""
    import jax
    import jax.numpy as jnp

    shape = (2, 128, 4, 32)
    values = jax.random.normal(jax.random.key(1), shape, dtype=dtype)
    keys = jax.random.normal(jax.random.key(2), shape, dtype=dtype)
    bias = jnp.zeros((2, 4, 1, 128), dtype=dtype)
    pair_bias = jax.random.normal(jax.random.key(3), (4, 128, 128), dtype=dtype)

    def attention(query):
        return accel.attend(
            query, keys, values, bias, pair_bias, backend=backend, chunk_size=32
        )

    marker = "__cudnn$fmha" if backend == "cudnn" else None
    return check_gradient(
        f"attention:{backend}", attention, values, dtype, device, marker
    )


def probe_triangle(activation, mask, direction, equation, use_cueq, device):
    """Use a native AF2 layer with its checkpoint-compatible parameter scopes."""
    import haiku as hk
    import jax
    from bindcraft.af.alphafold.model import modules
    from ml_collections import ConfigDict

    config = ConfigDict(
        {
            "fuse_projection_weights": True,
            "num_intermediate_channel": 128,
            "equation": equation,
        }
    )

    def triangle(value, enabled):
        global_config = ConfigDict({"use_cueq": enabled, "zero_init": False})
        return modules.TriangleMultiplication(config, global_config)(value, mask)

    model = hk.without_apply_rng(hk.transform(triangle))
    parameters = model.init(jax.random.key(5), activation, False)

    def apply(value):
        return model.apply(parameters, value, use_cueq)

    backend = "cuequivariance" if use_cueq else "jax"
    marker = "triton_kernel_call" if use_cueq else None
    return check_gradient(
        f"triangle:{direction}:{backend}",
        apply,
        activation,
        activation.dtype,
        device,
        marker,
    )


def probe_triangles(use_cueq, dtype, device):
    """Exercise incoming and outgoing triangle multiplication."""
    import jax
    import jax.numpy as jnp

    activation = jax.random.normal(jax.random.key(4), (128, 128, 128), dtype=dtype)
    mask = jnp.ones((128, 128), dtype=dtype).at[-1, :].set(0.0)
    return [
        probe_triangle(activation, mask, direction, equation, use_cueq, device)
        for direction, equation in (
            ("outgoing", "ikc,jkc->ijc"),
            ("incoming", "kjc,kic->ijc"),
        )
    ]


def runtime_versions():
    """Identify the isolated model and extension packages involved in the probe."""
    names = (
        "jax",
        "jaxlib",
        "jax-cuda12-plugin",
        "jax-cuda12-pjrt",
        "jax-cuda13-plugin",
        "jax-cuda13-pjrt",
        "nvidia-cudnn-cu12",
        "nvidia-cudnn-cu13",
        "cuequivariance-jax",
        "cuequivariance-ops-cu12",
        "cuequivariance-ops-cu13",
        "triton",
    )
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def main():
    """Run one requested probe in a cold process and print its JSON evidence."""
    import jax
    import jax.numpy as jnp

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--platform", choices=("cpu", "gpu"), default="gpu")
    parser.add_argument(
        "--operator",
        choices=("device", "reference", "cudnn", "cuequivariance"),
        required=True,
    )
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="bfloat16")
    args = parser.parse_args()
    if args.platform == "cpu" and args.operator in {"cudnn", "cuequivariance"}:
        parser.error("fused probes require the GPU platform")
    started = time.monotonic()
    source = args.source.resolve(strict=True)
    sys.path.insert(0, str(source))
    from bindcraft import campaign
    from bindcraft.af import accel

    origin = Path(campaign.__file__).resolve()
    if not origin.is_relative_to(source):
        raise RuntimeError("Imported BindCraft2 differs from the specified source")
    available = jax.devices(args.platform)
    if len(available) != 1 or available[0].platform != args.platform:
        raise RuntimeError(
            f"Expected one visible JAX {args.platform} device, got {available!r}"
        )
    device = available[0]
    dtype = jnp.dtype(args.dtype)
    with jax.default_device(device):
        operators = [probe_device(device)]
        if args.operator in {"reference", "cudnn"}:
            backend = "chunked" if args.operator == "reference" else "cudnn"
            operators.append(probe_attention(accel, backend, dtype, device))
        if args.operator in {"reference", "cuequivariance"}:
            operators.extend(
                probe_triangles(args.operator == "cuequivariance", dtype, device)
            )

    print(
        json.dumps(
            {
                "model_import_ok": True,
                "model_import_origin": str(origin),
                "requested_operator": args.operator,
                "platform": device.platform,
                "device_kind": device.device_kind,
                "compute_capability": getattr(device, "compute_capability", None),
                "local_hardware_id": device.local_hardware_id,
                "packages": runtime_versions(),
                "operators": operators,
                "seconds": time.monotonic() - started,
            }
            | ({"device": allocated_device()} if args.platform == "gpu" else {}),
            allow_nan=False,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
