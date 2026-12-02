"""Execute a finite native invocation in the bound installation."""

from __future__ import annotations

import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from protrelay.contracts import NativeInvocation, identity

from .bindings import Binding, Mount, conda_activate, environment
from .container import check_writable, sif_argv

NATIVE = Path(__file__).resolve().with_name("native")


@dataclass(frozen=True)
class Run:
    returncode: int
    stdout: str
    stderr: str
    provenance: dict[str, Any]


def _resolve(name: str, path: str) -> str:
    executable = shutil.which(name, path=path)
    if not executable:
        raise FileNotFoundError(f"Unresolved executable: {name}")
    return str(Path(executable).absolute())


def command(
    binding: Binding | dict, inv: NativeInvocation, *, additional_mounts=()
) -> list[str]:
    binding = Binding.parse(binding)
    if binding.kind == "sif":
        return sif_argv(binding, inv, additional_mounts)
    env = environment(binding)
    entry = binding.entrypoint
    if binding.kind in {"conda", "venv"}:
        entry = str(Path(binding.prefix) / "bin" / entry)
    argv = [_resolve(entry, env.get("PATH", os.defpath)), *inv.argv]
    if binding.kind == "conda" and binding.activation_hooks:
        hooks = [
            str(Path(path).resolve(strict=True)) for path in binding.activation_hooks
        ]
        # Data are positional arguments; only the declared deployment hooks are sourced.
        shell = 'set -e; n=$1; shift; for ((i=0;i<n;i++)); do source "$1"; shift; done; exec "$@"'
        return [
            _resolve("bash", env["PATH"]),
            "-c",
            shell,
            "conda-hooks",
            str(len(hooks)),
            *hooks,
            *argv,
        ]
    return conda_activate(binding, argv)


def _check_timeout(timeout):
    if (
        not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ValueError("A finite positive native timeout is required")


def _run_process(
    argv, cwd, env, timeout, stdout, stderr, progress=(), on_progress=None
):
    """Reap the process group on timeout. A resident completion renews the member deadline."""
    _check_timeout(timeout)
    with ExitStack() as logs:
        out = logs.enter_context(stdout.open("xb"))
        err = out if stderr == stdout else logs.enter_context(stderr.open("xb"))
        # Keep model-specific loader paths out of the control interpreter.
        native_env = logs.enter_context(tempfile.TemporaryFile())
        native_env.write(json.dumps(env).encode())
        native_env.seek(0)
        read_fd, write_fd = os.pipe()
        logs.callback(os.close, write_fd)
        try:
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-I",
                    "-B",
                    str(NATIVE / "supervise.py"),
                    str(read_fd),
                    str(native_env.fileno()),
                    *argv,
                ],
                cwd=cwd,
                stdout=out,
                stderr=err,
                start_new_session=True,
                pass_fds=(read_fd, native_env.fileno()),
            )
        finally:
            os.close(read_fd)
        try:
            if not progress:
                return process.wait(timeout=timeout)
            next_result = 0
            deadline = time.monotonic() + timeout
            while True:
                status = process.poll()
                while next_result < len(progress) and progress[next_result].is_file():
                    if on_progress is not None:
                        on_progress(next_result)
                    next_result += 1
                    deadline = time.monotonic() + timeout
                if status is not None:
                    return status
                if time.monotonic() >= deadline:
                    raise subprocess.TimeoutExpired(argv, timeout)
                time.sleep(min(0.05, timeout / 4))
        except BaseException:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            raise


def _tail(path: Path) -> str:
    if not path.exists():
        return ""
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 65536))
        return stream.read().decode(errors="replace")


def _provenance(binding: Binding, inv: NativeInvocation, argv):
    return {
        "binding_kind": binding.kind,
        "binding_identity": identity(asdict(binding)),
        "entrypoint": binding.entrypoint,
        "executable": argv[0],
        "resolved_entrypoint": str(Path(binding.prefix) / "bin" / binding.entrypoint)
        if binding.prefix
        else binding.entrypoint,
        "source": binding.source,
        "assets": binding.assets,
        "image_sha256": binding.image_sha256,
        "settings": {k: v for k, v in inv.settings.items() if k != "resident"},
        "requested_dtype": inv.settings.get(
            "dtype",
            inv.settings.get("resident", {})
            .get("request", {})
            .get("settings", {})
            .get("dtype"),
        ),
        "gpu_requested": binding.gpu,
        "argv": argv,
    }


def _version(binding, inv, timeout, provenance):
    if binding.version_argv:
        probe = replace(inv, argv=binding.version_argv, expected={})
        argv = command(binding, probe)
        # A version probe has no side effects beyond this bounded subprocess.
        with tempfile.TemporaryDirectory(dir=inv.cwd) as temp:
            out, err = Path(temp) / "out", Path(temp) / "err"
            try:
                code = _run_process(
                    argv, inv.cwd, environment(binding), min(10, timeout), out, err
                )
            except subprocess.TimeoutExpired:
                provenance["version_probe"] = "timeout"
                return
            provenance["version_probe_returncode"] = code
            if code == 0:
                provenance["version_output"] = (_tail(out) or _tail(err)).strip()


def _launch(binding, invocation, timeout):
    argv = command(binding, invocation)
    cwd = Path(invocation.cwd)
    with tempfile.TemporaryDirectory(dir=cwd) as temp:
        out, err = Path(temp) / "out", Path(temp) / "err"
        if "log_path" in invocation.settings:
            out = err = Path(invocation.settings["log_path"])
            if not out.is_absolute():
                raise ValueError("An explicit native log path must be absolute")
        code = _run_process(argv, cwd, environment(binding), timeout, out, err)
        provenance = _provenance(binding, invocation, argv)
        _version(binding, invocation, timeout, provenance)
        return Run(code, _tail(out), "" if err == out else _tail(err), provenance)


def launch(
    binding: Binding | dict, invocation: NativeInvocation, *, timeout: float
) -> Run:
    run = run_resident(binding, [invocation], timeout=timeout)[0]
    if run.provenance.get("refusal"):
        # A single invocation has no other member to continue with.
        raise ValueError(run.stderr)
    return run


def _key(inv):
    spec = inv.settings["resident"]
    return identity(
        [
            inv.tool,
            spec["module"],
            spec["engine"],
            spec["compatibility"],
            spec["request"].get("runtime"),
            spec["request"].get("use_kernels"),
            spec["request"].get("model"),
            {
                k: v
                for k, v in spec["request"].get("settings", {}).items()
                if k
                in {
                    "dtype",
                    "precision",
                    "num_cycles",
                    "num_steps",
                    "num_loops",
                    "num_sampling_steps",
                    "use_msa",
                    "use_template",
                    "use_potentials",
                    "recycling_steps",
                    "noise_scale",
                    "step_scale",
                }
            },
        ]
    )


def _group(binding, invocations, timeout, on_result):
    first = invocations[0]
    with tempfile.TemporaryDirectory(prefix=".protrelay-", dir=first.cwd) as location:
        directory = Path(location).absolute()
        rows = []
        for i, inv in enumerate(invocations):
            spec = inv.settings["resident"]
            request = dict(spec["request"])
            supplied = binding.runtime_assets(request.get("runtime", {}))
            if any(
                key in supplied and value != supplied[key]
                for key, value in binding.native.items()
            ):
                raise ValueError("Resident request conflicts with installation binding")
            request["runtime"] = {**supplied, **binding.native}
            if type(request.get("seed")) is not int or request["seed"] < 0:
                raise ValueError("Resident member requires a nonnegative seed")
            log_path = inv.settings.get("log_path")
            if log_path and not Path(log_path).is_absolute():
                raise ValueError("An explicit native log path must be absolute")
            rows.append(
                {
                    "module": spec["module"],
                    "engine": spec["engine"],
                    "request": request,
                    "cwd": inv.cwd,
                    "result": str(directory / f"{i}.json"),
                    "stdout": log_path or str(directory / f"{i}.out"),
                    "stderr": log_path or str(directory / f"{i}.err"),
                }
            )
        batch = directory / "batch.json"
        batch.write_text(json.dumps(rows, allow_nan=False))
        driver = replace(
            first, argv=(str(NATIVE / "resident.py"), str(batch)), expected={}
        )
        mounts = tuple(
            Mount(str(Path(inv.cwd).absolute()), str(Path(inv.cwd).absolute()), True)
            for inv in invocations
        )
        argv = command(binding, driver, additional_mounts=mounts)
        env = environment(binding)
        results = []

        def completed(index):
            row = rows[index]
            record = json.loads(Path(row["result"]).read_text())
            provenance = _provenance(binding, invocations[index], argv)
            provenance.update(resident_module=row["module"], resident=record)
            result = Run(
                0 if record["ok"] else 1,
                _tail(Path(row["stdout"])),
                _tail(Path(row["stderr"])),
                provenance,
            )
            results.append(result)
            on_result(index, result)

        try:
            status = _run_process(
                argv,
                first.cwd,
                env,
                timeout,
                directory / "out",
                directory / "err",
                progress=[Path(row["result"]) for row in rows],
                on_progress=completed,
            )
        except subprocess.TimeoutExpired:
            status = 124
        if len(results) < len(rows) and (not results or not results[-1].returncode):
            index = len(results)
            row = rows[index]
            stderr = _tail(Path(row["stderr"])) or _tail(directory / "err")
            provenance = _provenance(binding, invocations[index], argv)
            provenance["resident_module"] = row["module"]
            result = Run(
                status or 1,
                _tail(Path(row["stdout"])),
                stderr or "Native process exited without a member record",
                provenance,
            )
            results.append(result)
            on_result(index, result)
        return results


def run_resident(
    binding: Binding | dict,
    invocations: Sequence[NativeInvocation],
    *,
    timeout: float,
    on_result: Callable[[int, Run], None] | None = None,
) -> list[Run]:
    """Execute compatible consecutive members in one prefix and return records in input order."""
    _check_timeout(timeout)
    binding = Binding.parse(binding)
    observed_assets = binding.check_assets()
    observed_revision = binding.check_source()

    # A member whose working or output paths are not writable in the container view is
    # refused before launch; the other members run.
    refused = {}
    for index, inv in enumerate(invocations):
        try:
            check_writable(binding, inv)
        except ValueError as error:
            refused[index] = str(error)
    live = [i for i in range(len(invocations)) if i not in refused]
    runs = {}

    def publish(index, result):
        result.provenance["asset_digests"] = observed_assets
        result.provenance["source_revision"] = observed_revision
        runs[index] = result
        if on_result is not None:
            on_result(index, result)

    for index, reason in refused.items():
        publish(
            index,
            Run(
                1,
                "",
                reason,
                {
                    "binding_kind": binding.kind,
                    "binding_identity": identity(asdict(binding)),
                    "launched": False,
                    "refusal": "container_write_check",
                },
            ),
        )
    members = [invocations[i] for i in live]
    results = []
    while len(results) < len(members):
        start = len(results)
        first = members[start]
        if "resident" not in first.settings:
            result = _launch(binding, first, timeout)
            publish(live[start], result)
            results.append(result)
            continue
        end = start + 1
        group_key = _key(first)
        while (
            end < len(members)
            and "resident" in members[end].settings
            and _key(members[end]) == group_key
        ):
            end += 1

        def publish_member(index, result, offset=start):
            publish(live[offset + index], result)

        results.extend(_group(binding, members[start:end], timeout, publish_member))
    return [runs[i] for i in range(len(invocations))]
