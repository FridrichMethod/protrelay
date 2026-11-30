"""Terminate a native process group when its launching worker disappears."""

from __future__ import annotations

import json
import os
import select
import signal
import subprocess
import sys


def supervise(lease: int, environment_fd: int, argv: list[str]) -> int:
    # This supervisor starts a new session; its child inherits the process
    # group so a dead worker's lease closes over native grandchildren as well.
    # Popen defaults to close_fds, keeping the lease outside native programs.
    with os.fdopen(environment_fd, "r") as stream:
        env = json.load(stream)
    process = subprocess.Popen(argv, env=env)
    with os.fdopen(lease, "rb", buffering=0) as stream:
        while process.poll() is None:
            ready, _, _ = select.select([stream], [], [], 0.05)
            if ready and not stream.read(1):
                os.killpg(os.getpgrp(), signal.SIGKILL)
    return process.returncode if process.returncode >= 0 else 128 - process.returncode


if __name__ == "__main__":
    raise SystemExit(supervise(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3:]))
