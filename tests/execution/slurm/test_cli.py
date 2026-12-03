"""Exercise offline Kit requests through installed entry points."""

import json
import subprocess
import sys

import pytest


@pytest.fixture
def profile(tmp_path):
    directory = tmp_path / "consumer config"
    directory.mkdir()
    path = directory / "profile.json"
    path.write_text(
        json.dumps(
            {
                "site": "marlowe",
                "kit_project": "kit",
                "partition": "batch",
                "billed": True,
                "requeue": False,
                "runtime_bindings": "bindings.json",
            }
        )
    )
    return path


def invoke(command, *args, cwd):
    return subprocess.run(
        [sys.executable, "-I", "-m", *command, "dry-run", *args],
        cwd=cwd,
        capture_output=True,
        check=False,
        text=True,
    )


@pytest.mark.parametrize(
    ("command", "override"),
    [
        (["protrelay.cli", "sherlock-kit"], False),
        (["protrelay.integrations.sherlock_kit"], True),
    ],
)
def test_cli_dispatches_offline_with_explicit_profile(tmp_path, profile, command, override):
    executable = tmp_path / "fixture-kit"
    executable.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "args = sys.argv[1:]\n"
        "if args == ['--version']:\n"
        "    print('sherlock-kit 0.13.0 (test)')\n"
        "elif args == ['submit', '--help']:\n"
        "    print('shk submit [--after-corr JOBID] --after-corr, --aftercorr JOBID')\n"
        "else:\n"
        "    task = args[args.index('--task') + 1]\n"
        "    print(json.dumps(dict(schema_version=1, ok=True, action='dry_run', argv=args,\n"
        "                          spec=dict(task=task, submission_token=task))))\n"
    )
    executable.chmod(0o755)
    extra = ["--project-dir", tmp_path] if override else []
    if override:
        extra.extend(
            ["--array-count", "2", "--after-ok", "20_0", "--after-ok", "23", "--aftercorr", "21", "22"]
        )
    result = invoke(command, profile, "--shk", executable, *extra, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    response = json.loads(result.stdout)
    assert response["site"] == "marlowe"
    argv = response["reply"]["argv"]
    project_dir = tmp_path if override else profile.parent / "kit"
    assert argv[:5] == ["--site", "marlowe", "--project-dir", str(project_dir), "submit"]
    assert "--dry-run" in argv and "--no-requeue" in argv
    assert argv[argv.index("--partition") + 1] == "batch"
    if override:
        assert argv[argv.index("--array") :] == [
            "--array", "2", "--after-ok", "20_0", "23", "--after-corr", "21", "22", "--dry-run",
        ]
    else:
        assert "--array" not in argv and "--after-ok" not in argv and "--after-corr" not in argv


def test_cli_identifies_missing_bound_executable(tmp_path, profile):
    missing = tmp_path / "missing-shk"
    result = invoke(["protrelay.cli", "sherlock-kit"], profile, "--shk", missing, cwd=tmp_path)
    assert result.returncode != 0
    assert f"Unable to resolve Kit executable {missing}" in result.stderr
    assert "Traceback" not in result.stderr


def test_failed_version_probe_reports_status_and_stderr(tmp_path, profile):
    from protrelay.integrations.sherlock_kit import KitClient, KitError, SiteProfile

    executable = tmp_path / "broken-shk"
    executable.write_text(
        "#!/bin/sh\n"
        '[ "$1" = "--version" ] || exit 99\n'
        "echo 'Kit environment unavailable' >&2\n"
        "exit 42\n"
    )
    executable.chmod(0o755)
    with pytest.raises(KitError) as error:
        KitClient(SiteProfile.load(profile), executable)
    message = str(error.value)
    assert str(executable) in message and "--version" in message
    assert "42" in message and "Kit environment unavailable" in message
    result = invoke(["protrelay.cli", "sherlock-kit"], profile, "--shk", executable, cwd=tmp_path)
    assert result.returncode != 0 and message in result.stderr
    assert "Traceback" not in result.stderr


def test_missing_profile_reports_the_requested_file(tmp_path):
    path = tmp_path / "missing-profile.json"
    result = invoke(["protrelay.cli", "sherlock-kit"], path, "--shk", "missing-shk", cwd=tmp_path)
    assert result.returncode != 0
    assert str(path) in result.stderr
    assert "Traceback" not in result.stderr
