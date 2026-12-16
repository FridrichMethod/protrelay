"""Exercise offline Kit requests through installed entry points."""

import json
import os
import subprocess
import sys
import sysconfig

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
    ("command", "override", "use_env"),
    [
        (["protrelay.cli", "sherlock-kit"], False, False),
        (["protrelay.cli", "sherlock-kit"], False, True),
        (["protrelay.integrations.sherlock_kit"], True, False),
    ],
)
def test_cli_dispatches_offline_with_explicit_profile(
    tmp_path, profile, command, override, use_env, monkeypatch
):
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
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
    monkeypatch.setenv("SHK", str(executable) if use_env else "missing-kit")
    selection = [] if use_env else ["--shk", executable.name]
    result = invoke(command, profile, *selection, *extra, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    response = json.loads(result.stdout)
    assert response["kit"]["executable"] == str(executable)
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


def test_cli_identifies_missing_bound_executable(tmp_path, profile, monkeypatch):
    monkeypatch.setenv("SHK", sys.executable)
    missing = tmp_path / "missing-shk"
    result = invoke(["protrelay.cli", "sherlock-kit"], profile, "--shk", missing, cwd=tmp_path)
    assert result.returncode != 0
    assert f"Unable to resolve Kit executable {missing}" in result.stderr
    assert "Traceback" not in result.stderr


def test_client_finds_kit_and_keeps_the_selected_install(tmp_path, profile, monkeypatch):
    from protrelay.integrations.sherlock_kit import KitClient, KitError, SiteProfile

    site = SiteProfile.load(profile)
    scripts = tmp_path / "venv bin"
    scripts.mkdir()
    local = scripts / "shk"
    launcher = tmp_path / "shk"
    shared = tmp_path / "shared kit"
    for path in (local, shared):
        path.write_text("#!/bin/sh\necho 'sherlock-kit 0.17.0 (test)'\n")
        path.chmod(0o755)
    launcher.symlink_to(shared)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "venv"))
    monkeypatch.setattr(sysconfig, "get_path", lambda name: str(scripts))

    monkeypatch.setenv("SHK", "missing-kit")
    with pytest.raises(KitError, match="Unable to resolve Kit executable missing-kit"):
        KitClient(site)
    monkeypatch.setenv("SHK", str(shared))
    assert KitClient(site).executable == str(shared)
    assert KitClient(site, local).executable == str(local)
    monkeypatch.setenv("SHK", "")
    assert KitClient(site).executable == str(local)
    assert KitClient(site, "shk").executable == str(shared)
    monkeypatch.delenv("SHK")
    # A Conda environment may report the same prefix as its base interpreter.
    monkeypatch.setattr(sys, "base_prefix", sys.prefix)
    assert KitClient(site).executable == str(shared)
    (tmp_path / "venv" / "conda-meta").mkdir(parents=True)
    assert KitClient(site).executable == str(local)
    local.unlink()
    client = KitClient(site)
    launcher.unlink()
    assert client.executable == client.identity.executable == str(shared)
    with pytest.raises(KitError, match="Unable to resolve Kit executable shk"):
        KitClient(site)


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
