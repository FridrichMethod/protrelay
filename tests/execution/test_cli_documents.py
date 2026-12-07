"""The command line reads the files it is given with the strict wire parser.

``json.loads`` keeps the last of two equal members, so ``protrelay preflight`` on a shard that
names its protocol twice judged only the second one while the worker, which reads the same file
with the strict loader, refuses it. ``preflight``, ``prepare`` and ``collect`` read the shard,
the binding, the specification and the invocation through ``wire.parse``.
"""

import json
import subprocess
import sys

import pytest

from protrelay.cli import main
from protrelay.contracts import WireError

SHARD = {
    "schema_version": 2,
    "kind": "shard",
    "shard_id": "s",
    "tool": "colabfold",
    "protocol": {"mode": "query-only"},
    "members": [
        {
            "member_id": "m",
            "spec": {"mode": "query-only", "chains": [{"id": "A", "sequence": "AGT"}]},
        }
    ],
    "requirements": {"size": 1, "stageable_sites": ["local"]},
    "output_dir": "/tmp/x",
    "timeout": 60,
}
SPEC = {"mode": "query-only", "chains": [{"id": "A", "sequence": "AGT"}]}


def duplicated(document, old, new):
    """The JSON text of ``document`` with the text ``old`` replaced by ``new`` once."""
    text = json.dumps(document)
    assert old in text
    return text.replace(old, new, 1)


def preflight(tmp_path, capsys, shard_text, binding_text=None):
    shard = tmp_path / "shard.json"
    shard.write_text(shard_text)
    argv = ["preflight", str(shard)]
    if binding_text is not None:
        binding = tmp_path / "binding.json"
        binding.write_text(binding_text)
        argv += ["--binding", str(binding)]
    status = main(argv)
    return status, json.loads(capsys.readouterr().out)


def errors(found):
    return [row for row in found if row["severity"] == "error"]


def test_preflight_still_reads_a_valid_shard(tmp_path, capsys):
    status, found = preflight(tmp_path, capsys, json.dumps(SHARD))
    assert status == 0 and not errors(found)
    assert [row["code"] for row in found][-6:] == ["not_checked"] * 6


@pytest.mark.parametrize(
    ("old", "new", "member"),
    [
        ('"protocol": {"mode": "query-only"}', None, "protocol"),
        ('"tool": "colabfold"', '"tool": "nope", "tool": "colabfold"', "tool"),
        ('"timeout": 60', '"timeout": 60, "timeout": 60', "timeout"),
        ('"sequence": "AGT"', '"sequence": "A1T", "sequence": "AGT"', "sequence"),
    ],
    ids=["protocol", "tool", "equal-values", "inside-member-spec"],
)
def test_preflight_reports_a_repeated_shard_member_as_a_schema_error(
    tmp_path, capsys, old, new, member
):
    if new is None:
        new = '"protocol": {"dtype": "bf16"}, ' + old
    status, found = preflight(tmp_path, capsys, duplicated(SHARD, old, new))
    assert status == 1
    (error,) = errors(found)
    assert (error["code"], error["subject"]) == ("schema", "shard")
    assert f"field {member}: duplicate member" in error["message"]
    # The report keeps the shape of every preflight: the checks it could not make end it.
    assert [row["code"] for row in found][-6:] == ["not_checked"] * 6


def test_preflight_reports_a_shard_that_is_not_json_as_a_schema_error(tmp_path, capsys):
    status, found = preflight(tmp_path, capsys, '{"schema_version": 1,')
    assert status == 1
    (error,) = errors(found)
    assert (error["code"], error["subject"]) == ("schema", "shard")
    assert "not JSON" in error["message"]


def test_preflight_reports_a_repeated_binding_member_as_a_binding_error(tmp_path, capsys):
    binding = {"kind": "executable", "entrypoint": "/bin/true"}
    status, found = preflight(tmp_path, capsys, json.dumps(SHARD), json.dumps(binding))
    assert not [row for row in errors(found) if row["code"] == "schema"]
    status, found = preflight(
        tmp_path,
        capsys,
        json.dumps(SHARD),
        duplicated(binding, '"kind": "executable"', '"kind": "container", "kind": "executable"'),
    )
    assert status == 1
    (error,) = errors(found)
    assert (error["code"], error["subject"]) == ("binding", "binding")
    assert "field kind: duplicate member" in error["message"]


def test_preflight_matches_the_worker_on_the_same_bytes(tmp_path, capsys):
    from protrelay.execution.worker import members_of

    text = duplicated(
        SHARD,
        '"protocol": {"mode": "query-only"}',
        '"protocol": {"dtype": "bf16"}, "protocol": {"mode": "query-only"}',
    )
    with pytest.raises(WireError, match="field protocol: duplicate member"):
        from protrelay.contracts import wire

        members_of(wire.loads(text, "shard"))
    status, found = preflight(tmp_path, capsys, text)
    assert status == 1 and "field protocol: duplicate member" in errors(found)[0]["message"]


def test_prepare_refuses_a_repeated_specification_member_and_writes_nothing(tmp_path, capsys):
    good = tmp_path / "good.json"
    good.write_text(json.dumps(SPEC))
    assert main(["prepare", "colabfold", str(good), "--workdir", str(tmp_path / "ok")]) is None
    assert json.loads(capsys.readouterr().out)["tool"] == "colabfold"
    # The first value is not a sequence; the last would be, and was the one prepare used.
    bad = tmp_path / "bad.json"
    bad.write_text(duplicated(SPEC, '"sequence": "AGT"', '"sequence": "A1T", "sequence": "AGT"'))
    work = tmp_path / "refused"
    with pytest.raises(SystemExit, match="spec file .*spec: field sequence: duplicate member"):
        main(["prepare", "colabfold", str(bad), "--workdir", str(work)])
    assert not work.exists()
    # Equal values in different members are no repeated member.
    twice = tmp_path / "twice.json"
    twice.write_text(
        json.dumps(
            SPEC | {"chains": [{"id": "A", "sequence": "AGT"}, {"id": "B", "sequence": "AGT"}]}
        )
    )
    assert main(["prepare", "colabfold", str(twice), "--workdir", str(tmp_path / "t")]) is None


def test_collect_refuses_a_repeated_invocation_member(tmp_path, capsys):
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(SPEC))
    main(["prepare", "colabfold", str(spec), "--workdir", str(tmp_path / "w")])
    prepared = capsys.readouterr().out
    good = tmp_path / "good.json"
    good.write_text(prepared)
    assert main(["collect", "colabfold", str(good), "--member", "m"]) is None
    assert json.loads(capsys.readouterr().out)["state"] == "missing"
    # The first `tool` names another adapter, which `collect` would refuse; the last was used.
    bad = tmp_path / "bad.json"
    assert '"tool": "colabfold"' in prepared
    bad.write_text(
        prepared.replace('"tool": "colabfold"', '"tool": "boltz", "tool": "colabfold"', 1)
    )
    with pytest.raises(SystemExit, match="invocation file .*invocation: field tool: duplicate"):
        main(["collect", "colabfold", str(bad), "--member", "m"])
    capsys.readouterr()


def test_the_exit_status_of_a_refused_file_is_the_one_of_an_unreadable_file(tmp_path):
    """A refused file still ends the command with status 1 and the error on stderr."""
    spec = tmp_path / "spec.json"
    spec.write_text(duplicated(SPEC, '"mode": "query-only"', '"mode": "x", "mode": "query-only"'))
    run = [sys.executable, "-I", "-m", "protrelay.cli"]
    done = subprocess.run(
        [*run, "prepare", "colabfold", str(spec), "--workdir", str(tmp_path / "w")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 1 and done.stdout == ""
    assert "duplicate member" in done.stderr


# -- Files that are not text, and files that are not there --------------------------------------


def run_cli(*argv):
    return subprocess.run(
        [sys.executable, "-I", "-m", "protrelay.cli", *argv],
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(
    "data", [b'{"shard_id": "\xff"}', '{"a": 1}'.encode("utf-16")], ids=["invalid-utf8", "utf-16"]
)
def test_preflight_reports_bytes_that_are_no_text_as_a_located_schema_error(tmp_path, capsys, data):
    shard = tmp_path / "shard.json"
    shard.write_bytes(data)
    status = main(["preflight", str(shard)])
    found = json.loads(capsys.readouterr().out)
    assert status == 1
    (error,) = errors(found)
    assert (error["code"], error["subject"]) == ("schema", "shard")
    assert "field <document>: not JSON: undecodable bytes" in error["message"]
    assert [row["code"] for row in found][-6:] == ["not_checked"] * 6
    good = tmp_path / "good.json"
    good.write_text(json.dumps(SHARD))
    binding = tmp_path / "binding.json"
    binding.write_bytes(data)
    status = main(["preflight", str(good), "--binding", str(binding)])
    found = json.loads(capsys.readouterr().out)
    (error,) = errors(found)
    assert (status, error["code"], error["subject"]) == (1, "binding", "binding")
    assert "undecodable bytes" in error["message"]


def worker_argv(path):
    return ["worker", str(path)]


def prepare_argv(path, tmp_path):
    return ["prepare", "colabfold", str(path), "--workdir", str(tmp_path / "w")]


def collect_argv(path, tmp_path):
    return ["collect", "colabfold", str(path), "--member", "m"]


COMMANDS = pytest.mark.parametrize(
    ("noun", "build"),
    [("shard", lambda p, t: worker_argv(p)), ("spec", prepare_argv), ("invocation", collect_argv)],
    ids=["worker", "prepare", "collect"],
)


@COMMANDS
@pytest.mark.parametrize(
    ("data", "reason"),
    [
        (b'{"mode": "\xff"}', "not JSON: undecodable bytes"),
        ('{"a": 1}'.encode("utf-16"), "not JSON: undecodable bytes"),
        (b'{"mode": ', "not JSON: "),
        (b'{"mode": 1, "mode": 2}', "duplicate member"),
    ],
    ids=["invalid-utf8", "utf-16", "truncated", "repeated-member"],
)
def test_a_document_that_is_not_readable_json_is_one_line_with_status_one(
    tmp_path, noun, build, data, reason
):
    bad = tmp_path / "bad.json"
    bad.write_bytes(data)
    done = run_cli(*build(bad, tmp_path))
    assert done.returncode == 1 and done.stdout == ""
    (line,) = done.stderr.strip().splitlines()
    assert line.startswith(f"protrelay: the {noun} file {bad} is not valid: {noun}: ")
    assert f"field <document>: {reason}" in line or f"field mode: {reason}" in line
    assert "(version" not in line and "Traceback" not in done.stderr
    assert not (tmp_path / "w").exists()
    with pytest.raises(SystemExit, match=f"the {noun} file"):
        main(build(bad, tmp_path))


def test_a_shard_its_tool_refuses_is_one_line_before_the_worker_lifecycle(tmp_path):
    members = [{"member_id": "m"}]
    unit = {"members": members, "seed": 5, "batch_size": 1}
    shard = tmp_path / "shard.json"
    shard.write_text(
        json.dumps(SHARD | {"members": members, "unit_spec": unit, "local_lifecycle": True})
    )
    done = run_cli("worker", str(shard))
    refusal = (
        f"protrelay: the shard file {shard} is not valid: shard (version 2): "
        "field unit_spec: colabfold runs no ordered units"
    )
    assert done.returncode == 1 and done.stdout == ""
    assert done.stderr.strip().splitlines() == [refusal]
    assert not (tmp_path / "worker.json").exists()


@COMMANDS
def test_a_directory_where_a_file_is_expected_is_one_line_with_status_one(tmp_path, noun, build):
    done = run_cli(*build(tmp_path, tmp_path))
    assert done.returncode == 1 and done.stdout == ""
    assert done.stderr.strip().splitlines() == [
        f"protrelay: cannot read the {noun} file {tmp_path}: Is a directory"
    ]


@pytest.mark.parametrize(
    ("noun", "argv"),
    [
        ("shard", ["worker", "{missing}"]),
        ("shard", ["preflight", "{missing}"]),
        ("spec", ["prepare", "colabfold", "{missing}", "--workdir", "{work}"]),
        ("invocation", ["collect", "colabfold", "{missing}", "--member", "m"]),
    ],
    ids=["worker", "preflight", "prepare", "collect"],
)
def test_a_file_that_is_not_there_is_one_line_with_status_one(tmp_path, noun, argv):
    values = {"missing": str(tmp_path / "absent.json"), "work": str(tmp_path / "w")}
    done = run_cli(*[a.format(**values) for a in argv])
    assert done.returncode == 1 and done.stdout == ""
    assert done.stderr.strip().splitlines() == [
        f"protrelay: cannot read the {noun} file {values['missing']}: No such file or directory"
    ]
    assert not (tmp_path / "w").exists()
