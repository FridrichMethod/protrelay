"""Pin the bytes that must not move: lock files, driver sources and adapter-written files.

``frozen_bytes.json`` holds the SHA-256 values observed with the 75cc0f72 wheel and with the
20672cd candidate; the two agree on every one, and ``legacy_differences`` lists any value on
which they do not. Adapter-written files are hashed below one fixed logical path. A new lock
directory is additive: pinned entries must stay, further ones are allowed.
"""

import json
from pathlib import Path

import pytest

SCENARIOS = sorted(json.loads((Path(__file__).parent / "frozen_bytes.json").read_text())["bytes"])
GEMMI_DEPENDENT = ("boltzgen-plain-collect", "boltzgen-controls-collect", "pxdesign-placeholder")


def test_baselines_are_recorded_as_data(frozen, probes):
    assert frozen["format"] == 1
    assert frozen["baselines"]["legacy"] == {
        "source_sha": "75cc0f72264754cf9bb6e29a8a85395b436c04ee",
        "wheel_sha256": "e9875fdb22598c0b0a6445b199d060e8f7236d3adea266047d822fee713dae00",
    }
    assert frozen["baselines"]["candidate"] == {
        "source_sha": "20672cdde065247f1a33a29699b84bb12786649d",
        "wheel_sha256": "360c4f88d63cf4b57cf7bd691fd9c5738526bb2598418631a17afeae573f3399",
    }
    assert frozen["baselines"]["legacy"]["source_sha"] == probes.LEGACY_SOURCE_SHA


def test_old_and_candidate_wheels_agree_on_every_frozen_value(frozen):
    assert frozen["legacy_differences"] == {"bytes": {}, "locks": {}, "drivers": {}}


def test_lock_files_keep_their_bytes(frozen, observation):
    pinned = frozen["locks"]
    assert len(pinned) == 12
    assert {path.rsplit("/", 1)[1] for path in pinned} == {
        "resolution.json",
        "requirements.txt",
        "conda-explicit.txt",
    }
    # Existing revisions stay byte for byte; a new revision directory is simply not pinned.
    found = observation["locks"]
    assert pinned.keys() <= found.keys(), sorted(pinned.keys() - found.keys())
    for path, digest in pinned.items():
        assert found[path] == digest, path


def test_boltzgen_driver_sources_keep_their_digests(frozen, observation):
    assert observation["drivers"] == frozen["drivers"]
    assert set(frozen["drivers"]) == {
        "_boltzgen_driver.py",
        "_boltzgen_hard.py",
        "_boltzgen_protocol.py",
    }
    # Controls embed the digests of the real driver files, so the files belong to the contract.
    embedded = observation["bytes"]["boltzgen-controls"]["embedded_adapter_sha256"]
    assert embedded == frozen["drivers"]


def test_every_pinned_scenario_is_still_observed(frozen, observation):
    assert set(frozen["bytes"]) <= set(observation["bytes"]), sorted(
        set(frozen["bytes"]) - set(observation["bytes"])
    )
    assert set(observation["bytes"]) == set(frozen["bytes"])


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_adapter_bytes_are_frozen(scenario, frozen, observation):
    """Requests, native inputs, controls and the prepared invocation of each adapter."""
    expected = frozen["bytes"][scenario]
    observed = observation["bytes"][scenario]
    if scenario in GEMMI_DEPENDENT:
        # The structure writer sets these bytes; the exact check is test_placeholder_bytes.
        expected = {k: v for k, v in expected.items() if k != "derived"}
        observed = {k: v for k, v in observed.items() if k != "derived"}
    assert observed == expected


@pytest.mark.parametrize("scenario", GEMMI_DEPENDENT)
def test_placeholder_bytes(scenario, frozen, observation):
    recorded = frozen["environment"]["gemmi"]
    installed = observation["versions"]["gemmi"]
    if recorded != installed:
        pytest.skip(
            f"gemmi {installed} writes mmCIF differently from the recorded {recorded}; the "
            "receipt without structure digests is still pinned by test_adapter_bytes_are_frozen"
        )
    assert observation["bytes"][scenario]["derived"] == frozen["bytes"][scenario]["derived"]


def test_placeholder_receipt_names_the_native_structure_digest(frozen):
    """The receipt records digests of the bytes it describes, so those bytes are pinned too."""
    derived = frozen["bytes"]["boltzgen-plain-collect"]["derived"]
    assert set(derived) == {"backbone-placeholder.cif", "placeholder.json"}


def test_observation_is_independent_of_the_fixture_root(probes, observation, tmp_path):
    deeper = tmp_path / "a" / "much" / "deeper" / "root" / "fixture"
    again = probes.run_observation(None, deeper)
    assert again["bytes"] == observation["bytes"]
    assert again["locks"] == observation["locks"]
