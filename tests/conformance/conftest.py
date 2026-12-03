"""Record invocations and results from the current adapter fixture matrix."""

import pytest

from protrelay import tools


class Recording:
    """An adapter module that keeps every invocation it prepared and every result it read."""

    def __init__(self, label, module, log):
        self._label, self._module, self._log = label, module, log

    def prepare(self, spec, workdir):
        invocation = self._module.prepare(spec, workdir)
        self._log.setdefault(self._label, {"prepared": [], "collected": []})["prepared"].append(
            invocation
        )
        return invocation

    def collect(self, invocation, member_id):
        result = self._module.collect(invocation, member_id)
        self._log.setdefault(self._label, {"prepared": [], "collected": []})["collected"].append(
            (invocation, result)
        )
        return result

    def __getattr__(self, key):
        return getattr(self._module, key)


@pytest.fixture(scope="session")
def recorded(adapter_scenarios, tmp_path_factory):
    """All fixture invocations and (invocation, result) pairs, by label."""
    log = {}

    def record(label):
        return Recording(label, tools.adapter(label), log)

    adapter_scenarios.run(tmp_path_factory.mktemp("conformance"), record)
    return log
