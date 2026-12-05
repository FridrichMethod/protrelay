"""Templated Protenix requests against a runtime root that cannot be written, as in a container."""

import errno
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from protrelay.contracts import Component, Molecule
from protrelay.runtime.native._loader import load
from protrelay.tools.fold import protenix

needs_permissions = pytest.mark.skipif(
    os.geteuid() == 0, reason="Permission bits do not restrict root"
)

ASSETS = (
    "checkpoint/protenix-v2.pt",
    "common/components.cif",
    "common/components.cif.rdkit_mol.pkl",
    "common/clusters-by-entity-40.txt",
    "common/obsolete_release_date.csv",
    "common/obsolete_to_successor.json",
    "common/release_date_cache.json",
)
SEQUENCE = "ACDEFG"


@pytest.fixture
def root(tmp_path):
    root = tmp_path / "assets"
    for name in ASSETS:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("asset")
    yield root
    root.chmod(0o755)


def namespace(value):
    if not isinstance(value, dict):
        return value
    return SimpleNamespace(**{key: namespace(item) for key, item in value.items()})


def parse_configs(configs, arg_str, fill_required_with_null):
    tokens = arg_str.split()
    for key, value in zip(tokens[::2], tokens[1::2], strict=True):
        *parents, leaf = key.removeprefix("--").split(".")
        node = configs
        for parent in parents:
            node = node.setdefault(parent, {})
        node[leaf] = {"true": True, "false": False}.get(value, value)
    return namespace(configs)


class Denoiser:
    def register_forward_pre_hook(self, hook, with_kwargs):
        self.hook = hook
        return SimpleNamespace(remove=lambda: None)


class Runner:
    def __init__(self, configs):
        self.configs = configs
        self.model = SimpleNamespace(diffusion_module=Denoiser())
        self.dumper = SimpleNamespace(dump=lambda **kwargs: None)

    def init_basics(self):
        pass

    def init_dumper(self, **kwargs):
        pass

    def update_model_configs(self, configs):
        pass

    def predict(self, data):
        denoiser = self.model.diffusion_module
        denoiser.hook(denoiser, (), {"x_noisy": SimpleNamespace(shape=(1, 6, 3))})
        return {"coordinate": None}


class Native:
    """The parts of the vendor runner that the resident calls.

    `get_inference_dataloader` keeps the filesystem behavior of `InferenceDataset` at the
    locked revision: a templated dataset calls makedirs on its mmCIF directory when it is
    built, and the template featurizer holds that path until the item has been read.
    """

    DIST_WRAPPER = SimpleNamespace(world_size=1)
    InferenceRunner = Runner
    parse_configs = staticmethod(parse_configs)

    def __init__(self, library):
        self.configs_base = {}
        self.model_configs = {"protenix-v2": {}}
        self.inference_configs = {"deterministic": False}
        self.data_configs = {"template": {"prot_template_mmcif_dir": str(library)}}
        self.libraries = []
        self.failure = None

    def update_gpu_compatible_configs(self, configs):
        return configs

    def update_inference_configs(self, configs, n_token):
        return configs

    def seed_everything(self, seed, deterministic):
        pass

    def fix_cterminal_carboxyl_oxygens(self, coordinate, atom_array):
        return coordinate

    def get_inference_dataloader(self, configs):
        library = Path(configs.data.template.prot_template_mmcif_dir)
        if configs.use_template:
            os.makedirs(library, exist_ok=True)
        native = self
        data = {
            "N_token": SimpleNamespace(item=lambda: len(SEQUENCE)),
            "sample_name": "templated",
            "entity_poly_type": {},
            "input_feature_dict": {},
        }

        class Loader:
            dataset = (None,)

            def __iter__(self):
                if configs.use_template:
                    native.libraries.append((library, library.is_dir() and os.listdir(library)))
                if native.failure:
                    raise native.failure
                yield [(data, None, "")]

        return Loader()


def adapter_for(monkeypatch, tmp_path, root, template_suffix):
    """Prepare a request through the public adapter and load its resident on fake modules."""
    spec = {
        "molecule": Molecule((Component("A", "protein", SEQUENCE, "enzyme"),)).to_dict(),
        "seed": 5,
        "settings": {"use_kernels": False, "dtype": "fp32"},
        "runtime": {"runtime_root": str(root), "source_dir": str(tmp_path / "source")},
    }
    if template_suffix:
        template = tmp_path / ("template" + template_suffix)
        template.write_text(
            json.dumps(
                [
                    {
                        "mmcif": "data_t",
                        "queryIndices": list(range(len(SEQUENCE))),
                        "templateIndices": list(range(len(SEQUENCE))),
                    }
                ]
            )
        )
        spec["templates"] = {"A": str(template)}
    invocation = protenix.prepare(spec, tmp_path / "work")
    resident = invocation.settings["resident"]
    module = load(resident["module"], name="_protrelay_protenix_template_test")

    native = Native(root / "mmcif")
    cuda = SimpleNamespace(
        is_available=lambda: True, device_count=lambda: 1, synchronize=lambda: None
    )
    monkeypatch.setitem(sys.modules, "runner.inference", native)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    monkeypatch.setattr(sys, "path", list(sys.path))
    for name in ("PROTENIX_ROOT_DIR", "LAYERNORM_TYPE", "TORCH_EXTENSIONS_DIR"):
        monkeypatch.setenv(name, "")
    return module.Adapter(resident["request"]), resident["request"], native


@needs_permissions
def test_embedded_templates_predict_from_a_read_only_runtime_root(monkeypatch, tmp_path, root):
    root.chmod(0o555)
    adapter, request, native = adapter_for(monkeypatch, tmp_path, root, ".json")

    assert adapter.predict(request)["effective_dtype"] == "fp32"
    assert adapter.predict(request)["effective_dtype"] == "fp32"

    assert [listing for _, listing in native.libraries] == [[], []]
    assert not any(library.is_relative_to(root) for library, _ in native.libraries)
    assert not any(library.exists() for library, _ in native.libraries)
    # The request and the recorded runner configuration keep the registered path.
    for configs in (adapter.configs, adapter.runner.configs):
        assert configs.data.template.prot_template_mmcif_dir == str(root / "mmcif")
    assert not (root / "mmcif").exists()


def test_embedded_templates_predict_from_a_read_only_mount(monkeypatch, tmp_path, root):
    # A read-only bind or image mount reports EROFS where permission bits report EACCES.
    adapter, request, native = adapter_for(monkeypatch, tmp_path, root, ".json")
    makedirs = os.makedirs

    def mounted(path, *args, **kwargs):
        if Path(path).is_relative_to(root):
            raise OSError(errno.EROFS, "Read-only file system", str(path))
        makedirs(path, *args, **kwargs)

    monkeypatch.setattr(os, "makedirs", mounted)
    adapter.predict(request)

    ((library, listing),) = native.libraries
    assert listing == [] and not library.is_relative_to(root)


def test_other_library_errors_are_not_hidden(monkeypatch, tmp_path, root):
    (root / "mmcif").write_text("not a directory")
    adapter, request, native = adapter_for(monkeypatch, tmp_path, root, ".json")

    with pytest.raises(FileExistsError):
        adapter.predict(request)

    assert native.libraries == []


@needs_permissions
def test_failed_featurization_removes_the_temporary_directory(monkeypatch, tmp_path, root):
    root.chmod(0o555)
    adapter, request, native = adapter_for(monkeypatch, tmp_path, root, ".json")
    native.failure = OSError("featurization failed")

    with pytest.raises(OSError, match="featurization failed"):
        adapter.predict(request)

    ((library, _),) = native.libraries
    assert not library.is_relative_to(root) and not library.exists()


@needs_permissions
@pytest.mark.parametrize("suffix", [".a3m", ".hhr"])
def test_search_alignments_are_refused_without_a_library(monkeypatch, tmp_path, root, suffix):
    # They read structures from the library: an empty one would drop their hits silently.
    root.chmod(0o555)
    adapter, request, native = adapter_for(monkeypatch, tmp_path, root, suffix)

    with pytest.raises(RuntimeError, match="mmCIF library"):
        adapter.predict(request)

    assert native.libraries == []


@needs_permissions
@pytest.mark.parametrize("suffix", [".json", ".a3m"])
def test_a_read_only_library_that_exists_is_used(monkeypatch, tmp_path, root, suffix):
    library = root / "mmcif"
    library.mkdir()
    (library / "1abc.cif").write_text("data_1abc")
    library.chmod(0o555)
    root.chmod(0o555)
    adapter, request, native = adapter_for(monkeypatch, tmp_path, root, suffix)
    try:
        adapter.predict(request)
    finally:
        library.chmod(0o755)

    assert native.libraries == [(library, ["1abc.cif"])]


def test_a_writable_runtime_root_keeps_the_native_library(monkeypatch, tmp_path, root):
    adapter, request, native = adapter_for(monkeypatch, tmp_path, root, ".a3m")

    adapter.predict(request)

    assert native.libraries == [(root / "mmcif", [])]
    assert (root / "mmcif").is_dir()


@needs_permissions
def test_untemplated_requests_leave_the_library_alone(monkeypatch, tmp_path, root):
    root.chmod(0o555)
    adapter, request, native = adapter_for(monkeypatch, tmp_path, root, None)

    adapter.predict(request)

    assert native.libraries == []
    assert adapter.runner.configs.data.template.prot_template_mmcif_dir == str(root / "mmcif")
