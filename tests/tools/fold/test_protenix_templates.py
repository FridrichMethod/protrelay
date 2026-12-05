"""Templated Protenix requests against a runtime root that cannot be written, as in a container."""

import errno
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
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
LIGAND_TOKENS = 3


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
        self.predictions = 0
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
        self.predictions += 1
        denoiser = self.model.diffusion_module
        denoiser.hook(denoiser, (), {"x_noisy": SimpleNamespace(shape=(1, 6, 3))})
        return {"coordinate": None}


def features(job, geometry):
    """The two native features that say which chains the templates reached.

    Chains are numbered in entity order. The frame mask is (templates, tokens, tokens) and, as
    upstream builds it, pairs every two tokens that have a template backbone frame. `geometry`
    names the chains that get one; None means every chain that supplies templates, as when the
    native featurizer can use all of them.
    """
    chains = [chain for entity in job["sequences"] for chain in entity.values()]
    lengths = [len(chain["sequence"]) if "sequence" in chain else LIGAND_TOKENS for chain in chains]
    asym = np.repeat(np.arange(len(chains)), lengths)
    placed = np.zeros(len(asym), np.float32)
    for index, chain in enumerate(chains):
        (name,) = chain["id"]
        if name in geometry if geometry is not None else chain.get("templatesPath"):
            placed[asym == index] = 1
    frames = np.zeros((4, len(asym), len(asym)), np.float32)
    frames[0] = np.outer(placed, placed)
    return {"asym_id": asym, "template_backbone_frame_mask": frames}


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
        self.geometry = None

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
        (job,) = json.loads(Path(configs.input_json_path).read_text())
        inputs = features(job, self.geometry)
        data = {
            "N_token": SimpleNamespace(item=lambda: len(inputs["asym_id"])),
            "sample_name": "templated",
            "entity_poly_type": {},
            "input_feature_dict": inputs,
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


def adapter_for(
    monkeypatch, tmp_path, root, template_suffix, *, proteins=None, templated=("A",), ligand=None
):
    """Prepare a request through the public adapter and load its resident on fake modules.

    The template file only has to satisfy the adapter: the fake featurizer does not parse it,
    and `Native.geometry` states what the native one would make of it.
    """
    proteins = proteins or {"A": SEQUENCE}
    components = [
        Component(name, "protein", sequence, "enzyme" if name == "A" else name)
        for name, sequence in proteins.items()
    ]
    if ligand:
        components.append(Component("L", "ligand", ligand, "substrate"))
    spec = {
        "molecule": Molecule(tuple(components)).to_dict(),
        "seed": 5,
        "settings": {"use_kernels": False, "dtype": "fp32"},
        "runtime": {"runtime_root": str(root), "source_dir": str(tmp_path / "source")},
    }
    if template_suffix:
        spec["templates"] = {}
        for name in templated:
            indices = list(range(len(proteins[name])))
            template = tmp_path / (name + template_suffix)
            template.write_text(
                json.dumps(
                    [
                        {
                            "mmcif": "data_stand_in",
                            "queryIndices": indices,
                            "templateIndices": indices,
                        }
                    ]
                )
            )
            spec["templates"][name] = str(template)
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


@pytest.mark.parametrize("suffix", [".json", ".a3m"])
def test_templates_that_give_no_geometry_are_refused(monkeypatch, tmp_path, root, suffix):
    # The native featurizer drops a template it cannot parse or align and predicts without it.
    adapter, request, native = adapter_for(monkeypatch, tmp_path, root, suffix)
    native.geometry = set()

    with pytest.raises(RuntimeError, match=r"no template backbone geometry for chain\(s\) A:"):
        adapter.predict(request)
    assert adapter.runner.predictions == 0

    # The refusal is the request's own: the loaded model serves the next one.
    native.geometry = None
    adapter.predict(request)
    assert adapter.runner.predictions == 1


def test_every_templated_chain_needs_its_own_geometry(monkeypatch, tmp_path, root):
    adapter, request, native = adapter_for(
        monkeypatch,
        tmp_path,
        root,
        ".json",
        proteins={"A": SEQUENCE, "B": SEQUENCE, "C": SEQUENCE},
        templated=("B", "C"),
        ligand="MG",
    )
    native.geometry = {"B"}

    with pytest.raises(RuntimeError, match=r"for chain\(s\) C:"):
        adapter.predict(request)

    assert adapter.runner.predictions == 0


def test_chains_without_templates_need_no_geometry(monkeypatch, tmp_path, root):
    adapter, request, _native = adapter_for(
        monkeypatch,
        tmp_path,
        root,
        ".json",
        proteins={"A": SEQUENCE, "B": SEQUENCE},
        templated=("B",),
        ligand="MG",
    )

    adapter.predict(request)

    assert adapter.runner.predictions == 1


def test_chains_too_short_for_native_templates_need_no_geometry(monkeypatch, tmp_path, root):
    # Upstream templates only protein chains longer than four residues.
    adapter, request, native = adapter_for(
        monkeypatch,
        tmp_path,
        root,
        ".json",
        proteins={"A": SEQUENCE, "B": "ACDE", "C": "ACDEF"},
        templated=("A", "B", "C"),
    )
    native.geometry = {"A"}

    with pytest.raises(RuntimeError, match=r"for chain\(s\) C:"):
        adapter.predict(request)

    native.geometry = {"A", "C"}
    adapter.predict(request)
    assert adapter.runner.predictions == 1


NAN = math.nan
PAE_KEYS = ("chain_pair_pae_mean", "chain_pair_pae_min")
EMPTY_SETS = [[1.0, 2.0, NAN], [3.0, 4.0, NAN], [NAN, NAN, NAN]]
WRITTEN = [[1.0, 2.0, None], [3.0, 4.0, None], [None, None, None]]


def mark_undefined_chain_pair_pae(native):
    resident = Path(protenix.__file__).parent / "resident.py"
    load(resident, name="_protrelay_protenix_template_test").mark_undefined_chain_pair_pae(native)


def prediction(matrix, asym=(0, 0, 1, 2), frame=(1, 1, 1, 0)):
    """One sample in the native layout: chain 2 is a single atom without a frame."""
    return {
        "summary_confidence": [{key: np.array(matrix) for key in PAE_KEYS}],
        "full_data": [{"token_asym_id": np.array(asym), "token_has_frame": np.array(frame)}],
    }


def test_pae_entries_over_an_empty_frame_set_become_missing():
    native = prediction(EMPTY_SETS)

    mark_undefined_chain_pair_pae(native)

    (summary,) = native["summary_confidence"]
    assert [summary[key] for key in PAE_KEYS] == [WRITTEN, WRITTEN]


@pytest.mark.parametrize(
    "row, column, value",
    [(0, 0, NAN), (0, 1, math.inf), (1, 0, -1.0), (0, 2, 0.0), (2, 2, 3.0), (2, 0, math.inf)],
)
def test_any_other_pae_value_is_an_error(row, column, value):
    matrix = [list(values) for values in EMPTY_SETS]
    matrix[row][column] = value

    with pytest.raises(RuntimeError, match=rf"chain_pair_pae_mean\[{row}\]\[{column}\]"):
        mark_undefined_chain_pair_pae(prediction(matrix))


def test_a_framed_one_token_chain_is_a_defined_pair():
    # Upstream 2.0.0 writes NaN when the only framed pair of a block is its first element.
    with pytest.raises(RuntimeError, match=r"\[0\]\[0\]"):
        mark_undefined_chain_pair_pae(
            prediction([[NAN, 1.0], [1.0, 2.0]], asym=(0, 1), frame=(1, 1))
        )


def test_pae_dimensions_and_the_frame_mask_are_required():
    with pytest.raises(RuntimeError, match="3 by 3"):
        mark_undefined_chain_pair_pae(prediction([[1.0]]))
    native = prediction(EMPTY_SETS)
    del native["full_data"][0]["token_has_frame"]
    with pytest.raises(KeyError):
        mark_undefined_chain_pair_pae(native)


def test_a_summary_without_chain_pair_pae_is_left_alone():
    native = {"summary_confidence": [{"ptm": 0.5}], "full_data": [{}]}

    mark_undefined_chain_pair_pae(native)

    assert native["summary_confidence"] == [{"ptm": 0.5}]


def test_the_resident_marks_the_pae_entries_before_it_dumps(monkeypatch, tmp_path, root):
    adapter, request, _ = adapter_for(monkeypatch, tmp_path, root, None)
    dumped = []
    forward = adapter.runner.predict
    adapter.runner.predict = lambda data: {**forward(data), **prediction(EMPTY_SETS)}
    adapter.runner.dumper = SimpleNamespace(
        dump=lambda **kwargs: dumped.append(kwargs["pred_dict"]["summary_confidence"])
    )

    adapter.predict(request)

    ((summary,),) = dumped
    json.dumps(summary, allow_nan=False)
    assert summary["chain_pair_pae_min"] == WRITTEN
