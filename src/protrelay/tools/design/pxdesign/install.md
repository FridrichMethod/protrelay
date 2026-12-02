# pxdesign native installation

Build the locked PXDesign source and its pinned auxiliary sources in the Python environment identified by lock.json. Apply the listed metadata overrides when reproducing the pinned environment. Stage the PXDesign and three Protenix checkpoint files under checkpoints and bind data_dir to the CCD and cluster files consumed by its inference loader. The native model and transitive packages retain their respective terms.

Check out the upstream source at the source.sha of the registered lock.json revision you intend to run (protrelay install TOOL lists them) and follow the instructions bundled with that revision. Select a host executable, venv or Conda prefix providing that interpreter, or an Apptainer image containing it. Pass host installation paths through the runtime binding. The CPU distribution contains neither model weights nor the upstream program.

[Upstream installation and license](https://github.com/bytedance/PXDesign/tree/f788441313c84c3074fe9596ac2433f96b15c763)
