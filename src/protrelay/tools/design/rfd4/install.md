# rfd4 native installation

Use the locked RFD4-Proteina source and its matching autoencoder and model bundle. Install with the Python and build requirements of that revision. Complete the AtomWorks CCD mirror for the requested chemistry and bind bundle_dir, source_dir and ccd_mirror_path. The model bundle and its terms are separate from the source license.

Check out the upstream source at the source.sha of the registered lock.json revision you intend to run (protrelay install TOOL lists them) and follow the instructions bundled with that revision. Select a host executable, venv or Conda prefix providing that interpreter, or an Apptainer image containing it. Pass host installation paths through the runtime binding. The CPU distribution contains neither model weights nor the upstream program.

[Upstream installation and license](https://github.com/RosettaCommons/RFD4-Proteina/tree/834392d06fd78883edb2b4ef358abdbbc39f3dd6)
