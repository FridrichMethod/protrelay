# boltzgen native installation

Install the locked source into its own Python environment. Bind checkpoint to the selected BoltzGen design checkpoint, folding_checkpoint to the model required during native configuration, moldir to the native molecule dataset, and cache to the local cache. The runtime disables implicit artifact downloads. The design-only endpoint skips inverse folding and configures just the native design stage.

Check out the upstream source at the source.sha of the registered lock.json revision you intend to run (protrelay install TOOL lists them) and follow the instructions bundled with that revision. Select a host executable, venv or Conda prefix providing that interpreter, or an Apptainer image containing it. Pass host installation paths through the runtime binding. The CPU distribution contains neither model weights nor the upstream program.

[Upstream installation and license](https://github.com/HannesStark/boltzgen/tree/bbf7e8ff0011620d8d3529f3b931af2d7d7fc8ce)
