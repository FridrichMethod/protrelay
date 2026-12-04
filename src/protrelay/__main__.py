"""Run the ProtRelay command line as `python -m protrelay`, the controller entry of a launcher."""

import sys

from protrelay.cli import main

if __name__ == "__main__":
    sys.exit(main())
