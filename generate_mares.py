"""Keep the Python MAR build entry point backed by the shared model registry."""

import sys

from utils.legacy import main

if __name__ == "__main__":
    sys.argv.insert(1, "build")
    main()
