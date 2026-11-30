"""Compatibility entry point for the standalone six-camera demo command."""

import sys

from nrsfm_pose.cli import main


if __name__ == "__main__":
    sys.argv = [sys.argv[0], "prepare-demo", *sys.argv[1:]]
    main()
