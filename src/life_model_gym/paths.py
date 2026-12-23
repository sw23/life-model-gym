# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Where local files go: datasets, checkpoints and scratch reports, all git-ignored but the sample dataset.

They sit at the root of the checkout, or in the working directory when the package is installed without one."""

from pathlib import Path

__all__ = ["CHECKPOINTS", "DATA", "PACKAGE", "REPO", "REPORTS"]

PACKAGE = Path(__file__).resolve().parent
_CHECKOUT = PACKAGE.parents[1]
REPO = _CHECKOUT if (_CHECKOUT / "pyproject.toml").is_file() else Path.cwd()
DATA = REPO / "data"
CHECKPOINTS = REPO / "checkpoints"
REPORTS = REPO / "reports" / "tmp"
