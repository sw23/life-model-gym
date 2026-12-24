# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""``python -m life_model_gym.intake FILE``: from a written description of a household to advice, on this machine."""

import sys

from .session import main

if __name__ == "__main__":
    sys.exit(main())
