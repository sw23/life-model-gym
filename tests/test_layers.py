# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""The package's layers. A layer imports itself and the ones before it in :data:`ORDER`, never one after, wherever the
import is written (a late import inside a function counts)."""

import ast
import subprocess
import sys
import unittest

from life_model_gym.paths import PACKAGE, REPO

ORDER = (
    "paths",
    "guards",
    "actions",
    "reward",
    "households",
    "envs",
    "oracle",
    "baselines",
    "intake",
    "train",
    "eval",
    "intake_lab",
)
#: Training libraries, loaded only when a neural policy is trained or played.
HEAVY = ("torch", "stable_baselines3")


def _imports(path):
    """``(line, dotted module)`` of every import of this package in the file at ``path``."""
    package = ("life_model_gym", *path.relative_to(PACKAGE).parent.parts)
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom):
            base = package[: len(package) - node.level + 1] if node.level else ()
            module = ".".join((*base, *((node.module,) if node.module else ())))
            for alias in node.names:
                yield node.lineno, f"{module}.{alias.name}"


class TestLayers(unittest.TestCase):
    def test_a_layer_never_imports_a_later_one(self):
        wrong = []
        for path in sorted(PACKAGE.rglob("*.py")):
            layer = path.relative_to(PACKAGE).parts[0].removesuffix(".py")
            if layer == "__init__":
                continue
            for line, module in _imports(path):
                parts = module.split(".")
                if parts[0] == "life_model_gym" and ORDER.index(parts[1]) > ORDER.index(layer):
                    wrong.append(f"{path.relative_to(REPO)}:{line} imports {module}")
        self.assertEqual(wrong, [])

    def test_everything_but_the_trainer_loads_no_training_library(self):
        code = (
            "import sys, life_model_gym.baselines.adviser.advise, life_model_gym.envs.levers.catalogue, "
            f"life_model_gym.eval.policy_eval; print([m for m in {HEAVY!r} if m in sys.modules])"
        )
        run = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, check=True)
        self.assertEqual(run.stdout.strip(), "[]")


if __name__ == "__main__":
    unittest.main()
