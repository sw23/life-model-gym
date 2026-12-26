# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""The fine-tuned extractor at run time: a trained adapter, checked against its manifest and merged into the base model.

Everything is read from this machine: the base model from the local cache, the adapter from ``checkpoints/intake/``
(git-ignored). An adapter whose manifest does not match this code (the base model, the prompts, the form or the
description version) is refused before anything is loaded. Training one is :mod:`life_model_gym.intake_lab.finetune`.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any

from life_model_gym.guards import require_synthetic_source
from life_model_gym.paths import CHECKPOINTS as ALL_CHECKPOINTS

from . import model_extractor as mx
from .form import FORM_VERSION
from .names import DESCRIBE_VERSION

__all__ = [
    "BASE_MODEL",
    "CHECKPOINTS",
    "MANIFEST",
    "MANIFEST_VERSION",
    "SELECTED",
    "AdapterMismatch",
    "FineTunedModel",
    "finetuned_extractor",
    "prompts_sha256",
    "read_manifest",
    "verify_manifest",
]

#: The base model (Apache License 2.0, as read from the cached ``LICENSE``).
BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
#: Where adapters go (``checkpoints/`` is git-ignored).
CHECKPOINTS = ALL_CHECKPOINTS / "intake"
#: The adapter the named extractor loads.
SELECTED = CHECKPOINTS / "selected"
MANIFEST = "manifest.json"
MANIFEST_VERSION = 1


class AdapterMismatch(ValueError):
    """An adapter's manifest does not match the code it is loaded into (nothing is loaded)."""


def prompts_sha256(version: int) -> str:
    """A hash of every prompt text of a prompt version: the system prompt, and each section's question, gate
    and answer start. An adapter trained on other prompts is refused."""
    parts = [mx.system_prompt(version)]
    for s in mx.sections(version):
        parts += [s.name, mx.question_text(s), mx.gate_text(s), mx.answer_start(s), str(s.max_new_tokens)]
    return hashlib.sha256("\n\x00".join(parts).encode("utf-8")).hexdigest()


def read_manifest(adapter_dir: str | os.PathLike) -> dict[str, Any]:
    path = require_synthetic_source(adapter_dir) / MANIFEST
    if not path.is_file():
        raise AdapterMismatch(f"{path.parent} has no {MANIFEST}: an adapter is loaded only with its manifest")
    return json.loads(path.read_text(encoding="utf-8"))


def verify_manifest(manifest: dict[str, Any], *, prompt_version: int | None = None) -> None:
    """Raise :class:`AdapterMismatch` unless the manifest matches this code: the base model, the prompt version
    (``prompt_version`` when given) and the hash of its prompts, the form and describe versions."""
    problems = []
    if manifest.get("base_model") != BASE_MODEL:
        problems.append(f"base model {manifest.get('base_model')!r}, expected {BASE_MODEL!r}")
    version = manifest.get("prompt_version")
    if version not in mx.PROMPT_VERSIONS:
        problems.append(f"unknown prompt version {version!r}")
    elif prompt_version is not None and version != prompt_version:
        problems.append(f"prompt version {version}, asked for {prompt_version}")
    elif manifest.get("prompts_sha256") != prompts_sha256(version):
        problems.append(f"the prompts of version {version} have changed since the adapter was trained")
    if manifest.get("form_version") != FORM_VERSION:
        problems.append(f"form version {manifest.get('form_version')!r}, this code has {FORM_VERSION}")
    if manifest.get("describe_version") != DESCRIBE_VERSION:
        problems.append(f"describe version {manifest.get('describe_version')!r}, this code has {DESCRIBE_VERSION}")
    if problems:
        raise AdapterMismatch("adapter refused: " + "; ".join(problems))


class FineTunedModel(mx.LocalModel):
    """The base model with a trained adapter merged in, loaded from the local cache and the adapter's directory
    only. The manifest is checked before anything is loaded (:func:`verify_manifest`)."""

    def __init__(
        self,
        adapter_dir: str | os.PathLike,
        *,
        prompt_version: int | None = None,
        device: str | None = None,
        dtype: str | None = None,
    ):
        self.adapter_dir = require_synthetic_source(adapter_dir)
        self.manifest = read_manifest(self.adapter_dir)
        verify_manifest(self.manifest, prompt_version=prompt_version)
        super().__init__(self.manifest["base_model"], device=device, dtype=dtype)
        self.name = f"{self.manifest['base_model']}+{self.adapter_dir.name}"

    @property
    def prompt_version(self) -> int:
        return int(self.manifest["prompt_version"])

    def load(self) -> FineTunedModel:
        if self.model is not None:
            return self
        super().load()
        from peft import PeftModel

        merged = PeftModel.from_pretrained(self.model, str(self.adapter_dir), is_trainable=False)
        self.model = merged.merge_and_unload().eval()
        return self


def finetuned_extractor(
    adapter_dir: str | os.PathLike = SELECTED,
    *,
    grounding: bool = True,
    trust_gate: bool = False,
    gate_threshold: float = 0.95,
    device: str | None = None,
    **options: Any,
) -> mx.ModelExtractor:
    """An extractor reading with a trained adapter, in its manifest's prompt version, grounding and attribution
    on. A gated section is read when its gate is above ``gate_threshold`` (0.95, chosen on validation: as
    accurate as 0.5, with fewer invented fields). ``trust_gate`` keeps an object answered after a yes even when
    nothing in it is kept; it is off by default, measured to invent slightly more than it recovers."""
    model = FineTunedModel(adapter_dir, device=device)
    return mx.ModelExtractor(
        model,
        grounding=grounding,
        prompt_version=model.prompt_version,
        trust_gate=trust_gate,
        gate_threshold=gate_threshold,
        **options,
    )
