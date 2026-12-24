# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Fine-tuning the local model extractor with LoRA, and loading the result.

Training (:func:`train`) reads a dataset of per-question examples (:mod:`life_model_gym.intake_lab.finetune_data`),
built from ``train`` households' seeds, and fits a LoRA adapter on ``Qwen/Qwen2.5-1.5B-Instruct`` (read from the local
cache only) on the Metal (MPS) backend in bfloat16:

* **One step per household.** The description (system prompt and text, the prefix every question shares at
  inference) is encoded once, and every question of the household continues from its keys and values, in
  micro-batches with explicit positions, exactly as :class:`~life_model_gym.intake.model_extractor.LocalModel`
  answers them. The gradient flows into the shared prefix from every question.
* **Loss on the answer only**: for a gate, the one token "yes" or "no" after the question; for a section, the
  tokens after :func:`~life_model_gym.intake.model_extractor.answer_start` up to the end of the turn. Each example's
  loss is the mean over its answer tokens, and a household's loss the mean over its examples, so a one-token
  gate counts as much as a long answer.
* **Power**: the battery is read (``pmset -g batt``) every two minutes. Under 30%, or on battery power, the run
  saves a checkpoint and waits until it is on AC power and over 50%, then resumes; a stopped run resumes from its
  last checkpoint.

The adapter is saved with a **manifest** (``manifest.json``): the base model, the prompt, form and describe
versions, a hash of every prompt text, the data seeds and options with the training set's SHA-256, the
hyper-parameters and the run's cost. :class:`FineTunedModel` refuses an adapter whose manifest does not match
the code it is loaded into (another prompt version or prompt text, another form or describe version, another
base model). Adapters go under ``checkpoints/intake/`` (git-ignored).

Named extractor: :data:`qwen2_5_1_5b_lora` (the adapter in ``checkpoints/intake/selected``).
``torch``, ``transformers`` and ``peft`` are imported only when a model is trained or loaded.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import random
import re
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from life_model_gym.guards import require_synthetic_source
from life_model_gym.intake import model_extractor as mx
from life_model_gym.intake.adapter import (
    BASE_MODEL,
    CHECKPOINTS,
    MANIFEST,
    MANIFEST_VERSION,
    SELECTED,
    AdapterMismatch,
    finetuned_extractor,
    prompts_sha256,
    read_manifest,
    verify_manifest,
)
from life_model_gym.intake.form import FORM_VERSION
from life_model_gym.intake.names import DESCRIBE_VERSION
from life_model_gym.paths import REPO

from . import finetune_data as fd

# --------------------------------------------------------------------------------------------------
# Configuration and manifest
# --------------------------------------------------------------------------------------------------


@dataclass
class TrainConfig:
    """What a run trains on and how. The data are named by their seeds and options, never by a file of
    households: the dataset is rebuilt (or read from its default file, checked against its hash)."""

    households: int
    root_seed: int = 0
    phrasing: str | None = "common"
    absent_gate_share: float = 0.25
    absent_json: int = 1
    omit_rate: float = 0.12
    omit_weights: tuple[tuple[str, float], ...] = ()
    negatives: bool = False
    out_dir: str = ""
    epochs: float = 1.0
    learning_rate: float = 1.5e-4
    min_lr_ratio: float = 0.1
    schedule: str = "constant"
    snapshot_steps: tuple[int, ...] = ()
    first_household: int = 0
    init_adapter: str | None = None
    warmup_steps: int = 30
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    micro_batch_tokens: int = 1024
    order_seed: int = 0
    checkpoint_every: int = 40
    battery_every_seconds: float = 120.0
    battery_low: int = 30
    battery_resume: int = 50
    dtype: str = "bfloat16"
    device: str | None = None

    def data_options(self) -> dict[str, Any]:
        return {
            "phrasing": self.phrasing,
            "absent_gate_share": self.absent_gate_share,
            "absent_json": self.absent_json,
            "omit_rate": self.omit_rate,
            **({"omit_weights": dict(self.omit_weights)} if self.omit_weights else {}),
            **({"negatives": True} if self.negatives else {}),
        }

    def hyperparameters(self) -> dict[str, Any]:
        keep = (
            "epochs",
            "learning_rate",
            "min_lr_ratio",
            "schedule",
            "first_household",
            "init_adapter",
            "warmup_steps",
            "weight_decay",
            "max_grad_norm",
            "lora_rank",
            "lora_alpha",
            "lora_dropout",
            "target_modules",
            "micro_batch_tokens",
            "order_seed",
            "dtype",
        )
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in dataclasses.asdict(self).items() if k in keep}


def make_manifest(config: TrainConfig, data_sha256: str, training: dict[str, Any]) -> dict[str, Any]:
    return {
        "manifest_version": MANIFEST_VERSION,
        "base_model": BASE_MODEL,
        "prompt_version": fd.PROMPT_VERSION,
        "prompts_sha256": prompts_sha256(fd.PROMPT_VERSION),
        "form_version": FORM_VERSION,
        "describe_version": DESCRIBE_VERSION,
        "data_version": fd.DATA_VERSION,
        "data": {
            "split": fd.TRAIN_SPLIT,
            "root_seed": config.root_seed,
            "households": config.households,
            **config.data_options(),
            "sha256": data_sha256,
        },
        "hyperparameters": config.hyperparameters(),
        "training": training,
    }


# --------------------------------------------------------------------------------------------------
# Power
# --------------------------------------------------------------------------------------------------


def battery() -> tuple[int | None, str]:
    """The battery's charge (percent) and state (``charging``, ``discharging``, ...) from ``pmset -g batt``;
    ``(None, "")`` where it cannot be read."""
    try:
        out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=20, check=False).stdout
    except (OSError, subprocess.SubprocessError):
        return None, ""
    m = re.search(r"(\d+)%;\s*([^;]+);", out)
    return (int(m.group(1)), m.group(2).strip()) if m else (None, "")


def on_ac_power() -> bool:
    """Whether the machine is drawing from AC power (``pmset -g batt``); true where it cannot be read."""
    try:
        out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=20, check=False).stdout
    except (OSError, subprocess.SubprocessError):
        return True
    return "Battery Power" not in out


def wait_for_power(
    low: int, resume: int, log: Callable[[str], None], *, poll: float = 120.0, read=battery, ac=None
) -> float:
    """When the charge is under ``low`` (or, with ``ac``, the machine is on battery power), wait until it is on
    AC power and over ``resume``; the seconds waited."""
    charge, state = read()
    on_ac = ac() if ac is not None else True
    if (charge is None or charge >= low) and on_ac:
        return 0.0
    began = time.monotonic()
    log(f"battery {charge}% ({state}{'' if on_ac else ', on battery power'}): pausing until on AC and over {resume}%")
    while (charge is not None and charge <= resume) or not on_ac:
        time.sleep(poll)
        charge, state = read()
        on_ac = ac() if ac is not None else True
        log(f"battery {charge}% ({state})")
    return time.monotonic() - began


# --------------------------------------------------------------------------------------------------
# Tokenising the examples
# --------------------------------------------------------------------------------------------------


@dataclass
class Branch:
    """One question after the shared prefix: its tokens and which of them the loss is on (``targets[n]`` is
    the token at ``input_ids[n + 1]``'s place, predicted from position ``positions[n]``)."""

    input_ids: list[int]
    positions: list[int]
    targets: list[int]
    kind: str


@dataclass
class Household:
    prefix: list[int]
    branches: list[Branch] = field(default_factory=list)


def tokenize_record(record: dict[str, Any], local: mx.LocalModel, extractor: mx.ModelExtractor) -> Household:
    """A dataset record as token ids, in exactly the layout the extractor asks at inference."""
    by_name = {s.name: s for s in mx.sections(extractor.prompt_version)}
    before, after = local.prompt_parts(extractor.system(), extractor.prompt_prefix(record["text"]))
    house = Household(local.encode(before))
    end = local.tokenizer.convert_tokens_to_ids("<|im_end|>")
    for name, kind, answer in record["examples"]:
        section = by_name[name]
        if kind == "gate":
            ids = local.encode(mx.gate_text(section) + after)
            target = local.encode(answer)[0]
            house.branches.append(Branch(ids, [len(ids) - 1], [target], "gate"))
            continue
        start = mx.answer_start(section)
        if not answer.startswith(start):
            raise ValueError(f"answer of {name} does not start with {start!r}")
        question = local.encode(mx.question_text(section) + after) + local.encode(start)
        rest = local.encode(answer[len(start) :]) + [end]
        ids = question + rest[:-1]
        positions = list(range(len(question) - 1, len(ids)))
        house.branches.append(Branch(ids, positions, rest, "json"))
    return house


def micro_batches(branches: Sequence[Branch], budget: int) -> list[list[Branch]]:
    """Branches grouped (longest first) so that a group's rows times its longest row stay within ``budget``."""
    ordered = sorted(branches, key=lambda b: -len(b.input_ids))
    groups: list[list[Branch]] = []
    for b in ordered:
        if groups and (len(groups[-1]) + 1) * len(groups[-1][0].input_ids) <= budget:
            groups[-1].append(b)
        else:
            groups.append([b])
    return groups


# --------------------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------------------


def _lr(step: int, total: int, config: TrainConfig) -> float:
    if step < config.warmup_steps:
        return config.learning_rate * (step + 1) / config.warmup_steps
    if config.schedule == "constant":
        return config.learning_rate
    progress = (step - config.warmup_steps) / max(1, total - config.warmup_steps)
    floor = config.min_lr_ratio
    return config.learning_rate * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, progress))))


def household_loss(model, house: Household, budget: int, device: str):
    """Forward and backward for one household (the gradient accumulates in the adapter); its loss and the
    per-kind losses.

    The prefix is encoded once. Each micro-batch continues from detached copies of the prefix's keys and values
    and is back-propagated on its own (its activations freed at once); the gradients reaching those copies are
    summed and pushed through the prefix in one backward at the end. The result is the gradient of the whole
    household's loss, with one micro-batch's activations in memory at a time."""
    import torch
    import torch.nn.functional as F
    from transformers import DynamicCache

    inner = model.get_base_model()
    P = len(house.prefix)
    out = inner.model(input_ids=torch.tensor([house.prefix], device=device), use_cache=True)
    kv = [(layer.keys, layer.values) for layer in out.past_key_values.layers]
    leaves = [(k.detach().requires_grad_(True), v.detach().requires_grad_(True)) for k, v in kv]
    n = len(house.branches)
    groups = micro_batches(house.branches, budget)
    totals = {"loss": 0.0, "gate": 0.0, "json": 0.0, "gates": 0, "jsons": 0}
    pad = 0
    for group in groups:
        B, L = len(group), max(len(b.input_ids) for b in group)
        ids = torch.full((B, L), pad, dtype=torch.long)
        mask = torch.zeros((B, L), dtype=torch.long)
        rows, cols, targets, weights = [], [], [], []
        for r, b in enumerate(group):
            ids[r, : len(b.input_ids)] = torch.tensor(b.input_ids)
            mask[r, : len(b.input_ids)] = 1
            for pos, tgt in zip(b.positions, b.targets, strict=True):
                rows.append(r)
                cols.append(pos)
                targets.append(tgt)
                weights.append(1.0 / (len(b.targets) * n))
        cache = DynamicCache([(k.expand(B, -1, -1, -1), v.expand(B, -1, -1, -1)) for k, v in leaves])
        positions = (P + torch.arange(L)).unsqueeze(0).expand(B, L)
        attention = torch.cat([torch.ones((B, P), dtype=torch.long), mask], 1)
        hidden = inner.model(
            input_ids=ids.to(device),
            attention_mask=attention.to(device),
            position_ids=positions.to(device),
            past_key_values=cache,
            use_cache=True,
        ).last_hidden_state
        logits = inner.lm_head(hidden[torch.tensor(rows, device=device), torch.tensor(cols, device=device)]).float()
        ce = F.cross_entropy(logits, torch.tensor(targets, device=device), reduction="none")
        loss = (ce * torch.tensor(weights, device=device)).sum()
        loss.backward()
        totals["loss"] += float(loss.detach())
        at = 0
        for b in group:
            k = len(b.targets)
            totals[b.kind] += float(ce[at : at + k].detach().mean())
            totals[b.kind + "s"] += 1
            at += k
        del hidden, logits, ce, loss, cache
    tensors = [t for pair in kv for t in pair]
    grads = [g for pair in leaves for g in (pair[0].grad, pair[1].grad)]
    kept = [(t, g) for t, g in zip(tensors, grads, strict=True) if g is not None]
    if kept:
        torch.autograd.backward([t for t, _ in kept], grad_tensors=[g for _, g in kept])
    return totals


def train(config: TrainConfig, *, log: Callable[[str], None] = print) -> Path:
    """Train an adapter as ``config`` says and save it with its manifest in ``config.out_dir``; resumes from a
    checkpoint left there by a stopped run."""
    out_dir = require_synthetic_source(config.out_dir or CHECKPOINTS / f"h{config.households}")
    data_path = fd.default_path(config.root_seed, config.households, config.phrasing, config.omit_rate)
    if config.omit_weights or config.negatives:
        data_path = data_path.with_name(data_path.stem + "_targeted.jsonl")
    data = fd.dataset_bytes(config.root_seed, config.households, **config.data_options())
    data_sha = fd.sha256(data)
    if not data_path.is_file() or fd.sha256(data_path.read_bytes()) != data_sha:
        fd.write_dataset(data_path, root_seed=config.root_seed, households=config.households, **config.data_options())
    records = [json.loads(line) for line in data.decode("utf-8").splitlines() if line][config.first_household :]
    log(f"data {data_path.name}: {len(records)} households from {config.first_household}, sha256 {data_sha[:16]}")

    mx.set_offline()
    import torch
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict

    local = mx.LocalModel(BASE_MODEL, device=config.device, dtype=config.dtype).load()
    device = local.device_name
    extractor = mx.ModelExtractor(local, prompt_version=fd.PROMPT_VERSION)
    houses = [tokenize_record(r, local, extractor) for r in records]
    tokens = sum(len(h.prefix) + sum(len(b.input_ids) for b in h.branches) for h in houses)
    log(f"tokenised: {tokens} tokens, {sum(len(h.branches) for h in houses)} examples")
    lora = LoraConfig(
        r=config.lora_rank,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=list(config.target_modules),
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(local.model, lora)
    if config.init_adapter:
        from safetensors.torch import load_file

        start_from = require_synthetic_source(config.init_adapter)
        verify_manifest(read_manifest(start_from), prompt_version=fd.PROMPT_VERSION)
        state = load_file(str(start_from / "adapter_model.safetensors"))
        set_peft_model_state_dict(model, state)
        log(f"starting from the adapter in {start_from}")
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=config.learning_rate, weight_decay=config.weight_decay)
    total = max(1, round(len(houses) * config.epochs))
    order: list[int] = []
    rng = random.Random(f"life-model-intake:finetune-order:{config.order_seed}")
    while len(order) < total:
        epoch = list(range(len(houses)))
        rng.shuffle(epoch)
        order += epoch
    order = order[:total]

    resume_dir = out_dir / "resume"
    start, history, seconds, paused = 0, [], 0.0, 0.0
    if (resume_dir / "state.pt").is_file():
        state = torch.load(resume_dir / "state.pt", map_location="cpu", weights_only=False)
        if state["data_sha256"] == data_sha and state["hyperparameters"] == config.hyperparameters():
            set_peft_model_state_dict(model, state["adapter"])
            optimizer.load_state_dict(state["optimizer"])
            start, history, seconds, paused = state["step"], state["history"], state["seconds"], state["paused"]
            log(f"resumed at step {start} of {total}")
        else:
            log("a checkpoint for other data or settings is ignored")

    def checkpoint(step: int) -> None:
        resume_dir.mkdir(parents=True, exist_ok=True)
        state = {
            "step": step,
            "adapter": {k: v.detach().cpu() for k, v in get_peft_model_state_dict(model).items()},
            "optimizer": optimizer.state_dict(),
            "history": history,
            "seconds": seconds,
            "paused": paused,
            "data_sha256": data_sha,
            "hyperparameters": config.hyperparameters(),
        }
        torch.save(state, resume_dir / "state.tmp")
        os.replace(resume_dir / "state.tmp", resume_dir / "state.pt")

    last_battery = 0.0
    window: list[dict[str, float]] = []
    began = time.monotonic() - seconds
    for step in range(start, total):
        if time.monotonic() - last_battery > config.battery_every_seconds:
            charge, _ = battery()
            if (charge is not None and charge < config.battery_low) or not on_ac_power():
                checkpoint(step)
                paused += wait_for_power(config.battery_low, config.battery_resume, log, ac=on_ac_power)
            last_battery = time.monotonic()
        for group in optimizer.param_groups:
            group["lr"] = _lr(step, total, config)
        totals = household_loss(model, houses[order[step]], config.micro_batch_tokens, device)
        torch.nn.utils.clip_grad_norm_(params, config.max_grad_norm)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if device == "mps":
            torch.mps.empty_cache()
        window.append(totals)
        if step + 1 in config.snapshot_steps and step + 1 < total:
            snap = out_dir.parent / f"{out_dir.name}_step{step + 1}"
            model.save_pretrained(str(snap))
            snap_training = {
                "steps": step + 1,
                "households_seen": step + 1,
                "order_seed": config.order_seed,
                "seconds": round(time.monotonic() - began - paused, 1),
                "device": device,
                "history": list(history),
                "snapshot_of": out_dir.name,
            }
            manifest = make_manifest(config, data_sha, snap_training)
            (snap / MANIFEST).write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
            log(f"snapshot {snap.name}")
        if (step + 1) % 10 == 0 or step + 1 == total or step < start + 3:
            gate = sum(t["gate"] for t in window) / max(1, sum(t["gates"] for t in window))
            js = sum(t["json"] for t in window) / max(1, sum(t["jsons"] for t in window))
            loss = sum(t["loss"] for t in window) / len(window)
            elapsed = time.monotonic() - began - paused
            charge, state_ = battery()
            history.append({"step": step + 1, "loss": loss, "gate_loss": gate, "json_loss": js})
            log(
                f"step {step + 1}/{total} loss {loss:.4f} gate {gate:.4f} json {js:.4f} "
                f"lr {_lr(step, total, config):.2e} {elapsed / (step + 1 - start if start else step + 1):.2f}s/step "
                f"elapsed {elapsed / 60:.1f} min battery {charge}% {state_}"
            )
            window = []
        if (step + 1) % config.checkpoint_every == 0 and step + 1 < total:
            seconds = time.monotonic() - began - paused
            checkpoint(step + 1)
    seconds = time.monotonic() - began - paused
    model.save_pretrained(str(out_dir))
    training = {
        "steps": total,
        "households_seen": total,
        "examples": sum(len(houses[i].branches) for i in order),
        "tokens": tokens,
        "seconds": round(seconds, 1),
        "paused_seconds": round(paused, 1),
        "device": device,
        "history": history,
    }
    if config.init_adapter:
        training["init_adapter_manifest"] = read_manifest(config.init_adapter)
        training["households_seen"] = training["init_adapter_manifest"]["training"]["households_seen"] + total
    manifest = make_manifest(config, data_sha, training)
    (out_dir / MANIFEST).write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    if (resume_dir / "state.pt").is_file():
        (resume_dir / "state.pt").unlink()
        resume_dir.rmdir()
    log(f"saved {out_dir} ({seconds / 60:.1f} min)")
    return out_dir


# --------------------------------------------------------------------------------------------------
# Loading an adapter
# --------------------------------------------------------------------------------------------------


class _NamedAdapter:
    """A named extractor that loads its adapter on first call (and refuses a mismatched one then)."""

    _shared: dict[str, mx.ModelExtractor] = {}  # noqa: RUF012 - one loaded model per adapter directory

    def __init__(self, adapter_dir: Path, grounding: bool = True):
        self.adapter_dir = adapter_dir
        self.grounding = grounding
        self.__name__ = "qwen2_5_1_5b_lora" + ("" if grounding else "_ungrounded")

    def extractor(self) -> mx.ModelExtractor:
        key = str(self.adapter_dir)
        base = self._shared.get(key)
        if base is None:
            base = self._shared[key] = finetuned_extractor(self.adapter_dir)
        return base.variant(grounding=self.grounding)

    def __call__(self, text: str) -> dict[str, Any]:
        return self.extractor()(text)


qwen2_5_1_5b_lora = _NamedAdapter(SELECTED)
qwen2_5_1_5b_lora_ungrounded = _NamedAdapter(SELECTED, grounding=False)


# --------------------------------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------------------------------


def phrasing_cases(split: str, root_seed: int, households: int, phrasing: str | None, *, omit_rate: float = 0.12):
    """The harness's cases of an evaluation split (the same households and description seeds), written with
    ``phrasing`` (:data:`~life_model_gym.intake_lab.describe.PHRASINGS`): ``"held_out"`` for phrasings never trained
    on."""
    from life_model_gym.intake.form import spec_to_form

    from ..households.splits import draw_household, split_household_seeds
    from .describe import describe, description_seed
    from .harness import Case, check_evaluation_split, evaluation_cases

    check_evaluation_split(split)
    if phrasing is None:
        return evaluation_cases(split, root_seed, households, omit_rate=omit_rate)
    cases = []
    for seed in split_household_seeds(split, root_seed, households):
        form = spec_to_form(draw_household(split, seed).spec)
        text = describe(form, description_seed(seed), omit_rate=omit_rate, phrasing=phrasing)
        cases.append(Case(split, int(seed), 0, text))
    return cases


#: Descriptions written by hand for generated validation households, with the facts each states (a spot check:
#: twelve cases are too few for a rate).
HANDWRITTEN = REPO / "tests" / "data" / "intake_handwritten.json"


def handwritten_cases(path: str | os.PathLike = HANDWRITTEN):
    """The hand-written descriptions as harness cases: the expected form is the facts the text states, the
    expected missing list ``form_to_spec``'s for it."""
    from life_model_gym.intake.form import form_from_dict, form_to_spec

    from ..households.splits import split_of_seed
    from .describe import Description
    from .harness import Case

    data = json.loads(require_synthetic_source(path).read_text(encoding="utf-8"))
    cases = []
    for entry in data["cases"]:
        if split_of_seed(entry["household_seed"]) != entry["split"]:
            raise ValueError(f"household {entry['household_seed']} is not in the {entry['split']} split")
        expected = form_from_dict(entry["stated"])
        missing = [m.field for m in form_to_spec(expected).missing]
        description = Description(entry["text"], expected, missing, [], {"style": entry["style"]}, 0)
        cases.append(Case(entry["split"], int(entry["household_seed"]), 0, description))
    return cases


def generate_raw(
    extractor: mx.ModelExtractor, cases, out: str | os.PathLike, *, log=print, power: tuple[int, int] | None = (30, 50)
) -> list[dict[str, Any]]:
    """Each case's raw answers (generated once; a run stopped part way resumes from ``out``, a JSONL file).
    With ``power`` (low, resume), the battery is read before each new case and the run waits while it is under
    ``low`` until it is over ``resume``."""
    path = require_synthetic_source(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []
    with path.open("a", encoding="utf-8") as f:
        for n, case in enumerate(cases):
            if n < len(rows):
                if rows[n]["text"] != case.text:
                    raise ValueError(f"{path} holds other descriptions; remove it first")
                extractor.memo[case.text] = rows[n]["raw"]
                continue
            if power is not None:
                wait_for_power(power[0], power[1], log, ac=on_ac_power)
            raw = extractor.raw_answers(case.text)
            run = extractor.runs[-1][1]
            row = {
                "index": n,
                "household_seed": case.household_seed,
                "text": case.text,
                "raw": raw,
                "seconds": run.seconds,
                "new_tokens": run.new_tokens,
                "prefix_tokens": run.prefix_tokens,
                "question_tokens": run.question_tokens,
                "unparsed": run.unparsed,
                "truncated": run.truncated,
            }
            f.write(json.dumps(row) + "\n")
            f.flush()
            rows.append(row)
            log(f"{n} {run.seconds:.1f}s {run.new_tokens} tokens")
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m life_model_gym.intake_lab.finetune data|train|score``: build a dataset, train an adapter, or score an
    adapter (raw answers saved, so other reading settings score without generating again)."""
    import argparse

    from life_model_gym.guards import PrivateSourceError, network_disabled

    from .harness import SplitRefused, score_extractor

    parser = argparse.ArgumentParser(prog="python -m life_model_gym.intake_lab.finetune")
    sub = parser.add_subparsers(dest="command", required=True)
    data = sub.add_parser("data", help="write the training examples of the first N train households")
    train_p = sub.add_parser("train", help="train an adapter on the first N train households")
    for p in (data, train_p):
        p.add_argument("--households", type=int, required=True)
        p.add_argument("--root-seed", type=int, default=0)
        p.add_argument("--phrasing", choices=("common", "all"), default="common")
    data.add_argument("--out", default=None)
    train_p.add_argument("--out-dir", default=None)
    train_p.add_argument("--epochs", type=float, default=1.0)
    train_p.add_argument("--learning-rate", type=float, default=2e-4)
    score = sub.add_parser("score", help="score an adapter on an evaluation split")
    score.add_argument("--adapter", default=str(SELECTED))
    score.add_argument("--split", default="validation")
    score.add_argument("--households", type=int, default=60)
    score.add_argument("--root-seed", type=int, default=0)
    score.add_argument("--phrasing", choices=("default", "held_out"), default="default")
    score.add_argument("--raw", required=True, help="JSONL of raw answers (resumed when it exists)")
    score.add_argument("--json", default=None)
    args = parser.parse_args(argv)
    try:
        if args.command == "data":
            phrasing = None if args.phrasing == "all" else args.phrasing
            path, digest = fd.write_dataset(
                args.out, root_seed=args.root_seed, households=args.households, phrasing=phrasing
            )
            print(f"{path} sha256 {digest}")
            return 0
        if args.command == "train":
            phrasing = None if args.phrasing == "all" else args.phrasing
            config = TrainConfig(
                households=args.households,
                root_seed=args.root_seed,
                phrasing=phrasing,
                out_dir=args.out_dir or "",
                epochs=args.epochs,
                learning_rate=args.learning_rate,
            )
            with network_disabled():
                train(config)
            return 0
        for path in (args.raw, args.json):
            if path is not None:
                require_synthetic_source(path)
        with network_disabled():
            cases = phrasing_cases(
                args.split, args.root_seed, args.households, None if args.phrasing == "default" else args.phrasing
            )
            extractor = finetuned_extractor(args.adapter)
            generate_raw(extractor, cases, args.raw)
            report = score_extractor(extractor, cases, name=f"lora:{Path(args.adapter).name}")
        print(report.to_text())
        if args.json:
            Path(args.json).write_text(json.dumps(report.to_dict(), indent=1, sort_keys=True) + "\n")
        return 0
    except (SplitRefused, PrivateSourceError, AdapterMismatch) as error:
        print(f"refused: {error}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
