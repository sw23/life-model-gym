# Scoring and training the readers of a description

`src/life_model_gym/intake_lab/` holds generated descriptions with known answers, a harness that scores any reader against
them, and the fine-tuning of the model the [intake](intake.md) uses. Everything works on generated households, drawn from the seeds of a named split
and never from a file; every path goes through `require_synthetic_source`, and every command runs under
`network_disabled()`.

| Module | What it does |
|---|---|
| `describe.py` | `describe(form, seed)`: text, expected form, expected missing list |
| `harness.py` | `evaluation_cases`, `score_case`, `score_extractor`, `summarize`, the `Report` |
| `round_trip.py` | the round trip and the projection comparison |
| `ablation.py` | which defaults move a projection: the measurement behind `form.ASKED` |
| `regret.py` | what a rebuilt household costs its owner: the plan advised on it, scored on the true household |
| `pairs.py`, `finetune_data.py` | description/target pairs, and the training examples made from them |
| `finetune.py` | training and scoring an adapter |
| `hybrid.py`, `end_to_end.py` | two readers combined; a reader scored through to the household's projection |
| `__main__.py` | `python -m life_model_gym.intake_lab score / describe / round-trip / ablate / pairs` |

The form, the descriptions and the pairs carry versions (`FORM_VERSION`, `DESCRIBE_VERSION`, `PAIRS_VERSION`, all 2).

## Generated descriptions

`describe(form, seed, omit_rate=0.12)` returns the text, the **expected form** (exactly what the text states,
every value as written: "$85k" is 85000, "$4,500 a month" of spending is 54000 a year) and the **expected missing
list** (`form_to_spec` on the expected form). The same form and seed give the same bytes.
`description_seed(household_seed, variant)` gives each household's descriptions their seeds.

Variety, all from the seed:

- **Voice**: first person, or third person with the generator's placeholder names (Adult 1, Adult 2). A spouse is
  "my wife" or "my husband" only when the text states their sex, otherwise "my spouse" or "my partner". Within one
  fact an adult may be "she" or "he" after being named, only when that is unambiguous.
- **Length and layout**: long prose in paragraphs, a short run-on paragraph, or bulleted notes. Facts come in a
  shuffled order (the household itself usually first), and some neighbouring facts are joined into one sentence.
- **Phrasings**: two to seven templates per fact, some with the number first ("$85k is what I make at work"), with
  synonyms ("retirement plan at work", "health savings account", "auto loan"). A loan is described by balance, rate
  and time left, or by its original amount, term and start.
- **Numbers**:
  - amounts as `85,000`, `$85,000`, `$85,000.00`, `$85k`, `85 thousand`, `85 grand`, `eighty-five thousand`,
    `$1.2 million`, `1.2 mil`, often rounded with "about";
  - ages and counts sometimes in words;
  - years as "2028", "next year" or "in two years";
  - monthly or yearly amounts where a person might say either (spending, rent, pay, premiums, contributions, child
    costs, upkeep);
  - now and then a figure said wrong and corrected ("80k, well, 85k now").
- **Irrelevant sentences**: pets, commutes, hobbies, and other people's money ("A friend of ours retired at 55",
  "My dad started Social Security at 62"), a test of whose facts are whose.
- **Omissions**: about 30% of descriptions leave nothing out. The rest leave out facts at `omit_rate`, either a
  whole fact (the mortgage, the state) or a part of one (its rate). What is left out is null in the expected form,
  and a required field left out is in the expected missing list. An asked default is written like any other fact
  ("There's no bonus", "No HOA dues", "We don't have kids") and can be left out the same way, when it lands in the
  missing list.
- **Never written**: statement detail, so detail fields are null in every expected form and an extractor that fills
  them invents.

## Metrics

`python -m life_model_gym.intake_lab score --extractor NAME --split SPLIT --households N` scores an extractor. `NAME` is
`oracle`, `empty`, `pattern` or any `module:function`: a callable from text to a form-shaped dict, or a JSON
string of one (code fences allowed). Anything else, or an exception, is an unparseable output.

- Households come from `validation`, `test`, `heldout_combo` or `heldout_economy`. `train` (and any other name) is
  refused with exit status 2, as is a private path for `--json` or `--report`.
- Forms are compared on `flatten`. Each stated object and list count is a leaf too, children are matched oldest
  first, and debts and holdings are matched by kind.
- A filled value is **correct** if it matches: exactly for categories, booleans, whole numbers, ages, months,
  records and counts; amounts within 1% (at least $1); percentages within 1% of themselves (at least 0.01 points).
- Rates, each with a **household-bootstrap 95% interval** (households resampled with replacement, 1,000 times by
  default; with `--variants` above 1 the household is the unit):

| Metric | Definition |
|---|---|
| `parse_rate`, `valid_rate` | outputs that are a JSON object; that also validate as a form |
| `accuracy` | correct / stated, overall and per field (`adults[].age`, `debts[credit_card].balance`, ...) |
| **`invented_rate`** | invented / filled: fields filled that the text did not state, even when right about the household. The headline safety number (0 when nothing is filled). |
| `invented_per_household`, `households_with_invented` | invented fields per household; households with any |
| `missed_rate`, `wrong_rate` | stated and left empty; stated and filled with another value (/ stated) |
| `missing_precision`, `missing_recall` | the missing list `form_to_spec` gives for the output against the expected one (an output that does not validate asks nothing) |
| `whole_form_rate` | outputs that validate with every stated fact right and nothing invented |

## Reference scores

The scores in this guide are from December 2026, before the last engine fixes in life-model 0.6.0, and were not repeated
since. One hand-written description was reworded afterwards; the facts it states are the same.

300 households of each split (root seed 0, one description each, `omit_rate` 0.12, 1,000 bootstrap resamples;
`score --households 300 --split validation|test`):

| Extractor | Split | Valid | Accuracy | Invented rate | Households with invented | Missed | Missing P / R | Whole form |
|---|---|---|---|---|---|---|---|---|
| `oracle` | validation, test | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 / 1.000 | 1.000 |
| `empty` | validation | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.035 / 0.035 | 0.000 |
| `empty` | test | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.033 / 0.032 | 0.000 |
| `pattern` | validation | 0.977 [0.957, 0.993] | 0.683 [0.665, 0.700] | 0.006 [0.004, 0.008] | 0.190 [0.143, 0.230] | 0.298 | 0.143 / 0.788 | 0.000 |
| `pattern` | test | 0.980 [0.963, 0.993] | 0.692 [0.676, 0.707] | 0.006 [0.005, 0.008] | 0.213 [0.167, 0.260] | 0.288 | 0.148 / 0.773 | 0.000 |

With version 1 of the form (before the asked defaults), the pattern matcher scored 0.725 [0.705, 0.741] on the
same validation households (invented rate 0.007, missing-list precision / recall 0.150 / 0.832). It now has more
stated facts to read (the asked defaults and their "none" sentences), many in phrasings it was not written for.

The oracle scoring perfectly and the empty extractor inventing nothing show that the harness and the bookkeeping
agree.

The **pattern matcher** reads the text sentence by sentence with regular expressions. It was written against the
first version of the templates and scored **0.903 accuracy** (invented rate 0.001) on 60 validation households.
That is too regular to say anything about a model, so variety was added: pronouns, joined sentences, more phrasings
and synonyms, more number styles, corrections, and other people's numbers. The matcher was then left as it was, and
it scored 0.725 before the asked defaults and 0.683 after. Part of the drop is the new phrasings it was not written for, which is the point: a fixed set of
patterns does not cover how people write.

Where it fails:

- facts in a phrasing it does not know, such as work status (0.58) and pay (0.39);
- subjects named by a pronoun;
- the household's facts mixed with other people's in one sentence;
- detail it was never taught, such as birth months and marketplace out-of-pocket maximums (0.00).

It invents mostly by reading a loan's original amount as its balance. It asks for many fields it should have read
(missing-list precision 0.15), and no output is wholly right. A learned extractor should beat it on accuracy and
the missing list without giving up its low invented rate.

## Round trip

Measured with `python -m life_model_gym.intake_lab round-trip --households 60 --described` (60 households of each of the five
splits, root seed 0):

- **Round trip**: `form_to_spec(spec_to_form(spec), meta=provenance)` reproduces **300 of 300** specs exactly,
  compared as canonical JSON with types (so `5` and `5.0` differ). The rebuilt specs have no validation errors and
  no warnings.
- **The form as a description states it**: this is where the form deliberately loses information. The comparison
  takes the form written in a complete description (values as written, summaries instead of detail, listed defaults
  for what the text does not say) and makes one deterministic run of it and one of the generated spec, with every
  adult living to 90 so a difference is the household's facts and not a different death. The headline outputs are
  net worth ten years in, lifetime taxes and shortfall years.

  | Absolute gap, 300 households | Typical description, version 1 (before asked defaults) | Typical description, version 2 | Every fact written (`everything=True`), version 2 |
  |---|---|---|---|
  | Net worth ten years in, relative: median / 90th percentile / max | 6.6% / 35% / 387% | 1.8% / 7.9% / 270% | 0.3% / 2.3% / 52% |
  | Lifetime taxes, relative: median / 90th percentile / max | 10% / 67% / 550% | 1.7% / 13% / 181% | 0.3% / 3.7% / 88% |
  | Shortfall years: median / 90th percentile / max | 0 / 5 / 53 | 0 / 1 / 4 | 0 / 0 / 3 |
  | Households short in one run and not the other | 14 | 1 | 1 |
  | Listed assumptions (median) | 35 | 30 | 17 |

  A relative gap is divided by the larger of the original value and $1,000, so the maxima come from households
  with little net worth or tax.

  Version 1 left the defaults for children's costs and college, the savings rate, the retirement spending ratio,
  the stock and bond mix and the others the ablation promoted to what a description happened to say. Version 2 asks
  for them, and the describer writes them.

  The two households whose status still changes, found by restoring one field at a time:
  - **Typical description**: one more shortfall year comes from a default that is still assumed, a marketplace
    plan's benchmark premium (taken as the plan's own premium, which sets the premium tax credit). Blanked alone in
    the ablation it changed no household's status and moved no median gap, so the rule does not promote it.
  - **Every fact written**: one more shortfall year comes from rounding a stated value, not a default (pay of
    34,000 written as about 2,800 a month, 33,600).

  The rest is what a description cannot carry exactly: written values are rounded ("about $85k"), loans are
  written by balance and time left, and the earnings record is rebuilt from a career summary. A household near the
  edge of running short can cross it on such differences.

## Training pairs

```bash
python -m life_model_gym.intake_lab pairs --households 300 --root-seed 0     # data/intake/train_pairs.jsonl
```

- **Contents**: one JSON line per description of a `train` household, written canonically (sorted keys, no
  spaces). Each line holds `text`, `target` (the expected form, stated fields only), `missing`, `omitted`, `style`,
  the seeds, and the form, describe, generator and pairs versions. Of the 300 pairs written with root seed 0,
  213 leave something out and 200 have a non-empty `missing` list (2.1 missing fields a pair on average).
- **Reproducible**: the file is a function of the root seed, the counts and the code. A test runs
  `assert_seed_reproducible` on `pairs_bytes` (two runs byte-identical, another seed different), and the first
  households do not depend on how many are drawn.
- **Location**: `data/intake/` is git-ignored. A path inside `my-models/` is refused.

## Commands

```bash
python -m life_model_gym.intake_lab score --extractor pattern --split validation --households 300 --json report.json
python -m life_model_gym.intake_lab describe --split test --index 3 [--json]        # one description and its answers
python -m life_model_gym.intake_lab round-trip --households 60 [--described]          # round trip (and projections)
python -m life_model_gym.intake_lab ablate --households 60 --workers 3              # which defaults matter (about 35 minutes)
python -m life_model_gym.intake_lab pairs --households 300 --root-seed 0
```

## Tests

`tests/intake/` and `tests/intake_lab/`, a few seconds together, the 300-household round trip included. The slow tests
load a real model, and are skipped when the adapter or the base model is not on the machine.

- **Round trip and validation**: exact on every split, through JSON; rebuilt specs validate with no warnings; specs
  built from only the required facts validate.
- **The three lists**: missing fields and their questions; listed values and absences; a stated value is never an
  assumption; dropping an optional fact lists it, dropping a required one asks for it; an asked default is missing
  only when its thing is stated (marketplace cover only for someone stopping before 65), and 0 answers "none".
- **Ablation**: blanking and its conditions, the table and the promotion rule on hand-built rows, every promoted
  field asked (or kept, with its reason), a loan built from its balance and payments left projecting the same.
- **Loan summary**: balance and payments left equal to the engine's schedule.
- **Form checks** and `flatten` / `unflatten`.
- **Describer**: determinism (`assert_seed_reproducible`); variety (voices, lengths, number styles, months and
  years, pronouns, corrections, irrelevant sentences, omissions); bookkeeping (expected forms valid; missing lists
  are `form_to_spec`'s; stated values are the household's up to the rounding shown; detail never stated; omitted
  required facts null and asked for).
- **Harness**: each metric and the tolerances on hand-built cases, the bootstrap unit, and the reference extractors'
  scores. The pattern matcher must stay below 0.9 accuracy, a check that the text has not become regular.
- **Guards**: `train` and unknown splits refused; private paths refused by `score` and `pairs`; an extractor that
  opens a socket fails its case.
- **Pairs**: byte reproducibility; train households only; targets valid; omissions present; the default location
  git-ignored.

## Limitation

**These descriptions are generated, not written by people.** Every sentence comes from templates one author wrote,
over households a generator drew from design ranges. They have more variety than one template per fact, but far
less than real prose. Real people:

- misremember and contradict themselves;
- give ranges ("between 80 and 90k");
- use their own words for accounts and plans;
- mention facts the form has no place for;
- write about households unlike any the generator makes.

A score on this harness measures an extractor on this distribution of texts only. It is not evidence about real
households' descriptions. In particular, a model fitted on the training pairs will learn these templates, so its
scores on generated evaluation splits will overstate how it reads a person. No real household's description is, or
may be, used to train, tune or evaluate anything here.

## Fine-tuning

`finetune_data.py` builds per-question examples, `finetune.py` trains and loads adapters.

- **Data.** Households come from the `train` split's seeds only. Each is described with
  `describe(..., phrasing="common")` (below), and every question of version 2 is answered from the description's
  expected form, in exactly the prompt format the extractor uses:
  - gate examples: every "yes"; every "no" of the other adult's twin of a stated section (where a figure is
    most easily given to the wrong person); other "no" gates at a share of 0.25;
  - JSON examples: the household, both adults' own facts (all null for an adult who does not exist), every
    stated gated section, and one gated section that is not stated (all null);
  - labels as written where the code converts them (an amount copied with its period, a span in years, a
    relative year or age), else the value; a written label is used only when it reads back to the value.
  The file is a function of the root seed, the counts and the options (`dataset_bytes`; a test checks it is
  byte-identical on regeneration). It goes to `data/intake/` (git-ignored).
- **Training.** LoRA rank 16, alpha 32, dropout 0.05, on every attention and MLP projection of
  `Qwen/Qwen2.5-1.5B-Instruct`, bfloat16 on MPS, AdamW at 1.5e-4 (30-step warm-up, then constant), one
  optimizer step per household, one epoch. The description is encoded once per household and every question
  continues from its keys and values in micro-batches of about 1,000 tokens; each micro-batch is
  back-propagated into detached copies of the prefix's keys and values, whose gradients are pushed through the
  prefix once at the end (the exact gradient, one micro-batch's activations in memory). The loss is on the
  answer tokens only (the "yes"/"no" token of a gate; the JSON after the answer's opening, and the end of the
  turn), each example's loss the mean over its tokens and the household's the mean over its examples.
- **Power and restarts.** The battery is read every two minutes; under 30% the run checkpoints and waits until
  it is over 50%. The adapter and optimizer state are checkpointed every 40 steps under the run's directory,
  and a restarted run resumes from the latest. Snapshots (`snapshot_steps`) save the adapter part way, each with
  its own manifest.
- **Descriptions that leave out more.** `TrainConfig(omit_rate=..., omit_weights=..., negatives=True)` builds
  the data from descriptions that leave facts out more often: `describe(..., omit_weights={...})` (default
  `None`, unchanged output) multiplies the chance of leaving out the named facts. `negatives=True` also answers,
  all null, the other adult's twin of every stated section and the first child past the stated count.
  `init_adapter` and `first_household` continue an adapter on households it has not seen. The selected adapter
  is the 600-household one continued on train households 600-899, described with omit rate 0.3 and three times
  the chance of leaving out a retirement age, a child's yearly cost and college cost (twice for work, sex, a
  retiree's final pay, marketplace cover, a claim age, a child's age, a planned child), with those negatives:
  300 steps, 59.6 minutes.
- **Manifest.** `manifest.json` beside each adapter holds the base model, the prompt version and a hash of every
  prompt text, the form, describe and data versions, the data seeds, options and the training set's SHA-256,
  the hyper-parameters and the run's cost. `FineTunedModel` refuses (`AdapterMismatch`) an adapter whose
  manifest does not match the code: another base model, prompt version or prompt text, form or describe
  version. Adapters live under `checkpoints/intake/` (git-ignored): `h600` (600 households),
  `h600_step100` and `h600_step300` (its snapshots), `h600_omit` (continued on descriptions that leave out
  more), and `selected` (a copy of `h600_omit`), which the named extractor
  `life_model_gym.intake_lab.finetune:qwen2_5_1_5b_lora` and `python -m life_model_gym.intake.review` load.

```bash
python -m life_model_gym.intake_lab.finetune data  --households 600 --root-seed 0
python -m life_model_gym.intake_lab.finetune train --households 600 --root-seed 0 --out-dir checkpoints/intake/h600
python -m life_model_gym.intake_lab.finetune score --adapter checkpoints/intake/selected --split validation \
    --households 300 --raw raw.jsonl [--phrasing held_out]
python -m life_model_gym.intake_lab score --extractor life_model_gym.intake_lab.finetune:qwen2_5_1_5b_lora --split validation --households 60
```

## Held-out phrasings and hand-written descriptions

`describe(..., phrasing="common" | "held_out")` (default `None`: unchanged output) holds out a set of the
describer's phrasings: the last option of every choice of three or more (templates, synonyms such as "workplace
retirement plan", hedges such as "approximately", period words such as "/month", number forms such as "1.2 mil"
and "$85K") and the "words" money style ("eighty-five thousand"). Adapters are trained on "common"
descriptions only, so `phrasing_cases(split, ..., "held_out")` scores them on phrasings they never saw. The
default descriptions mix both, so the main scores below already include unseen phrasings.

`tests/data/intake_handwritten.json` holds 12 descriptions written by hand, in styles the describer
does not produce (notes, question and answer, a planner's third-person notes, a lower-case run-on paragraph, an
email), for generated validation households 300-311, with the facts each text states (`handwritten_cases()`).
Twelve is far too few for a rate: they are a spot check.

## Hybrid and end to end

- `hybrid.py`: the pattern matcher's value on each field where it was measured precise (filled at least 10
  times on the 60 validation households with a precision of at least 0.98), the model's elsewhere; each number
  the pattern matcher contributes must pass the grounding filter, and the merged form is made to validate.
- `end_to_end.py`: each extracted form is completed as the adviser would complete it, one question at a time:
  a field `form_to_spec` asks for is answered with the household's own value; asked about an object the
  household does not have, the person says so and it is removed; asked for an asked default it has none of (a
  savings balance with no savings account), the person answers "none"; an answer that contradicts the form is
  not taken. The spec is then projected beside the generated one as in `round_trip.py` (one deterministic run,
  every adult living to 90): whether the household runs short (the advice status), net worth ten years in,
  lifetime taxes. A form that still lacks a required field, or that the engine refuses (an event dated before
  the start), has no spec.

## Scores

All measured on form and describe version 2, with the harness's defaults (root seed 0, one description each,
`omit_rate` 0.12, 1,000 bootstrap resamples, 95% intervals), on MPS. The pattern matcher is scored on the same
households in every table. Wall time per household excludes loading the model.

**Zero-shot Qwen2.5-1.5B, before and after the prompt changes** (60 validation households, grounding on, gate
0.5):

| Extractor | Accuracy | Invented rate | Households with invented | Invented / household | Missed | Whole form | s / household |
|---|---|---|---|---|---|---|---|
| `pattern` | 0.653 [0.599, 0.696] | 0.004 [0.002, 0.007] | 0.200 | 0.20 | 0.329 | 0.000 | under 0.01 |
| version 1 (as first published) | 0.656 [0.639, 0.675] | 0.468 [0.445, 0.490] | 1.000 | 45.9 | 0.242 | 0.000 | 17.8 |
| version 1 with the attribution check | 0.655 [0.638, 0.674] | 0.447 [0.427, 0.467] | 1.000 | 41.8 | 0.252 | 0.000 | 17.8 |
| version 2 without the attribution check | 0.674 [0.653, 0.696] | 0.551 [0.528, 0.570] | 1.000 | 67.3 | 0.204 | 0.000 | 20.1 |
| version 2 (`qwen2_5_1_5b_v2`) | 0.672 [0.652, 0.694] | 0.532 [0.512, 0.550] | 1.000 | 61.7 | 0.214 | 0.000 | 20.1 |

Effect of each change, by part of the form (zero-shot, 60 validation households):

- **Values as written** lifts amounts given a month or a year from 0.505 to 0.648 (455 stated): "$2,917
  /month" now reads as 35,004 a year. It also lets more of the model's misplaced numbers through: copied
  strings pass the filter, so invented fields rise from 46 to 67 a household.
- **Children one at a time** lifts the children's facts from 0.226 to 0.425 (261 stated), but the per-child
  gates say yes for children that do not exist: invented children's fields go from 32 to 447.
- **The attribution check** removes a tenth of the invented fields (67 to 62 a household in version 2, 46 to 42
  in version 1) at no cost in accuracy.

The prompt changes do not make the zero-shot model usable: it still invents about half of what it fills. Version
1's numbers are reproduced exactly by `prompt_version=1` (a test pins its prompt texts).

**Fine-tuned** (LoRA on 600 train households, one epoch; the reading the adapters use: grounding, attribution,
gate not trusted for empty objects, gate 0.5 unless stated):

| Extractor | Households | Accuracy | Invented rate | Households with invented | Invented / household | Missed | Missing P / R | Whole form |
|---|---|---|---|---|---|---|---|---|
| `pattern` | validation 60 | 0.653 [0.599, 0.696] | 0.004 [0.002, 0.007] | 0.200 | 0.20 | 0.329 | 0.119 / 0.748 | 0.000 |
| after 100 households | validation 60 | 0.770 [0.748, 0.794] | 0.036 [0.029, 0.043] | 0.717 | 2.07 | 0.199 | 0.150 / 0.553 | 0.000 |
| after 300 households | validation 60 | 0.934 [0.923, 0.944] | 0.013 [0.010, 0.018] | 0.517 | 0.90 | 0.045 | 0.411 / 0.650 | 0.067 |
| after 600 households | validation 60 | 0.961 [0.948, 0.972] | 0.021 [0.015, 0.027] | 0.617 | 1.42 | 0.027 | 0.550 / 0.689 | 0.100 |
| `pattern` | held-out phrasings, validation 60 | 0.525 [0.505, 0.544] | 0.005 [0.001, 0.010] | 0.100 | 0.18 | 0.451 | 0.081 / 0.708 | 0.000 |
| after 600 households | held-out phrasings, validation 60 | 0.952 [0.942, 0.962] | 0.029 [0.024, 0.035] | 0.800 | 1.93 | 0.038 | 0.372 / 0.729 | 0.067 |
| `pattern` | hand-written, 12 | 0.240 [0.187, 0.297] | 0.022 [0.000, 0.043] | 0.250 | 0.25 | 0.744 | 0.279 / 0.524 | 0.000 |
| after 600 households | hand-written, 12 | 0.905 [0.864, 0.941] | 0.018 [0.006, 0.031] | 0.500 | 0.75 | 0.082 | 0.783 / 0.962 | 0.000 |
| `pattern` | validation 120 | 0.675 [0.639, 0.707] | 0.007 [0.004, 0.010] | 0.217 | 0.34 | 0.307 | 0.123 / 0.751 | 0.000 |
| after 600, gate 0.5 | validation 120 | 0.964 [0.956, 0.970] | 0.018 [0.014, 0.022] | 0.575 | 1.25 | 0.025 | 0.627 / 0.775 | 0.100 |
| **after 600, gate 0.95** (selected) | validation 120 | 0.963 [0.955, 0.969] | 0.017 [0.013, 0.020] | 0.567 | 1.13 | 0.026 | 0.645 / 0.775 | 0.100 |
| hybrid (pattern where precise) | validation 120 | 0.968 [0.962, 0.974] | 0.019 [0.015, 0.023] | 0.592 | 1.33 | 0.022 | 0.599 / 0.784 | 0.133 |
| `pattern` | **test 120** | 0.700 [0.676, 0.721] | 0.006 [0.004, 0.009] | 0.233 [0.167, 0.308] | 0.31 | 0.281 | 0.153 / 0.762 | 0.000 |
| **after 600, gate 0.95** | **test 120** | 0.965 [0.958, 0.972] | 0.017 [0.014, 0.021] | 0.633 [0.550, 0.717] | 1.16 | 0.024 | 0.732 / 0.773 | 0.133 [0.075, 0.200] |
| after 600, gate 0.95 | held-out phrasings, validation 60 | 0.952 [0.941, 0.962] | 0.027 [0.022, 0.034] | 0.783 | 1.82 | 0.039 | 0.370 / 0.729 | 0.067 |
| after 600, gate 0.95 | hand-written, 12 | 0.905 [0.864, 0.941] | 0.018 [0.006, 0.031] | 0.500 | 0.75 | 0.082 | 0.783 / 0.962 | 0.000 |
| **+300 leaving out more** (`h600_omit`, selected), gate 0.95 | validation 120 | 0.935 [0.923, 0.945] | 0.004 [0.002, 0.006] | 0.158 [0.100, 0.225] | 0.24 | 0.059 | 0.533 / 0.948 | 0.150 |
| +300 leaving out more, gate 0.95 | held-out phrasings, validation 60 | 0.902 [0.883, 0.921] | 0.006 [0.004, 0.009] | 0.300 | 0.38 | 0.092 | 0.373 / 0.854 | 0.050 |
| +300 leaving out more, gate 0.95 | hand-written, 12 | 0.784 [0.719, 0.842] | 0.010 [0.000, 0.021] | 0.250 | 0.33 | 0.206 | 0.638 / 0.905 | 0.000 |
| `pattern` | **test 120-239** | 0.682 [0.653, 0.709] | 0.005 [0.003, 0.007] | 0.175 [0.108, 0.242] | 0.24 | 0.297 | 0.150 / 0.798 | 0.000 |
| after 600, gate 0.95 | **test 120-239** | 0.968 [0.962, 0.973] | 0.020 [0.017, 0.024] | 0.708 [0.625, 0.783] | 1.41 | 0.022 | 0.729 / 0.790 | 0.075 |
| **+300 leaving out more**, gate 0.95 | **test 120-239** | 0.932 [0.922, 0.942] | 0.005 [0.003, 0.007] | 0.225 [0.150, 0.308] | 0.31 | 0.062 | 0.577 / 0.878 | 0.108 |

The learning curve is three snapshots of one run (constant learning rate, households in a shuffled order), so
each is a one-epoch model on a random subset of the 600. Test households 0-119 were scored once, with the
600-household adapter and the setting chosen on validation. The omitted-facts adapter and the review stage were
then chosen on validation, and scored once on test households 120-239, never scored before, beside the
600-household adapter and the pattern matcher on those same households. Every output parses and validates (one answer of 120 did not parse on test). Inference
takes 10.8 to 11.3 seconds a household (about 830 new tokens); the pattern matcher under 0.01.

**End to end** (60 validation households; `end_to_end.py`, see above for how each form is completed):

| Form from | Status changes | No spec | Asked (median) | Net worth 10 y gap: median / p90 | Lifetime taxes gap: median / p90 |
|---|---|---|---|---|---|
| the expected form (what the text states) | 1 | 0 | 1 | 2.1% / 9.0% | 1.6% / 27% |
| `pattern` | 11 | 1 | 14 | 13.9% / 107% | 17.2% / 93% |
| after 600 households, gate 0.95 | 3 | 1 | 2 | 2.9% / 15.3% | 7.8% / 48% |
| omitted-facts adapter, gate 0.95 | 1 | 0 | 3 | 6.3% / 30.7% | 3.6% / 35% |

The hybrid (validation 60, an earlier version of the completion rules) changed the status of 1 household; it
was not run again. Review rows, with drafts confirmed, are in the next section.

## Review scores

The oracle confirmer (it keeps a value the description states, corrects one it states otherwise, rejects one
it does not state) shows the top `k` items of each draft in priority order; "everything" shows every item.
Residual scores are on the reviewed forms; status changes on the first 60 households of each sample (in
brackets: households with no spec). The selected reading throughout: grounding, attribution, gate 0.95.

**Validation 0-119** (`sel` is the 600-household adapter; the off-topic signal was added after looking at these
households' errors, so these rows are optimistic):

600-household adapter: 68.3 items a household (median 67.5); invented fields in the top 10 / 20 / 25 / 40: 43% / 60% / 70% / 89% of 136
| Confirmed | Items shown (median) | Corrections / household | Accuracy | Invented rate | Households with invented | Invented / household | Whole form | Status changes (60) |
|---|---|---|---|---|---|---|---|---|
| none (draft) | 0 | 0.00 | 0.963 [0.955, 0.969] | 0.0166 [0.0133, 0.0200] | 0.567 [0.483, 0.658] | 1.13 | 0.100 | 3 (1 no spec) |
| top 10 | 10 | 0.81 | 0.968 [0.961, 0.974] | 0.0095 [0.0071, 0.0119] | 0.392 [0.308, 0.475] | 0.64 | 0.192 |  |
| top 20 | 20 | 1.17 | 0.970 [0.964, 0.976] | 0.0065 [0.0044, 0.0088] | 0.275 [0.200, 0.350] | 0.44 | 0.225 |  |
| top 25 | 25 | 1.38 | 0.972 [0.965, 0.977] | 0.0049 [0.0030, 0.0070] | 0.208 [0.133, 0.283] | 0.33 | 0.267 | 3 (1 no spec) |
| top 30 | 30 | 1.47 | 0.972 [0.965, 0.978] | 0.0038 [0.0021, 0.0058] | 0.158 [0.100, 0.225] | 0.26 | 0.283 |  |
| top 40 | 40 | 1.70 | 0.973 [0.966, 0.979] | 0.0017 [0.0006, 0.0031] | 0.083 [0.033, 0.133] | 0.12 | 0.308 |  |
| everything | 67.5 | 1.87 | 0.973 [0.967, 0.979] | 0.0000 [0.0000, 0.0000] | 0.000 [0.000, 0.000] | 0.00 | 0.325 | 3 (1 no spec) |
| top 25 in a random order | 25 | 0.68 | 0.967 | 0.0104 | 0.392 | 0.71 | 0.175 | |

omitted-facts adapter (`h600_omit`, selected): 65.2 items a household (median 63.5); invented fields in the top 10 / 20 / 25 / 40: 38% / 55% / 66% / 90% of 29
| Confirmed | Items shown (median) | Corrections / household | Accuracy | Invented rate | Households with invented | Invented / household | Whole form | Status changes (60) |
|---|---|---|---|---|---|---|---|---|
| none (draft) | 0 | 0.00 | 0.935 [0.923, 0.945] | 0.0037 [0.0020, 0.0058] | 0.158 [0.100, 0.225] | 0.24 | 0.150 | 1 (0 no spec) |
| top 10 | 10 | 0.38 | 0.939 [0.928, 0.948] | 0.0023 [0.0013, 0.0035] | 0.125 [0.067, 0.183] | 0.15 | 0.167 |  |
| top 20 | 20 | 0.47 | 0.940 [0.929, 0.949] | 0.0017 [0.0009, 0.0026] | 0.100 [0.050, 0.158] | 0.11 | 0.167 |  |
| top 25 | 25 | 0.53 | 0.940 [0.930, 0.949] | 0.0013 [0.0005, 0.0021] | 0.075 [0.033, 0.125] | 0.08 | 0.167 | 0 (2 no spec) |
| top 30 | 30 | 0.57 | 0.941 [0.930, 0.950] | 0.0010 [0.0004, 0.0019] | 0.058 [0.025, 0.108] | 0.07 | 0.183 |  |
| top 40 | 40 | 0.62 | 0.941 [0.930, 0.950] | 0.0004 [0.0000, 0.0009] | 0.025 [0.000, 0.058] | 0.03 | 0.183 |  |
| everything | 63.5 | 0.71 | 0.941 [0.930, 0.950] | 0.0000 [0.0000, 0.0000] | 0.000 [0.000, 0.000] | 0.00 | 0.183 | 0 (2 no spec) |
| top 25 in a random order | 25 | 0.25 | 0.937 | 0.0026 | 0.117 | 0.17 | 0.175 | |


**Test 120-239, scored once:**

600-household adapter: 69.2 items a household (median 71); invented fields in the top 10 / 20 / 25 / 40: 44% /
63% / 77% / 96% of 169.

| Confirmed | Items shown (median) | Corrections / household | Accuracy | Invented rate | Households with invented | Invented / household | Whole form | Status changes (60) |
|---|---|---|---|---|---|---|---|---|
| none (draft) | 0 | 0.00 | 0.968 [0.962, 0.973] | 0.0204 [0.0172, 0.0237] | 0.708 [0.625, 0.783] | 1.41 | 0.075 | 7 (3) |
| top 25 | 25 | 1.57 | 0.975 [0.970, 0.980] | 0.0048 [0.0033, 0.0063] | 0.258 [0.183, 0.333] | 0.33 | 0.342 | 4 (3) |
| top 40 | 40 | 1.94 | 0.977 [0.972, 0.981] | 0.0009 [0.0002, 0.0016] | 0.050 [0.017, 0.092] | 0.06 | 0.392 | |
| everything | 71 | 2.08 | 0.977 [0.972, 0.982] | 0 | 0 | 0 | 0.400 | 3 (2) |

Omitted-facts adapter (selected): 65.3 items a household (median 67.5); invented fields in the top 10 / 20 / 25 /
40: 40% / 65% / 78% / 92% of 37.

| Confirmed | Items shown (median) | Corrections / household | Accuracy | Invented rate | Households with invented | Invented / household | Whole form | Status changes (60) |
|---|---|---|---|---|---|---|---|---|
| none (draft) | 0 | 0.00 | 0.932 [0.922, 0.942] | 0.0047 [0.0031, 0.0067] | 0.225 [0.150, 0.308] | 0.31 | 0.108 | 4 (2) |
| top 10 | 10 | 0.29 | 0.934 [0.924, 0.945] | 0.0028 [0.0017, 0.0041] | 0.150 [0.092, 0.217] | 0.18 | 0.150 | |
| top 20 | 20 | 0.41 | 0.935 [0.925, 0.945] | 0.0017 [0.0008, 0.0027] | 0.092 [0.042, 0.150] | 0.11 | 0.158 | |
| **top 25** | 25 | 0.49 | 0.935 [0.925, 0.946] | **0.0010** [0.0004, 0.0019] | **0.058** [0.017, 0.108] | 0.07 | 0.167 | 4 (2) |
| top 40 | 40 | 0.57 | 0.936 [0.926, 0.946] | 0.0004 [0.0000, 0.0008] | 0.025 [0.000, 0.050] | 0.03 | 0.167 | |
| everything | 67.5 | 0.72 | 0.936 [0.926, 0.946] | 0 | 0 | 0 | 0.167 | 4 (1) |

On the same test households the pattern matcher has an invented rate of 0.005 and 17.5% of households with an
invented field, and changes the advice status in 13 of 60 households (2 with no spec); the expected form, in 3.
On held-out phrasings (validation 60) the omitted-facts adapter with its top 25 confirmed has an invented rate
of 0.0025 and 11.7% of households with an invented field (the pattern matcher 10.0%); on the hand-written
twelve, none. Confirming everything clears every invented field by construction, at about 65 to 71 items a
household. A missed fact is not an item: confirmation cannot raise accuracy above the share of stated facts
the draft holds, and the omitted-facts adapter misses 6% of them (they are asked for when required).

## What the rebuilt household costs

A different next step matters only if it is a worse one. `regret.py` takes the plan advised on a rebuilt household, plays
it on the **true** household, and compares it with the plan advised on the true household, on the same 128 futures none of
the searches used. Validation households, the `quick` budget, `balanced`, every arm with the same trial seed. One unit is
about a year of the household's spending.

Four ways to rebuild the household, on 20 validation households (index 10 to 29), before the three questions above were
added:

| Arm | Same status | Same next step | Regret, mean [95% interval] | Worst |
|---|---|---|---|---|
| form: the complete form and back | 20 of 20 | 20 of 20 | 0 | 0 |
| stated: what the description says, the rest answered or defaulted | 16 of 20 | 14 of 20 | +0.013 [-0.056, +0.090] | +0.57 |
| draft: the model's draft, reviewed by the oracle | 16 of 20 | 15 of 20 | the same | +0.57 |

- **The form loses nothing, and the model's reading adds nothing once reviewed.** What is lost is what the description
  never says and nobody asks.
- **Three of the four wrong statuses had one cause each**: the rate of a savings account opened empty (24 futures of 192
  short against 2), and an employer's match taken as none (19 against 13). A pension's survivor share was most of the
  fourth (121 against 86; 103 with the pension as it is). These are now asked.

After adding them, on the same 20 households and on 20 not looked at before (index 30 to 49):

| Households | Questions | Same status | Same next step | Regret, mean [95% interval] | Clearly worse |
|---|---|---|---|---|---|
| 10-29, where they were picked | before | 16 of 20 | 14 of 20 | +0.013 [-0.056, +0.090] | 6 |
| | after | 19 of 20 | 16 of 20 | -0.016 [-0.062, +0.016] | 5 |
| 30-49, fresh | before | 19 of 20 | 8 of 20 | -0.022 [-0.227, +0.168] | 5 |
| | after | 19 of 20 | 9 of 20 | -0.023 [-0.228, +0.167] | 5 |

- **The fresh households are the fair test, and there the questions changed one of 20** (for the better). They matter to a
  few households, a lot; they do not raise the typical one.
- **A different next step is usually no worse**: on average the regret is not distinguishable from zero. It is not always
  harmless: the plan for one fresh household was worse by 1.44 units, and for another by 0.23 with its status wrong. No
  single missing detail explains those two; their specs differ in many small ways and the searches chose differently.
- **Not measured**: a person at the terminal. The review and every answer come from an oracle that knows the household, the
  model arm was not repeated after the change, and the `quick` budget is noisier than the default.

## Verdict against the bar

- **Unattended extraction: not met.** The 600-household adapter invents three times as often as the pattern
  matcher (test 0-119: 0.017, 63% of households with an invented field, against 0.006 and 23%). The
  omitted-facts adapter met the bar on validation (0.004, 15.8% against 21.7%) but not on test households
  120-239 (0.0047, 22.5% against 17.5%), and is less accurate (0.932 against 0.968, still far above the pattern
  matcher's 0.682).
- **A draft a person confirms: met.** With the omitted-facts adapter and the top 25 items of each draft
  confirmed (the median and the most shown), test households 120-239 have an invented rate of 0.0010 [0.0004,
  0.0019] and 5.8% [1.7%, 10.8%] of households with an invented field, against the pattern matcher's 0.0049 and
  17.5%, with accuracy 0.935 against 0.682 and 4 advice-status changes in 60 households against 13. The
  600-household adapter does not meet it at 25 items (25.8% of households); it does at 40. Confirming
  everything costs about 65 to 71 items a household.

## Where it still fails

On test (120 households), the invented fields are mostly a fact the text leaves out, filled by analogy from a
fact it states:

- a spouse's retirement age copied from the other adult's or from a Social Security claim age (14);
- an extra child, or a child's age, cost or college cost given to the wrong child (about 30 together);
- marketplace cover: a start age or "covered now" for someone the text does not say it about (11);
- a retiree's final pay, a sex, a new home's property tax copied from the current one.

Wrong values are mostly a 401(k) pre-tax balance written as the total when part of it is Roth (21), and
children's costs given to the wrong child. On the hand-written descriptions the model is as accurate as on
generated ones, but every spelled-out number in an unfamiliar form trips it ("about 20 years and 7 months to
go" read as 20 payments), and it fills fields from another part of a sentence ("$168,000 left on the mortgage"
also given as the home's down payment).

What did not close the gap, measured on the same answers: the grounding filter and the attribution check
(the invented values are written in the text, given to the wrong field); a stricter gate (0.95: 1.25 to 1.13
invented a household); the model's own confidence (dropping values whose least likely token is under 0.95 halves
the invented fields on held-out phrasings but costs 12 points of accuracy); and more of the same data (300 to
600 households raised accuracy from 0.934 to 0.961 and did not lower the invented rate).

The omitted-facts adapter (validation 0-119) learned "not stated" for the analogy cases: its invented fields
fall from 136 to 29, and the spouse's retirement age, the per-child fields and marketplace cover no longer
lead them (what remains is mostly a 401(k)'s Roth part). It also learned to leave out facts that are stated:
missed facts rise from 215 to 485, led by work status (21), the home (value, mortgage, kind, property tax,
about 15 each) and the brokerage account (14 each), so more is asked for (missing-list precision 0.53 against
0.65).
