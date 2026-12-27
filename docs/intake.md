# Intake: from a description to a household

`src/life_model_gym/intake/` reads a plain-language description of a household into a form, **asks for what is missing
and never invents a value**, has a person confirm what was read, and hands the household to [the adviser](adviser.md).

## Quick start

Write the household down in a text file, in your own words: ages, work and pay, accounts, home, debts, spending and plans.
Then:

```bash
pip install "life-model-gym @ git+https://github.com/sw23/life-model-gym"   # 0.1.0a1 on PyPI does not have it yet
python -m life_model_gym.intake description.txt --extractor pattern
```

The command reads the file, asks you to confirm what it read, asks for what is missing, and prints the adviser's report.
The advice takes 10 to 30 minutes on one core (`--workers` divides that, `--budget quick` is shorter). Everything runs
on your machine with the network disabled, and the description is never changed.

**Two readers.** On generated descriptions, `pattern` reads about 68% of the facts, so expect many questions; it needs
nothing more. `model`, the default, is a fine-tuned language model that reads about 93%. It needs the package's `intake`
extra, its base model in the local Hugging Face cache, and the adapter. **The adapter is not published**, so without
one in `checkpoints/intake/selected/` the command stops and names `--extractor pattern`;
[Fine-tuning](intake_lab.md#fine-tuning) says how to train one.

## The parts

| Module | What it does |
|---|---|
| `session.py` | `python -m life_model_gym.intake FILE`: read, review, ask, build, advise |
| `form.py` | `IntakeForm` and its parts; `spec_to_form`, `form_to_spec`; what is asked for and what is assumed |
| `extractors.py` | the pattern reader (no model), and the `oracle` and `empty` readers the scoring uses |
| `model_extractor.py` | the language-model reader: prompts, grounding in the text, assembly of the form |
| `adapter.py` | the fine-tuned reader at run time: an adapter checked against its manifest |
| `review.py` | what a person confirms, in order of what is most likely wrong and matters most |
| `written.py`, `names.py` | numbers, dates, states and months as people write them |

How the readers are scored and the model is trained is in [Scoring and training the readers](intake_lab.md).

## From a description to advice

```bash
python -m life_model_gym.intake DESCRIPTION.txt [--extractor model|pattern] [--review N|all] [--unattended]
    [--profile NAME] [--budget default|quick] [--workers K] [--tradeoffs] [--out REPORT] [--save SESSION]
    [--resume SESSION]
```

`session.py` runs one household from its description to the adviser's report, on this machine:

1. **Read** the description. A real household's description may lie in `my-models/`, and so may `--resume`: both are
   inference-time inputs, read and never written.
2. **Draft** the form with the selected adapter, or with `--extractor pattern` the pattern matcher (no model is
   loaded; the command works without the adapter). A missing or mismatched adapter, or a base model not in the
   cache, stops with a message naming `--extractor pattern`.
3. **Review** (`review.py`): the top 25 items of the draft by priority are read back with the sentence each came
   from (`--review N`, `--review all`). A review of none needs `--unattended`, which prints a warning that the
   values were not confirmed, before the summary and again at the end.
4. **Questions**: every field the form builder still requires is asked, one at a time, with its listed default
   shown when one applies (Enter accepts it; `form.asked_defaults`, `form_to_spec(..., accept_defaults=...)`).
   A value is read like one written in a description ("$2,500 a month", "in 20 years"); a list by how many (or
   "none"; debts by their kinds), the stock and bond mix as "60/40". Then the defaults the builder lists for
   everything else not stated are shown: Enter accepts them all, a number answers one instead.
5. **Build** the household spec (`form_to_spec`).
6. **Advise**: `life_model_gym.baselines.adviser.advise.advise(spec, profile, budget=..., workers=...)`, its public entry point, and its
   text report. `--tradeoffs` also tries the trade-off remedies, and the limit flags say what the household will not
   accept, as in `python -m life_model_gym.baselines.adviser`.

Before the advice the report says where every value of the household comes from: **confirmed** (or
**corrected**) by the person in the review, **answered** by them, a **listed default** they accepted, or, only
for what the review budget did not reach (or with `--unattended`), **drafted from the description and not
confirmed**. The fixed modelling rules (`form.CONVENTIONS`) are counted, not listed: they are not facts about the
household. A fact the description states but the draft missed is not shown for confirmation; it is asked for
only if the builder requires it, else it takes its listed default.

The whole session runs under `network_disabled()`. `--out` (the report) and `--save` (the session, after the
review and after the questions) are written only where the adviser writes reports
(`life_model_gym.baselines.adviser.advise.check_output_path`: refused inside the repository unless git-ignored, and never the
description itself), and the report never over a saved session; `--resume` continues a saved session without asking again, and is refused for another
description.

**Measured** (a smoke check, not a rate): validation households 0-9, the selected adapter, the oracle
confirmer at the default 25 items, the household's own values as the answers, and the adviser at its `quick`
budget on one worker (the default budget would have taken about three hours for the twenty runs).

- Wall time a household: the draft 10 s (median; 14 s at most, the model loaded once in 3 s), the review and the
  questions under 0.1 s with the oracles (a person's reading time is not measured), the advice 496 s (median;
  1,208 s at most).
- Questions asked: median 4.5 a household (0 to 12), most often a work status, pay, a spouse's sex and the
  home's value; about 35 listed defaults accepted a household.
- Against the adviser on the household's own spec: the same status in 9 of 10 (one household came out failing
  instead of at risk) and the same next step in 5 of 10. The built spec differs from the generated one wherever a
  listed default stands in for a detail the description does not state, and the two searches run on different
  specs, so their sampled steps can differ.
- Limits: the review figures behind the 25-item default come from an oracle confirmer on 120 validation and 120
  test households of one seed; a person will miss some wrong values. Facts the draft missed are asked only when
  required.

## The form

`IntakeForm` is a tree of dataclasses (JSON in and out) in which every field is optional, `null` meaning "not
stated". Its fields were chosen by reading what `households/build.py` writes into a spec, so the form
covers every generated household:

- **household**: `state`; `adults` (the person describing first, then a spouse); `children` (born: `age`; planned:
  `due_year`; birth month, yearly cost, care, college, 529 balance and contribution); `spending` (living spending a
  year, the retirement ratio, what a surviving spouse keeps, later steps in spending); `allocation` (stocks, bonds,
  cash); `economy` (assumed inflation, wage growth, stock, bond and cash returns, home prices); `plans` (a home
  purchase, a one-time cost, a cost lasting a few years);
- **each adult**:
  - age, birth month, sex;
  - `work` (`employee`, `self_employed`, `not_working`, `retired`) and pay (salary, or a business's net profit);
  - bonus and stock pay (yearly grant, vesting, earlier grants, stock purchase plan);
  - payroll health premium and employer HSA money;
  - retirement age and an early retirement;
  - a 401(k) (pre-tax and Roth balances, deferrals, match tiers), an IRA (with a SEP contribution), a Roth IRA
    (maxed or a yearly amount), an HSA, a pension (in pay, or a formula);
  - Social Security (claim age, career start and end, final pay, the earnings record, the spousal benefit);
  - life, disability, long-term-care and marketplace health insurance;
  - an upcoming pay change, the end of a job and the next job;
- **money**:
  - `cash`: checking and savings balances and rates, and the cash kept in checking;
  - `brokerage`: value, cost basis, tax lots, dividend yield;
  - `bonds`: CDs, Treasuries, I bonds and bond funds;
  - `housing`: rent, or the home's value, price, costs and mortgage;
  - `debts`: card, student and car loans, by balance and time left or by original terms.

Two kinds of field sit side by side:

- **What a person says**: "we owe about 180k on the mortgage at 6.1%, 22 years to go".
- **Statement detail** (`metadata["detail"]`): an earnings record by year, tax lots, a bonus's range, each
  earner's share of the household's spending change at retirement, a disability policy's covered amount.

`spec_to_form` fills in both: the summaries are computed from the detail, such as a loan's balance from its
original terms, or a career summary fitted to the earnings record. When both are given, the detail wins.

### What the form leaves out, and why

None of these is a fact about the household. `form_to_spec` writes each by a fixed rule, listed in
`form.CONVENTIONS` and returned with every result:

- **Identifiers and placeholder labels**: `adult1`, `job1` / "Employer A", `child1`, `checking`, `k401_1`,
  "Example Bank", ...
- **Modelling choices the generator makes for every household**:
  - stochastic mortality, medical costs and Medicare from 65;
  - growth with the economy, default W-4 withholding, estimated tax for a business;
  - full retirement age by birth year;
  - an even split of a couple's spending;
  - the yearly sweep above the cash floor;
  - the fixed terms of a marketplace policy.
- **Provenance**: `meta.name`, `meta.description` (which holds the generator's facets) and `meta.seed`. These are
  passed through `form_to_spec(..., meta=...)` when comparing; otherwise the name is "Household from intake" and the
  seed is 0.
- **One construction-order rule**: a marketplace policy in force now is listed before or after the person's other
  policies in the order the generator writes it (first when both this adult and the first adult are under 65).

Two adults are always a married couple filing jointly, as in the generator. Anything outside what the generator
writes (a second job, another country, an account kind the form has no field for) makes `spec_to_form` raise
`UnsupportedSpec`.

## Missing fields and assumptions

`form_to_spec(form)` returns an `IntakeResult` holding `spec`, `missing`, `assumptions` and `conventions`. Every
field is either stated, required and asked for, or defaulted and listed. Nothing is filled in silently.

- **`missing`**: the required fields that were not stated, each with a question ("How much is in your checking
  account?"). When any is missing there is no spec. The required fields are:
  - the state;
  - each adult's age and work;
  - a worker's pay and retirement age;
  - checking;
  - housing (rent or own, then the rent, or the value and whether there is a mortgage);
  - living spending;
  - for anything stated, what defines it: a 401(k)'s balance, a loan's rate with its balance and payments left (or
    its amount and start), a child's age, a policy's premium, a pension's benefit or formula, a planned purchase's
    year, price and rate;
  - a retiree's final pay, unless the earnings record is given or they take the spousal benefit;
  - **the asked defaults** (`form.ASKED`, below): optional fields whose default can change the advice. Each is
    required whenever the thing it describes is stated (a child's yearly cost when there is a child, the savings
    rate when there is money in savings), and is answered "none" by 0 or `[]` (no bonus, no HOA dues, no debts).
- **`assumptions`**: every other optional field that was not stated, named with the value used.
  - `kind="value"` is a value filled in: covered work since 22; three months of spending kept in checking; home
    insurance 0.5% of value with upkeep 1% of value; a survivor keeping 70% of the couple's spending; and more.
  - `kind="absent"` is something taken not to exist: no HSA, no Roth IRA contributions, no planned purchase.

  `form.DEFAULTS` holds the values. They are round planning placeholders chosen to be visible in a report, not
  estimates. The form a typical complete description states lists a median of 30 assumptions (35
  before the asked defaults); one stating every fact the describer can write, 17.
- `form_from_dict` refuses an unknown key, a wrong type, a value outside its range, and facts that cannot hold
  together: a 401(k) without a job, a child both born and due, a third adult, two debts of one kind, an early
  retirement after the planned one. The checks are listed in `form_problems`.

## Which defaults are asked for

A default that can change the advice is asked for, not assumed, and which ones those are is measured
(`python -m life_model_gym.intake_lab ablate --households 60 --workers 3`, `ablation.py`):

- **Measurement**: 300 generated households (60 of each split, root seed 0). For each defaultable field, or a few
  fields that only make sense together, the field is blanked in the household's complete form so its default
  applies, and the rebuilt spec is projected against the generated one as in [the round trip](intake_lab.md#round-trip) (every adult
  living to 90; net worth ten years in, lifetime taxes, shortfall years).
- **What is measured**: the defaults of a thing that is stated, and the two lists the form can state as empty
  (children, debts). An account, policy or plan a description does not mention at all is an omitted fact, not a
  default, and is not measured.
- **The rule**: a field is promoted to asked when its default changes whether **any** household runs short, or
  when its **median** gap in net worth ten years in or in lifetime taxes exceeds **2%** (`PROMOTE_MEDIAN_GAP`).
- **Promoted** (`form.ASKED`, each with its question):
  - each adult's birth month, sex and Social Security claim age, and the spousal benefit when there is no own work
    record;
  - a bonus (0 for none), yearly stock grants, the stock purchase plan's contribution;
  - the payroll health premium (0 for none), the 401(k) deferral;
  - a pension's cost-of-living increase, a long-term-care benefit's growth;
  - marketplace cover for anyone stopping work before 65, and its premium;
  - a job's end month and severance (0 for none), the next job's month;
  - children (or none) and each child's yearly cost and college cost;
  - property tax and HOA dues (0 for none);
  - debts (or none), the card payment, a car or student loan's term;
  - the savings balance, the brokerage's dividend yield (0 for none), the stock and bond mix;
  - the retirement spending ratio, and later steps in spending for a retired household.
- **Not asked although promoted**: the economy block (`form.NOT_ASKED`). It is the projection's market assumption,
  the adviser's choice (the engine's packaged economy unless the person asks for another), not a fact about the
  household, so it stays a listed default.
- **Asked for what they cost** (`form.ASKED_FOR_COST` and the savings rate; the measurement is
  [below](intake_lab.md#what-the-rebuilt-household-costs)): the employer's match ("50% up to 6%", or none), a pension's survivor share
  when there is a spouse, and the savings rate even when the account is opened empty, since each year's spare cash is
  swept into it. The ablation passed them over because their median effect is small; for a few households it is not. The
  generated descriptions and the fine-tuned model predate the first two, so a description may leave them unsaid.
- **Not promoted**: home upkeep and insurance, a planned home's costs, the survivor share, the
  disability terms and others. No status changes, and median gaps under 2% (home upkeep: 0.4% and 0.2%).
- **The loan summary**: blanking a loan's original terms, so it is built from its balance and payments left, changes
  nothing (0 gap in all 88 households with a mortgage and all 167 with a car or student loan). That agrees with a
  separate check: the balance and payments left that `spec_to_form` computes (the first payment the month after origination) equal the
  engine's own schedule to the cent on every loan checked.

| Default blanked | Present | Net worth gap: median / p90 | Lifetime taxes gap: median / p90 | Largest shortfall-years change | Status changes | Promoted |
|---|---|---|---|---|---|---|
| `adults[].birth_month` | 300 (100%) | 0.3% / 6.2% | 3.9% / 24.2% | 19 | 3 | yes |
| `adults[].sex` | 300 (100%) | 0.0% / 0.0% | 0.0% / 2.1% | 9 | 4 | yes |
| `adults[].retirement_age (not working, retired)` | 159 (53%) | 0.0% / 0.0% | 0.0% / 0.0% | 0 | 0 |  |
| `adults[].bonus_pct (no bonus)` | 68 (23%) | 7.0% / 21.8% | 13.9% / 37.1% | 9 | 1 | yes |
| `adults[].bonus_range_pct` | 32 (11%) | 0.6% / 1.6% | 1.2% / 3.8% | 1 | 0 |  |
| `adults[].stock.refresher_annual` | 53 (18%) | 9.2% / 23.3% | 14.0% / 52.7% | 14 | 2 | yes |
| `adults[].stock.vesting_years` | 53 (18%) | 0.0% / 0.0% | 0.0% / 0.0% | 0 | 0 |  |
| `adults[].stock.espp_contribution_pct` | 23 (8%) | 0.1% / 0.3% | 0.1% / 1.3% | 1 | 1 | yes |
| `adults[].health_premium_monthly` | 154 (51%) | 2.0% / 5.5% | 2.8% / 12.1% | 3 | 0 | yes |
| `adults[].employer_hsa_annual` | 14 (5%) | 0.7% / 2.3% | 0.0% / 0.1% | 2 | 0 |  |
| `adults[].k401.roth_balance` | 182 (61%) | 0.0% / 7.8% | 0.0% / 0.0% | 5 | 0 |  |
| `adults[].k401.pretax_contrib_pct` | 182 (61%) | 1.3% / 7.5% | 0.8% / 7.8% | 12 | 3 | yes |
| `adults[].k401.roth_contrib_pct` | 57 (19%) | 0.0% / 2.1% | 0.0% / 1.3% | 2 | 0 |  |
| `adults[].k401.match` | 182 (61%) | 1.0% / 5.6% | 0.4% / 4.6% | 8 | 0 |  |
| `adults[].roth_ira contributions` | 12 (4%) | 0.3% / 0.4% | 0.7% / 7.7% | 1 | 0 |  |
| `adults[].hsa.coverage` | 94 (31%) | 0.0% / 0.0% | 0.0% / 0.0% | 0 | 0 |  |
| `adults[].hsa.contribution_annual` | 13 (4%) | 0.4% / 0.9% | 0.6% / 10.7% | 0 | 0 |  |
| `adults[].pension.vesting_years` | 80 (27%) | 0.0% / 0.0% | 0.0% / 0.0% | 0 | 0 |  |
| `adults[].pension.years_of_service (in pay)` | 36 (12%) | 0.0% / 0.0% | 0.0% / 0.0% | 0 | 0 |  |
| `adults[].pension.final_salary_annual` | 44 (15%) | 0.0% / 0.0% | 0.0% / 0.0% | 0 | 0 |  |
| `adults[].pension.start_age` | 80 (27%) | 0.0% / 0.0% | 0.0% / 0.0% | 0 | 0 |  |
| `adults[].pension.cola_pct` | 80 (27%) | 0.3% / 4.8% | 3.2% / 19.2% | 6 | 1 | yes |
| `adults[].pension.survivor_pct` | 49 (16%) | 0.0% / 0.0% | 0.0% / 4.0% | 2 | 0 |  |
| `adults[].social_security.claim_age` | 300 (100%) | 0.0% / 7.8% | 0.8% / 15.8% | 7 | 3 | yes |
| `adults[].social_security.career_start_age (employee)` | 217 (72%) | 0.0% / 0.0% | 0.0% / 0.2% | 0 | 0 |  |
| `adults[].social_security.earnings_record (career summary used)` | 163 (54%) | 0.0% / 0.0% | 0.0% / 0.0% | 0 | 0 |  |
| `adults[].social_security record and summary (self-employed)` | 39 (13%) | 0.0% / 0.0% | 0.1% / 0.3% | 0 | 0 |  |
| `adults[].social_security.spousal_benefit` | 200 (67%) | 0.0% / 12.5% | 0.0% / 21.4% | 21 | 8 | yes |
| `adults[].life_insurance.term_years` | 120 (40%) | 0.3% / 4.4% | 0.1% / 1.3% | 1 | 0 |  |
| `adults[].life_insurance.issue_year` | 177 (59%) | 0.2% / 2.3% | 0.0% / 1.2% | 4 | 0 |  |
| `adults[].life_insurance whole-life values` | 57 (19%) | 1.9% / 9.1% | 0.0% / 0.0% | 0 | 0 |  |
| `adults[].disability_insurance.benefit_pct` | 47 (16%) | 0.0% / 0.0% | 0.0% / 0.0% | 0 | 0 |  |
| `adults[].disability_insurance.benefit_max_monthly` | 47 (16%) | 0.0% / 0.0% | 0.0% / 0.0% | 0 | 0 |  |
| `adults[].disability_insurance.coverage_amount` | 47 (16%) | 0.0% / 0.0% | 0.0% / 0.0% | 0 | 0 |  |
| `adults[].disability_insurance.elimination_months` | 47 (16%) | 0.0% / 0.0% | 0.0% / 0.0% | 0 | 0 |  |
| `adults[].disability_insurance.coverage_end_age` | 47 (16%) | 0.0% / 0.0% | 0.0% / 0.0% | 0 | 0 |  |
| `adults[].ltc_insurance.elimination_months` | 61 (20%) | 0.0% / 0.0% | 0.0% / 0.3% | 1 | 0 |  |
| `adults[].ltc_insurance.benefit_growth_pct` | 61 (20%) | 0.0% / 0.0% | 0.0% / 4.1% | 3 | 1 | yes |
| `adults[].marketplace_plan (default plan)` | 182 (61%) | 0.3% / 8.8% | 0.8% / 28.4% | 19 | 1 | yes |
| `adults[].marketplace_plan.premium_annual` | 225 (75%) | 0.2% / 4.4% | 0.2% / 4.7% | 9 | 1 | yes |
| `adults[].marketplace_plan.deductible` | 225 (75%) | 0.0% / 0.0% | 0.0% / 0.1% | 1 | 0 |  |
| `adults[].marketplace_plan.oop_max_annual` | 225 (75%) | 0.0% / 0.0% | 0.0% / 0.0% | 0 | 0 |  |
| `adults[].marketplace_plan.benchmark_monthly` | 225 (75%) | 0.0% / 1.5% | 0.0% / 6.6% | 2 | 0 |  |
| `adults[].marketplace_plan.start_age` | 89 (30%) | 0.0% / 0.0% | 0.0% / 0.0% | 1 | 0 |  |
| `adults[].job_end.month` | 44 (15%) | 3.5% / 17.8% | 2.3% / 14.0% | 3 | 0 | yes |
| `adults[].job_end.reason` | 44 (15%) | 0.0% / 0.0% | 0.0% / 0.0% | 0 | 0 |  |
| `adults[].job_end.severance` | 37 (12%) | 2.4% / 9.3% | 2.3% / 8.3% | 7 | 0 | yes |
| `adults[].next_job.month` | 44 (15%) | 3.0% / 14.2% | 3.5% / 45.4% | 19 | 1 | yes |
| `children (none)` | 300 (100%) | 2.3% / 24.4% | 3.8% / 138.3% | 8 | 2 | yes |
| `children[].birth_month` | 179 (60%) | 0.2% / 1.2% | 0.1% / 0.7% | 2 | 0 |  |
| `children[].annual_cost` | 179 (60%) | 7.5% / 56.0% | 1.8% / 32.7% | 67 | 15 | yes |
| `children[].college_annual` | 179 (60%) | 0.8% / 37.9% | 3.0% / 38.9% | 50 | 17 | yes |
| `children[].care_annual` | 72 (24%) | 2.0% / 7.4% | 0.7% / 4.7% | 2 | 0 |  |
| `housing.purchase_price` | 163 (54%) | 0.0% / 0.0% | 0.0% / 0.0% | 0 | 0 |  |
| `housing.down_payment` | 88 (29%) | 0.0% / 0.0% | 0.0% / 0.0% | 0 | 0 |  |
| `housing.property_tax_pct` | 163 (54%) | 0.8% / 3.4% | 0.4% / 3.2% | 4 | 1 | yes |
| `housing.insurance_pct` | 163 (54%) | 0.3% / 1.4% | 0.1% / 1.1% | 2 | 0 |  |
| `housing.maintenance_annual` | 163 (54%) | 0.4% / 1.6% | 0.2% / 1.7% | 4 | 0 |  |
| `housing.hoa_monthly` | 55 (18%) | 2.2% / 10.3% | 1.2% / 14.5% | 16 | 1 | yes |
| `housing.mortgage.term_years` | 88 (29%) | 0.0% / 2.2% | 0.0% / 0.2% | 1 | 0 |  |
| `housing.mortgage by balance and months left` | 88 (29%) | 0.0% / 0.0% | 0.0% / 0.0% | 0 | 0 |  |
| `debts (none)` | 300 (100%) | 1.8% / 11.9% | 0.5% / 5.0% | 6 | 1 | yes |
| `debts[credit_card].credit_limit` | 113 (38%) | 0.0% / 0.0% | 0.0% / 0.0% | 0 | 0 |  |
| `debts[credit_card].payment_monthly` | 113 (38%) | 0.9% / 2.9% | 0.4% / 1.8% | 2 | 1 | yes |
| `debts[student_loan].loan_type` | 101 (34%) | 0.0% / 0.0% | 0.0% / 0.0% | 0 | 0 |  |
| `debts loan term` | 167 (56%) | 0.2% / 2.1% | 0.0% / 1.2% | 2 | 1 | yes |
| `debts loans by balance and months left` | 167 (56%) | 0.0% / 0.0% | 0.0% / 0.0% | 0 | 0 |  |
| `cash.checking_interest_pct` | 300 (100%) | 0.1% / 2.3% | 0.2% / 2.5% | 3 | 0 |  |
| `cash.savings_balance` | 217 (72%) | 0.0% / 68.4% | 0.0% / 34.4% | 32 | 13 | yes |
| `cash.savings_interest_pct` | 217 (72%) | 4.1% / 20.5% | 19.4% / 81.1% | 19 | 12 | yes |
| `cash.keep_in_checking` | 300 (100%) | 0.2% / 0.8% | 0.2% / 1.6% | 1 | 0 |  |
| `brokerage.cost_basis` | 83 (28%) | 0.0% / 0.5% | 0.1% / 3.8% | 0 | 0 |  |
| `brokerage lots (value and basis used)` | 83 (28%) | 0.0% / 0.1% | 0.0% / 0.5% | 0 | 0 |  |
| `brokerage.dividend_yield_pct` | 35 (12%) | 0.9% / 1.5% | 9.0% / 27.3% | 0 | 0 | yes |
| `bonds[cd].penalty_months` | 45 (15%) | 0.0% / 0.0% | 0.0% / 0.0% | 0 | 0 |  |
| `bonds[i_bond].purchased` | 37 (12%) | 0.0% / 0.0% | 0.0% / 1.6% | 0 | 0 |  |
| `bonds[bond_fund].cost_basis` | 40 (13%) | 0.0% / 0.0% | 0.0% / 0.0% | 0 | 0 |  |
| `allocation (engine default)` | 252 (84%) | 3.7% / 22.0% | 2.1% / 59.6% | 15 | 8 | yes |
| `allocation bond and cash split` | 252 (84%) | 0.0% / 0.9% | 0.0% / 0.6% | 1 | 0 |  |
| `economy (engine's packaged economy)` | 240 (80%) | 9.6% / 65.5% | 17.4% / 99.6% | 46 | 38 | yes |
| `spending.survivor_keeps_pct` | 200 (67%) | 0.0% / 0.0% | 0.0% / 0.1% | 1 | 0 |  |
| `spending retirement change (ratio and per-earner steps)` | 239 (80%) | 0.0% / 5.1% | 1.3% / 6.1% | 20 | 10 | yes |
| `adults[].retirement_spending_change_pct (household ratio used)` | 239 (80%) | 0.0% / 0.0% | 0.0% / 0.0% | 0 | 0 |  |
| `spending.later_steps` | 25 (8%) | 0.4% / 7.5% | 3.6% / 36.9% | 0 | 0 | yes |
| `plans.home_purchase.down_payment` | 116 (39%) | 0.5% / 1.8% | 0.1% / 0.7% | 0 | 0 |  |
| `plans.home_purchase.term_years` | 116 (39%) | 0.0% / 0.5% | 0.0% / 0.4% | 1 | 0 |  |
| `plans.home_purchase.property_tax_pct` | 116 (39%) | 0.6% / 2.5% | 0.4% / 3.1% | 2 | 0 |  |
| `plans.home_purchase.insurance_pct` | 116 (39%) | 0.2% / 1.0% | 0.1% / 1.0% | 1 | 0 |  |
| `plans.home_purchase.maintenance_annual` | 116 (39%) | 0.3% / 1.0% | 0.2% / 0.8% | 1 | 0 |  |
| `plans.home_purchase.hoa_monthly` | 30 (10%) | 1.9% / 4.8% | 1.1% / 7.9% | 1 | 0 |  |

## How it works

- **Small questions, derived from the schema.** The form is cut into sections read from the field metadata at
  run time: the household (state, number of adults, "no other debts", and in prompt version 2 the number of
  children); each adult's own facts; each object of an adult (stock pay, 401(k), IRA, Roth IRA, HSA, pension,
  Social Security, each policy, a pay change, the end of a job, the next job); the housing and the mortgage;
  each kind of debt and of fixed-income holding; spending, cash, the brokerage account, the allocation, the
  economy and each plan; and the children (one list in version 1, one section per child in version 2). Each
  question lists its fields with the schema's description, unit and allowed values, and asks for one JSON
  object with null for anything not stated. Statement detail is never asked for.
- **A gate before each optional section.** Every section but the household's and each adult's own facts is
  gated: the model's probability of "yes" against "no" to "does the description state anything about this?" is
  read from the next token, and the JSON is asked for only above 0.5. A stricter threshold can be scored from
  the same raw answers.
- **Decoding.** Greedy, with a bound on new tokens by the number of fields. The description is encoded once and
  every question continues from it in one batch, with explicit positions.
- **Parsing.** The first balanced `{...}`, with code fences, trailing commas and Python literals allowed. A
  truncated or malformed answer contributes nothing.
- **Types (always on).** A value is coerced to its kind or dropped; whatever `form_from_dict` refuses is removed,
  so every output validates.
- **Grounding filter (switchable).** A number is kept only if it can be traced to a number written in the
  description (digits, `85k`, `1.2 million`, number words, month names, "next year", ...), directly or by a
  conversion within its sentence (times 12, divided by 12, 100 less, a difference). An age may be the adult's
  own age plus or less a written number. A zero needs a sentence stating one that shares a word with the field.
- **No defaults.** The extractor never calls `form_to_spec` and never fills a default.

## Review: a draft a person confirms

`review.py` puts a review stage between extraction and the form builder, so the model's form can be used as a
first draft that a person confirms.

- **Items.** `draft_items(extractor, text)` gives one item per filled leaf of the draft (a value, an object's
  presence, a list's count): its field in words, the value, and the **quote**, the sentence of the description
  that supports it (the sentence holding the words the model copied; else the one writing its number, naming
  its category or stating its zero that shares most words with the field; an object's presence is quoted by
  one of its values). A value no sentence supports has no quote, itself a warning sign.
- **Priority**, from what is known at run time only, with fixed weights (`WEIGHTS`): the model's probability for
  the value's tokens and for its section's gate; no quote; a quote that does not name what its section is
  about (a mortgage's payments left quoted from the car loan's sentence); the other adult's twin (the same
  field and value for both adults); a child's field; a split balance (a 401(k)'s pre-tax and Roth parts); the
  fields the model was measured to fill by analogy (a spouse's retirement age, marketplace cover, a retiree's
  final pay, a sex, a work status, a planned home's property tax); the field's impact (a default the ablation
  found to move the advice, `form.ASKED`); an object's presence.
- **Review.** `review(draft, items, confirmer, budget=k)` shows the first `k` items (all with no budget) to a
  confirmer, a callable from an item to a `Decision`: keep, correct (with the value) or reject as not stated.
  A rejection removes the leaf and everything under it, so a required field is then asked for by
  `form_to_spec`; items under a removed leaf are not shown. `confirm_draft` runs extraction, review and the
  form builder.
- **Confirmers.** `oracle_confirmer(expected)` answers from a description's expected form (measurement and
  tests). `terminal_confirmer()` reads each item back ("second adult: retirement age = 65, from: '...'"):
  Enter keeps it, "n" says it was not stated, anything else is the right value, read like an answer written in
  a description ("$2,500 a month", "in 20 years"). `python -m life_model_gym.intake.review DESCRIPTION.txt
  [--budget N]` drafts a description with the selected adapter, offline, and reads it back.

## Prompt versions

`PROMPT_VERSION` is 2. Version 1 is kept (`sections(1)`, `ModelExtractor(..., prompt_version=1)`, the named
extractors `qwen2_5_1_5b`, `qwen2_5_0_5b`, `smollm2_135m` and their `_ungrounded` twins), and a test pins its
prompt texts, so its numbers can be reproduced. Version 2 (`qwen2_5_1_5b_v2`, and every adapter) changes three
things:

1. **Values as written, converted in code** (`written.py`). Amounts are asked for as written, with their scale
   and period ("$2,917 /month", "184 grand"), spans of months as written ("22 years left"), years and ages
   relative to now as written ("next year", "in four years"), months by name. The code converts: a monthly
   figure for a yearly field times 12 (and the reverse, to the cent), years to months, a relative year from the
   year the description is written in, a relative age from the adult's own age. A plain number is taken as
   already in the form's unit.
2. **Children one at a time.** The household's question asks how many children there are; then one gated
   section per child (born children oldest first, then planned ones), up to four.
3. **The attribution check** (on with grounding, `attribution=False` to turn it off). In a couple's
   description, a number given to one adult that only sentences naming the other adult write ("my wife's
   401k has ...", "Adult 2 ...") is dropped. A sentence about both, or about "we", judges nothing.

Version 2's grounding also accepts an answer copied word for word from the text, a zero sharing a word with the
section's subject ("an HSA with zero"), 100% from "all", "everything" or "the same", and an empty list ("no
later steps") only from a sentence stating none that shares a word with the list's field. A plain number (not a
string) must itself be written: the code does every conversion. With `trust_gate=True` a gated section answered
after a yes keeps its object even when it holds no value ("I have an IRA too"); it is off by default, adapters
included, because on validation it invented slightly more than it recovered. `min_confidence` (off) drops a
value whose least likely generated token is below it; the token probabilities are kept with the raw answers
(`<section>#p`).

## Running it offline

The models are read from the local Hugging Face cache only. The loader sets `HF_HUB_OFFLINE=1`,
`TRANSFORMERS_OFFLINE=1` and `HF_HUB_DISABLE_TELEMETRY=1` and passes `local_files_only=True`. A model that is not
cached raises `ModelNotCached`; nothing is downloaded. Scoring runs under `network_disabled()` like every intake
command, and a test loads the 135M model under it and checks that no socket was opened.

```bash
python -m life_model_gym.intake_lab score --extractor life_model_gym.intake.model_extractor:qwen2_5_1_5b --split validation --households 60
python -m life_model_gym.intake_lab score --extractor life_model_gym.intake.model_extractor:qwen2_5_1_5b_ungrounded --split validation --households 60
```

The names are `qwen2_5_1_5b`, `qwen2_5_0_5b` and `smollm2_135m` (prompt version 1), and `qwen2_5_1_5b_v2`
(version 2), each with an `_ungrounded` twin; `life_model_gym.intake_lab.finetune:qwen2_5_1_5b_lora` loads the selected
adapter. In Python,
`ModelExtractor(LocalModel(name, device=...))` gives one extractor. Its `.variant(grounding=...,
gate_threshold=...)` scores another setting from the same memoised generations. The device is MPS when available
(float16), else the CPU (float32). MPS measured 2 to 4 times faster than the CPU on all three models.

## Models and licences

As read from the local cache (the cache holds no model cards):

| Model | Licence |
|---|---|
| `Qwen/Qwen2.5-1.5B-Instruct` | Apache License 2.0: the cached `LICENSE` file ("Copyright 2024 Alibaba Cloud") |
| `Qwen/Qwen2.5-0.5B-Instruct` | not recorded in the cache: no `LICENSE` or model card was downloaded with it |
| `HuggingFaceTB/SmolLM2-135M-Instruct` | not recorded in the cache: no `LICENSE` or model card was downloaded with it |

Check the licences of the last two at their source before any use beyond this measurement.

## Limitations

- Every score but the twelve hand-written cases is on generated descriptions, and the model was trained on the
  describer's templates; the held-out phrasings and the hand-written spot check show the accuracy carries over
  to unseen phrasings, but twelve cases are too few for a rate.
- One training run, one seed; the learning curve is snapshots of it.
- The end-to-end comparison answers the adviser's questions with the household's exact values and runs one
  deterministic projection; it says nothing about how a person would answer.
- The confirmation measurements use an oracle confirmer that always answers right. A person reading values
  back will miss some wrong ones and wave some through; the figures are the best a review of `k` items can do.
- The review's priority weights are fixed by hand. The off-topic signal was added after looking at validation
  errors; test households 120-239, scored once afterwards, are the unbiased check.
