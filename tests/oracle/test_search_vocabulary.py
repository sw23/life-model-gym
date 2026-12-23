# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""The search's step vocabulary: the base vocabulary by default, exactly as before, and the extended one on request,
recorded in the result."""

import copy
import json
import unittest

from life_model_gym.actions.steps import EXTENDED_EFFICIENCY_FAMILIES, applicable_steps
from life_model_gym.oracle.limits import HouseholdLimits
from life_model_gym.oracle.search import RESULT_VERSION, SearchResult, format_result, search_household
from tests.oracle.test_search import MATCH_UNUSED, SMALL

#: One: the suite runs in parallel already. A test about several workers names its own number.
WORKERS = 1

#: The unused match, with a short run and a card carrying a balance (so ``save`` and ``card`` steps apply).
SAVER = copy.deepcopy(MATCH_UNUSED)
SAVER["meta"]["end_year"] = 2034
SAVER["people"][0]["debts"] = [
    {"kind": "credit_card", "id": "alex_card", "credit_limit": 8000, "balance": 2500, "rate_pct": 22}
]
CANDIDATES = ["k401:alex_401k:6,pre@now", "save:alex:10@now", "card:alex_card:full@now"]


class TestVocabulary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = search_household(SAVER, candidates=CANDIDATES, budget=SMALL, root_seed=4, workers=WORKERS)
        cls.named = search_household(
            SAVER, candidates=CANDIDATES, budget=SMALL, root_seed=4, workers=WORKERS, vocabulary="base"
        )
        cls.extended = search_household(
            SAVER, candidates=CANDIDATES, budget=SMALL, root_seed=4, workers=WORKERS, vocabulary="extended"
        )

    def test_the_base_vocabulary_is_the_default_and_reads_as_before(self):
        self.assertEqual(self.base.to_dict(timing=False), self.named.to_dict(timing=False))
        data = self.base.to_dict(timing=False)
        self.assertNotIn("vocabulary", data)  # a base result has the fields it had before the vocabulary existed
        self.assertEqual((data["version"], RESULT_VERSION), (7, 7))
        self.assertEqual(self.base.vocabulary, "base")
        self.assertNotIn("vocabulary", format_result(self.base))

    def test_a_base_search_does_not_score_steps_outside_its_vocabulary(self):
        statuses = {c.step: (c.gains["balanced"].status, c.trials, c.error) for c in self.base.candidates}
        for token in CANDIDATES[1:]:
            status, trials, error = statuses[token]
            self.assertEqual((status, trials), ("invalid", 0), token)
            self.assertIn("not in the base vocabulary", error)
        self.assertNotEqual(statuses[CANDIDATES[0]][0], "invalid")

    def test_an_extended_search_scores_them_and_records_its_vocabulary(self):
        statuses = {c.step: c.gains["balanced"].status for c in self.extended.candidates}
        self.assertFalse(any(s == "invalid" for s in statuses.values()), statuses)
        self.assertEqual(self.extended.vocabulary, "extended")
        text = self.extended.to_json()
        self.assertEqual(json.loads(text)["vocabulary"], "extended")
        loaded = SearchResult.from_json(text)
        self.assertEqual(loaded, self.extended)
        self.assertEqual(loaded.to_json(), text)
        self.assertIn("extended step vocabulary", format_result(self.extended))
        # The same trials for the step both vocabularies score: the vocabulary changes only what is a candidate.
        base = {c.step: c for c in self.base.candidates}
        wide = {c.step: c for c in self.extended.candidates}
        self.assertEqual(base[CANDIDATES[0]].to_dict(), wide[CANDIDATES[0]].to_dict())

    def test_default_candidates_come_from_the_vocabulary(self):
        steps = [s.token() for s in applicable_steps(SAVER, EXTENDED_EFFICIENCY_FAMILIES, vocabulary="extended")]
        self.assertTrue({"save:alex:10@now", "card:alex_card:full@now"} <= set(steps))
        result = search_household(
            SAVER, budget=SMALL, root_seed=4, workers=WORKERS, vocabulary="extended", candidates=None
        )
        self.assertEqual([c.step for c in result.candidates], steps)
        self.assertEqual(result.household["candidates"], len(steps))

    def test_an_add_on_joins_a_finished_plan_and_takes_no_steps_place(self):
        def run(**kwargs):
            return search_household(
                SAVER, candidates=CANDIDATES[:1], budget=SMALL, root_seed=4, workers=WORKERS, **kwargs
            )

        plain, with_card = run(), run(add_ons=True)
        a, b = plain.profiles["balanced"], with_card.profiles["balanced"]
        self.assertNotIn("add_ons", plain.to_dict())
        self.assertNotIn("card", plain.to_json())
        steps, more = [s.step for s in a.plan], [s.step for s in b.plan]
        self.assertEqual(more[: len(steps)], steps)
        self.assertEqual(more[len(steps) :], ["card:alex_card:full@now"])
        self.assertEqual([c.to_dict() for c in with_card.candidates], [c.to_dict() for c in plain.candidates])
        self.assertGreater(b.plan[-1].evidence.low, 0)
        self.assertGreater(b.plan_check.evidence.mean, 0)
        self.assertEqual(SearchResult.from_json(with_card.to_json()), with_card)
        refused = run(add_ons=True, limits=HouseholdLimits(refuse=("card",)))
        self.assertEqual([s.step for s in refused.profiles["balanced"].plan], steps)

    def test_an_unknown_vocabulary_is_refused(self):
        with self.assertRaises(ValueError):
            search_household(SAVER, candidates=[], budget=SMALL, vocabulary="nope")


if __name__ == "__main__":
    unittest.main()
