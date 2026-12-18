"""Smoke tests require only the released runtime assets."""

import unittest

from pydantic import ValidationError

from decision.service import Judge, Query


class DecisionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.judge = Judge()

    def test_empty(self):
        self.assertIs(self.judge.decide("Find weather data", []), False)

    def test_set_semantics(self):
        task = "Fetch the top 100 cryptocurrencies and the latest crypto news."
        panel = [
            s for s in self.judge.idx.ids if s.startswith("Crypto Update Live / ")
        ][:2]
        self.assertEqual(len(panel), 2)
        result = self.judge.decide(task, panel)
        self.assertIs(type(result), bool)
        self.assertEqual(result, self.judge.decide(task, panel[::-1] + panel))
        self.assertEqual(
            result, self.judge.decide(task, [s.split(" — ")[0] for s in panel])
        )

    def test_text(self):
        task = "Find nearby restaurants and send them by email."
        panel = ["Search restaurants by city", "Send email"]
        yes = self.judge.decide(task, panel)
        self.assertIs(type(yes), bool)
        self.assertTrue(yes)
        self.assertEqual(yes, self.judge.decide(task, panel[::-1]))
        self.assertFalse(self.judge.decide(task, [panel[0], "Get current weather"]))

    def test_catalog_whitespace(self):
        # AgentSelect contains distinct providers differing only by a leading space.
        raw = " Onboarding Project / Get Product — None."
        self.assertEqual(Query(task="Read product", skills=[raw]).skills, [raw])
        name = next(
            s
            for s in self.judge.idx.ids
            if s != s.strip() and s.strip() not in self.judge.idx.ids
        )
        self.assertEqual(self.judge.names[name.strip()], name)

    def test_schema(self):
        for q in [
            {"task": " ", "skills": []},
            {"task": "a", "skills": [" "]},
            {"task": "a", "skills": ["tool"], "gold": 1},
        ]:
            with self.assertRaises(ValidationError):
                Query(**q)
