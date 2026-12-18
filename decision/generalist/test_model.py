"""Run after extracting the two model bundles."""

import os
import unittest
from pathlib import Path

from pydantic import ValidationError

from decision.generalist.service import Judge, Query


class Tests(unittest.TestCase):
    def test_schema(self):
        with self.assertRaises(ValidationError):
            Query(task=" ", skills=["Send a notification"])
        with self.assertRaises(ValidationError):
            Query(task="Order lunch", skills=[" "])
        with self.assertRaises(ValidationError):
            Query(task="Order lunch", skills=["Get lunch"], label=True)

    def test_bundles(self):
        for name in ("joint-final", "modern-final"):
            path = Path(os.getenv("MODEL_DIR", "dist/generalist")) / name
            model = Judge(path, device="cpu")
            task = "Find nearby restaurants and send them by email."
            pos = ["Find local restaurants", "Send email"]
            neg = ["Find local restaurants", "List email addresses"]
            self.assertFalse(model.decide(task, []))
            first = model.decide(task, pos)
            self.assertIs(type(first), bool)
            self.assertEqual(first, model.decide(task, pos[::-1] + pos))
            self.assertNotEqual(model.enc.one(task, pos), model.enc.one(task, neg))
            ids = model.enc.one(
                "long task " * 800, [str(i) + " function " * 150 for i in range(32)]
            )
            self.assertLessEqual(len(ids), 224)
            self.assertEqual(ids.count(model.enc.sep), 33)
            print(name, "example decisions", first, model.decide(task, neg))


if __name__ == "__main__":
    unittest.main()
