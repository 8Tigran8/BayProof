"""Regression tests for the external submission boundary."""
import csv
import json
from pathlib import Path
import unittest
from strict_replay import evaluate
from bayproof_eval import evaluate as demo

class TestCandidate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with Path(__file__).with_name("BayProof-Challenge.csv").open(encoding="utf-8") as f:
            cls.rows=list(csv.DictReader(f))

    def test_external_replay(self):
        accepted = rejected = selectors = 0
        for row in self.rows:
            args = [row[k] for k in ("input","output","expected")]
            result = evaluate(*args)
            self.assertEqual(result,evaluate(*map(json.loads,args)))
            if isinstance(json.loads(row["output"]), list):
                self.assertEqual(result, demo(*args))
                if result["score"]:
                    accepted += 1
                else:
                    rejected += 1
            else:
                selectors += 1
                self.assertEqual(result["score"],0)
        self.assertEqual((accepted,rejected,selectors),(8,17,24))

    def test_cannot_delegate_to_built_in(self):
        for row in self.rows:
            if "replay learned" not in row["label"]:
                continue
            start, fixture=row["input"],row["expected"]
            for fake in ({"policy":"learned"}, {"policy":"learned","actions":[]},
                         {"reward":1}, [], [["claim",{}]], [["wait",{}]]*9):
                self.assertEqual(evaluate(start, fake, fixture)["score"], 0)

    def test_tampering(self):
        row=next(r for r in self.rows if r["label"]=="hard-20-price replay learned")
        path=json.loads(row["output"])
        def score(actions):
            return evaluate(row["input"],actions,row["expected"])["score"]
        self.assertEqual(score(path),1)
        for i in range(len(path)):
            self.assertEqual(score(path[:i]+path[i+1:]),0)
        for edit in ({"ref":"Q2","total":150},{"ref":"Q1","total":164},
                     {"ref":"Q2","total":164,"approved":True}):
            self.assertEqual(score(path[:-1]+[["book",edit]]),0)
        self.assertEqual(score(path+[["wait",{}]]),0)

if __name__=="__main__":
    unittest.main()
