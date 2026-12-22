import hashlib
import unittest
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier

from app import app, examples, choice, model
from evaluation import makeCopies
from metrics import getMetrics, getScores, chooseThreshold
from models.knn import predictKnn, predictOne
from preprocessing import inputs, readData, results, root, splitData


class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.test, cls.folds = splitData(readData())
        cls.client = app.test_client()

    def testOriginal(self):
        raw = (root / "data/customerChurn.csv").read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),
                         "90d5fb6bd1630cd4de4b4d28fcf8b4cb92a8f6ab7484605b0799d47386f7dbe1")
        self.assertEqual(readData().shape, (3150, 14))
        self.assertNotIn("Churn", inputs)

    def testNoOverlap(self):
        def profiles(df):
            return set(map(tuple, df[inputs].to_numpy()))
        self.assertTrue(profiles(self.train).isdisjoint(profiles(self.test)))
        checked = []
        for fit, valid in self.folds:
            self.assertTrue(profiles(self.train.iloc[fit]).isdisjoint(profiles(self.train.iloc[valid])))
            checked.extend(valid)
        self.assertEqual(sorted(checked), list(range(len(self.train))))

    def testLecture(self):
        x = np.array([[4.9], [5.2], [5.3]])
        self.assertEqual(predictOne(x, [1, 0, 0], [5], 3), 0)
        self.assertEqual(predictOne(x, [1, 0, 0], [5], 3, True), 1)
        self.assertEqual(predictOne(x, [1, 0, 0], [4.9], 3, True), 1)
        with self.assertRaises(ValueError):
            predictOne(x, [1, 0, 0], [5], 0)

    def testKnnReference(self):
        generator = np.random.default_rng(42)
        x = generator.normal(size=(100, 4))
        labels = generator.integers(0, 2, 100)
        rows = generator.normal(size=(50, 4))
        for k in [1, 3, 5, 15]:
            expected = KNeighborsClassifier(n_neighbors=k).fit(x, labels).predict(rows)
            np.testing.assert_array_equal(predictKnn(x, labels, rows, k), expected)
        check = pd.read_csv(results / "knnCheck.csv")
        self.assertTrue(check.loc[~check.tieAtK, "match"].all())
        self.assertEqual(len(check), 2 * len(self.train))

    def testCost(self):
        y = np.array([0, 0, 1, 1])
        scores = np.array([0.05, 0.3, 0.2, 0.8])
        cutoff, cost = chooseThreshold(y, scores, 5)
        self.assertAlmostEqual(cutoff, 0.2)
        self.assertEqual(cost, 1)
        self.assertEqual(getMetrics(y, scores, cutoff)["cost"], cost)

    def testSavedSelection(self):
        valid = pd.read_csv(results / "validationScores.csv", float_precision="round_trip")
        best = min((chooseThreshold(valid.actual, valid[name], choice["missCost"])[1], name)
                   for name in valid.columns[3:])
        self.assertEqual(best[1], choice["model"])
        cutoff, _ = chooseThreshold(valid.actual, valid[best[1]], choice["missCost"])
        self.assertEqual(cutoff, choice["cutoff"])

    def testFinalScores(self):
        table = pd.read_csv(results / "testScores.csv", float_precision="round_trip")
        self.assertEqual(list(table.rowId), list(self.test.index))
        values = getScores(model, self.test[inputs])
        np.testing.assert_allclose(values, table[choice["model"]], rtol=0, atol=1e-12)
        stats = getMetrics(self.test.Churn, values, choice["cutoff"])
        self.assertEqual([stats[x] for x in ["tn", "fp", "fn", "tp"]], [507, 29, 5, 90])

    def testCopies(self):
        original = self.test[inputs].copy()
        variants = makeCopies(self.train[inputs], original)
        self.assertEqual(len(variants), 4)
        self.assertTrue(variants["15% missing"].isna().any().any())
        pd.testing.assert_frame_equal(original, self.test[inputs])

    def testPages(self):
        for page in ["/", "/results", "/static/style.css"]:
            with self.client.get(page) as response:
                self.assertEqual(response.status_code, 200)
        resultPage = self.client.get("/results").text
        self.assertIn("90 / 95", resultPage)
        self.assertIn("29 + 5 × 5 = 54 units", resultPage)
        for key, expected in [("regular", "Likely to stay"), ("low", "Likely to leave")]:
            fields = {str(i): value for i, value in enumerate(examples[key])}
            reply = self.client.post("/", data=fields)
            self.assertEqual(reply.status_code, 200)
            self.assertIn(expected, reply.text)

    def testBadInput(self):
        values = {str(i): value for i, value in enumerate(examples["regular"])}
        for name, value in [("1", 3), ("2", -4), ("3", 11), ("4", "NaN"), ("8", 7), ("4", "1.5"), ("4", ""), ("4", "1e100"), ("4", "1_000")]:
            reply = self.client.post("/", data={**values, name: value})
            self.assertEqual(reply.status_code, 400)
            self.assertNotIn("Likely to stay", reply.text)
        for value in ["3240.0", "3.24e3"]:
            reply = self.client.post("/", data={**values, "4": value})
            self.assertEqual(reply.status_code, 200)
            self.assertIn("Likely to stay", reply.text)
        reply = self.client.post("/", data={**values, "2": 100})
        self.assertIn("Outside the training range", reply.text)


if __name__ == "__main__":
    unittest.main()
