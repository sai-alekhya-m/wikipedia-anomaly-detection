"""Run with python -m unittest discover -s tests from the repository root."""
import csv
import gzip
import json
import sys
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import archive
import audit_peaks
import discovery
import evidence
import explain_llm
import peak_model as pm
import prototype
import train_peaks as training


class PeakFeatures(unittest.TestCase):
    def test_missing_is_not_zero_or_imputed(self):
        x = np.array([10, 10, np.nan, 10, 10, 500, 8, -1])
        indices, features, baseline = pm.peak_features(x)
        self.assertIn(5, indices)
        self.assertNotIn(2, indices)
        self.assertNotIn(7, indices)
        self.assertTrue(np.isnan(baseline[4]))
        self.assertAlmostEqual(baseline[5], 10)
        self.assertTrue(np.isfinite(features).all())
        self.assertEqual(features.shape[1], len(pm.FEATURES))

    def test_singleton_plateau_and_no_observations(self):
        for row in ([], [np.nan], [-1, -1], [0, 0, 1, 0]):
            self.assertEqual(len(pm.peak_features(row)[0]), 0)
        self.assertEqual(pm.peak_features([7])[0].tolist(), [0])
        self.assertEqual(pm.peak_features([2, 120, 120, 3])[0].tolist(), [1])

    def test_sparse_page_and_real_zero(self):
        pts = [(archive.START + timedelta(days=day), value, True) for day, value in
               [(3,0),(4,0),(5,0),(6,0),(9,10000)]]
        out = pm.score_points(pts)
        self.assertEqual(len(out), 5)
        self.assertEqual(out[-1]["seasonal_median"], 0)
        self.assertIsNone(out[-1]["fold"])
        self.assertIsNone(out[0]["seasonal_median"])
        self.assertEqual(len(prototype.point_payload([], pts)), 5)

    def test_suppression_stable_and_non_transitive(self):
        kept = pm.suppress(np.array([3,4,5,17]), np.array([.9,.8,.9,.4]), gap=1)
        self.assertEqual(kept.tolist(), [0,2,3])

    def test_json_model_decisions(self):
        model = {"intercept": 0, "trees": [[[0,2.5,1,2],[-1.0],[1.0]]]}
        np.testing.assert_allclose(pm.predict(model, np.array([[2.5],[3]])), [0.268941421,0.731058579])
        self.assertEqual(len(pm.load_model(pm.LOCAL)["features"]), pm.LOCAL_COUNT)
        self.assertEqual(len(pm.load_model()["features"]), len(pm.FEATURES))

    def test_only_training_rows_supply_targets(self):
        sample = training.Samples(["a","b"],np.array([0,3,4]),np.array([1,3,8,2]),
                                  np.zeros((4,1)),np.ones(4))
        mask, target = training.targets(sample,{0:{archive.START + timedelta(days=1)}})
        self.assertEqual(mask.tolist(), [True,True,True,False])
        self.assertEqual(target.tolist(), [1,1,0])

    def test_recall_includes_missing_page(self):
        sample = training.Samples(["a","b"],np.array([0,2,2]),np.array([2,6]),
                                  np.zeros((2,1)),np.ones(2))
        pages = {0: {archive.START},1: {archive.START}}
        scores = np.array([.7,.3])
        rule = training.choose_rule(sample, pages, scores)
        result = training.evaluate_group(sample,pages,training.as_spikes(sample,pages,scores,rule))
        self.assertEqual((result["precision"], result["recall"]), (1.0,.5))

    def test_gzip_validation_and_leap_day(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"sample.csv.gz"
            output = path.with_suffix(".npy")
            for rows in [1,2]:
                with gzip.open(path,"wt") as stream:
                    stream.write("article,date,views\n" + "Example,2024-02-29,0\n"*rows)
                if rows == 1:
                    archive.build_index(path,["Example"],output)
                    self.assertEqual(archive.points(np.load(output)[0]),[(date(2024,2,29),0.0,True)])
                else:
                    with self.assertRaises(ValueError):
                        archive.build_index(path,["Example"],output)


class Explanations(unittest.TestCase):
    def test_rejects_invalid_or_empty_references(self):
        for ids in ([0],[True],["1"],[2],[],None):
            self.assertIsNone(evidence.checked_answer(json.dumps(
                {"answer":"Test", "supported":True, "citations":ids,"quotes":["A sample report"]}),[{"text":"A sample report."}]))
        for bad in ('not json', '[]', '{}', '{"supported": false}'):
            self.assertIsNone(evidence.checked_answer(bad,[]))

    def test_urls(self):
        for bad in ["javascript:alert(1)", "file:///etc/hosts", "https://name@example.org", "bad"]:
            self.assertIsNone(evidence.external_url(bad))
        self.assertEqual(evidence.external_url("https://www.example.org/path")["name"], "example.org")

    def test_unsupported_never_calls_provider(self):
        with patch.object(explain_llm,"chat") as chat:
            self.assertEqual(evidence.insight({"sources":[]}, "Why?")["status"],"no_evidence")
            chat.assert_not_called()

    def test_verified_response_cache_and_offline(self):
        item = {"facts":{"article":"Example","views":10}, "related":[],
                "sources":[{"id":1,"kind":"direct","date":"2023-01-01","offset":0,"text":"A sample report."}]}
        reply = json.dumps({"answer":"Same day.", "citations":[1], "quotes":["A sample report"], "supported":True})
        with tempfile.TemporaryDirectory() as folder, patch.object(evidence,"CACHE",Path(folder)), \
                patch.object(explain_llm,"chat",return_value=reply) as chat:
            self.assertEqual(evidence.insight(item,"Why?")["citations"],[1])
            self.assertTrue(evidence.insight(item,"Why?")["cached"])
            chat.assert_called_once()
            chat.side_effect = explain_llm.MissingKey()
            self.assertEqual(evidence.insight(item,"Else?")["status"],"offline")
            chat.side_effect = TimeoutError()
            self.assertEqual(evidence.insight(item,"Why else?")["status"],"unavailable")
            chat.side_effect = None
            chat.return_value = '{"supported":true,"citations":[2],"answer":"No"}'
            self.assertEqual(evidence.insight(item,"What?")["status"],"insufficient")

    def test_portal_ranking_and_abstention(self):
        rows = evidence.sources_for("Chandrayaan-3","2023-08-24")
        self.assertEqual(rows[0]["offset"], -1)
        self.assertIn("landing",rows[0]["text"])
        self.assertEqual(evidence.sources_for("Chandrayaan-3","2024-11-05"),[])
        rows = evidence.sources_for("Eurovision Song Contest 2024","2024-05-11")
        self.assertIn("wins",rows[0]["text"])


class PublishedResults(unittest.TestCase):
    def test_reproduce_from_index(self):
        self.assertEqual(audit_peaks.audit(),json.loads(audit_peaks.REPORT.read_text()))

    def test_split_sizes(self):
        groups, _ = training.partitions([r["article"] for r in archive.catalog()])
        self.assertEqual([len(g) for g in groups.values()], [17054,2424,4900])

    @unittest.skipUnless(archive.VIEWS.is_file() and archive.VIEWS.stat().st_size > 1024,
                         "Use git lfs pull to test the full archive.")
    def test_website_agrees_with_predictions(self):
        prototype.Handler.prepare()
        self.assertEqual(prototype.Handler.overview["pages_with_views"],25919)
        cases = {title for title, _ in discovery.FEATURED}
        cases.update(["2024 Mangaf building fire","Government","Pope Leo XIV"])
        expected = {name:[] for name in cases}
        with discovery.INDEX.open(encoding="utf-8",newline="") as f:
            for row in csv.DictReader(f):
                if row["article"] in expected:
                    expected[row["article"]].append(row["date"])
        for title in cases:
            with self.subTest(title=title):
                data = prototype.detect_article(title,pm.METHOD)
                self.assertEqual([s["peak_date"] for s in data["spikes"]],expected[title])
                json.dumps(data,allow_nan=False)
        page = prototype.Handler.discovery.search("chandrayaan-3","","2023","views","yes",1)
        self.assertEqual(page["items"][0]["date"],"2023-08-24")


if __name__ == "__main__":
    unittest.main()
