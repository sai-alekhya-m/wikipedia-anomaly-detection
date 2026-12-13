"""Context features, held-out metrics and evidence checks. No external services."""
import csv
from datetime import date, timedelta
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import archive
import audit_peaks
import audit_misses
import context_model as cm
import discovery
import evidence
import peak_model as pm
import prototype
import train_peaks


class ContextFeatures(unittest.TestCase):
    def test_training_reference_excludes_held_out_and_self(self):
        v = np.full(archive.DAYS, 10, dtype=int)
        v[42] = 10000
        with patch.object(cm, "get_split", side_effect=lambda t: t.split()[0]):
            ref = cm.Reference({s+" Example":v for s in ("train","validation","test")})
        self.assertEqual(list(ref.surge), ["train Example"])
        self.assertEqual(ref.neighbors("train Example"), [])
        self.assertEqual(ref.neighbors("test Example")[0][1], "train Example")
        a, b = (ref.features(t+" Example", np.array([42])) for t in ("train","test"))
        self.assertEqual(a[0][0], 0)
        self.assertEqual(b[0][0], 1)
        self.assertTrue(np.isfinite(np.array(a)).all())

    def test_missed_date_reasons(self):
        values = np.full(8,-1)
        values[1] = 99
        def reason(candidate):
            scored = {4:candidate} if candidate else {}
            return audit_misses.classify(values,scored,4,.1)[0]
        self.assertEqual(reason(None),"missing")
        values[4] = 0
        self.assertEqual(reason(None),"candidate")
        self.assertEqual(reason(dict(score=.09,flagged=False)),"threshold")
        self.assertEqual(reason(dict(score=.10,flagged=False)),"broad")
        self.assertEqual(reason(dict(score=.21,flagged=True)),"covered")

    def test_missed_date_index(self):
        report = json.loads(cm.METRICS.read_text())["test"]
        groups, _ = train_peaks.partitions([item["article"] for item in archive.catalog()])
        titles = [item["article"] for item in archive.catalog()]
        labels = {(titles[i],date.isoformat()) for i,dates in groups["test"].items() for date in dates}
        with cm.INDEX.open(encoding="utf-8",newline="") as f:
            for entry in csv.DictReader(f):
                center = date.fromisoformat(entry["date"])
                for delta in range(-2,3):
                    labels.discard((entry["article"],(center+timedelta(days=delta)).isoformat()))
        with audit_misses.OUTPUT.open(encoding="utf-8",newline="") as f:
            cases = list(csv.DictReader(f))
        self.assertEqual(len(cases),report["balanced"]["missed_events"])
        self.assertEqual(labels,{(r["article"],r["date"]) for r in cases})
        self.assertEqual(sum(r["reason"]!="broad" for r in cases),report["broad"]["missed_events"])

    def test_sparse_archive_boundaries(self):
        ref = cm.Reference({})
        v = np.full(archive.DAYS, -1)
        v[0], v[-1] = 55, 500
        days = pm.peak_features(v)[0]
        extra = cm.extra_features("Example (2023)", v, days, ref)
        self.assertEqual(extra.shape, (2,len(cm.EXTRA)))
        self.assertTrue(np.isfinite(extra).all())
        self.assertEqual(extra[:,cm.EXTRA.index("matches_year")].tolist(), [1,0])
        self.assertEqual(len(pm.load_model(cm.METHOD)["features"]),len(pm.FEATURES)+len(cm.EXTRA))

    def test_profiles_and_audit(self):
        report = json.loads(cm.METRICS.read_text())
        self.assertEqual(report["profiles"],pm.load_model(cm.METHOD)["profiles"])
        curve = report["validation_curve"]
        self.assertEqual(report["validation"]["balanced"]["f1"],max(r["f1"] for r in curve))
        self.assertEqual(audit_peaks.audit(context=True),json.loads(cm.METRICS.with_name("context_audit.json").read_text()))
        self.assertRaises(LookupError,prototype.detect_article,"Example",pm.METHOD,"focused")
        self.assertRaises(LookupError,prototype.detect_article,"Example",cm.METHOD,"unknown")

    @unittest.skipUnless(archive.VIEWS.is_file() and archive.VIEWS.stat().st_size > 1024, "Use git lfs pull")
    def test_web_and_index_agree(self):
        if prototype.Handler.reference is None:
            prototype.Handler.prepare()
        expected = {t:[] for t,_ in discovery.FEATURED}
        expected.update({"Government":[], "Juneteenth":[], "Pope Leo XIV":[]})
        with cm.INDEX.open(encoding="utf-8",newline="") as f:
            for row in csv.DictReader(f):
                if row["article"] in expected:
                    expected[row["article"]].append(row["date"])
        for title, dates in expected.items():
            with self.subTest(title=title):
                selections = {}
                for profile in ("focused","balanced","broad"):
                    d = prototype.detect_article(title,cm.METHOD,profile)
                    selections[profile] = {r["peak_date"] for r in d["spikes"]}
                    json.dumps(d,allow_nan=False)
                self.assertEqual(selections["balanced"],set(dates))
                self.assertTrue(selections["focused"] <= set(dates) <= selections["broad"])
        data = prototype.detect_article("Chandrayaan-3",cm.METHOD)
        bundle = evidence.context(data,data["spikes"][-1],prototype.neighbor_jumps)
        self.assertEqual(bundle["facts"]["days_to_below_half"],1)
        self.assertEqual(len(bundle["facts"]["same_date_other_years"]),2)
        self.assertEqual(bundle["comparison_sources"][0]["peak_date"],"2023-07-14")
        self.assertEqual(bundle["comparison_sources"][0]["id"],len(bundle["sources"])+1)


class AnswerReview(unittest.TestCase):
    def validate(self,text,quote="the spacecraft landed"):
        sources = [{"text":"Yesterday the spacecraft landed safely."}]
        facts = {"views":10000, "day_before":4000, "largest_other_detected_peak":{"views":5000}}
        answer = {"answer":text,"supported":True,"quotes":[quote],"citations":[1]}
        return evidence.checked_answer(json.dumps(answer),sources,facts)

    def test_claim_and_number_checks(self):
        self.assertTrue(self.validate("Views peaked at 10,000, following 4,000 views the day before."))
        self.assertTrue(self.validate("The previous peak of 5,000 views was smaller."))
        for t in ["Traffic peaked at 4,000 views the day before.", "There were 87,532 views.",
                  "Traffic can be attributed to the landing.", "The launch directly caused the spike."]:
            self.assertIsNone(self.validate(t))

    def test_requires_a_real_passage(self):
        for q in ("landed","A different phrase", True, None):
            self.assertIsNone(self.validate("Plausible.",q))
        self.assertEqual(self.validate("Timing is uncertain.","The spacecraft landed")["quotes"],
                         ["the spacecraft landed"])


if __name__ == "__main__":
    unittest.main()
