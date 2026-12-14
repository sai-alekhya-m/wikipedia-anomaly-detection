import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import web_models as wm


class TestWebModels(unittest.TestCase):
    def test_exported_weights(self):
        import torch
        from neural_detector import PageViewCNN
        from event_cnn import EventCNN
        rng = np.random.default_rng(29)
        with torch.no_grad():
            for model, name, channels, fn in [(PageViewCNN(), "neural", 8, wm.forecast),
                                              (EventCNN(), "event_cnn", 13, wm.event_probability)]:
                weights = torch.load(wm.RESULTS / (name+".pt"), map_location="cpu", weights_only=True)
                model.load_state_dict(weights["state"] if channels == 13 else weights)
                x = rng.normal(size=(35, channels, 56)).astype("float32")
                expected = model.eval()(torch.from_numpy(x))
                if channels == 13:
                    expected = expected[1].sigmoid()
                np.testing.assert_allclose(wm.batches(fn, x), expected.numpy(), atol=2e-5)

    def test_baseline_index(self):
        for method in ("stl", "isolation_forest"):
            rows = wm.baseline_spikes("Chandrayaan-3", method)
            self.assertTrue(rows)
            self.assertEqual(rows, sorted(rows, key=lambda x: x["peak_date"]))
