import sys, unittest, tempfile, os
from datetime import datetime, timedelta
import os, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
P = os.environ.get("DATA_PATH", str(ROOT / "data" / "predictive_maintenance_dataset.csv"))
OUT = str(ROOT / "outputs"); FIG = OUT + "/figures"
import numpy as np, pandas as pd
from anomaly import features as F, metrics as K, monitors as MON, streaming as ST, service as SV, data as D

T0 = datetime(2024, 7, 1, 8, 0)


class TestFeatures(unittest.TestCase):
    def test_online_equals_offline(self):
        rng = np.random.default_rng(0); Z = rng.standard_normal((40, 4)); m = np.array(["A"] * 25 + ["B"] * 15)
        for mode, w in [("point", 1), ("temporal", 5), ("window", 10)]:
            off = F.build(Z, m, mode, w); hl = F.history_len(mode, w); on = []
            for i in range(len(Z)):
                lo = max(0 if m[i] == "A" else 25, i - hl + 1); on.append(F.vec_from_history(Z[lo:i + 1], mode, w))
            np.testing.assert_allclose(off, np.asarray(on))

    def test_clean_history(self):
        y = np.array([0, 0, 1, 0, 0, 0]); m = np.array(["A"] * 6)
        self.assertEqual(F.clean_history(y, m, 3).tolist(), [True, True, False, False, False, True])


class TestMetrics(unittest.TestCase):
    def test_threshold_and_events(self):
        s = np.array([.1, .2, .3, .9, .8, .15]); y = np.array([0, 0, 0, 1, 1, 0])
        thr = K.best_f1_threshold(s, y); self.assertTrue(.3 < thr < .8)
        flag = s >= thr; self.assertEqual(K.point_metrics(y, flag)["f1"], 1.0)
        # one 3-minute event detected on its 2nd minute -> delay 1; one missed event
        y2 = np.array([0, 1, 1, 1, 0, 0, 1, 0]); f2 = np.array([0, 0, 1, 0, 0, 0, 0, 0])
        e = K.event_metrics(y2, f2, np.array(["A"] * 8))
        self.assertEqual((e["events"], e["events_detected"], e["mean_delay"]), (2, 1, 1.0))


class TestMonitor(unittest.TestCase):
    def test_detects_level_shift_and_stuck_but_not_noise(self):
        rng = np.random.default_rng(1)
        long_noise = rng.standard_normal((6000, 4))           # ~1 false alarm per ~1900 samples is expected
        self.assertLess(MON.run_monitor(long_noise, np.zeros(6000)).sum(), 12)
        noise = rng.standard_normal((300, 3))
        shifted = noise.copy(); shifted[100:130, 1] += 1.5
        a = MON.run_monitor(shifted, np.zeros(300)); self.assertTrue(a[100:140].any())
        stuck = noise.copy(); stuck[100:130, 0] = 0.0
        a = MON.run_monitor(stuck, np.zeros(300)); self.assertTrue(a[100:140].any())


class TestService(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        df = D.time_split(D.load(P)); b = ST.make_bundle(df, (df.split == "train").values)
        cls.dir = tempfile.mkdtemp(); cls.path = os.path.join(cls.dir, "b.joblib"); ST.save_bundle(b, cls.path)
        cls.normal = df[df.label == 0].iloc[5]; cls.fault = df[df.label == 1].iloc[5]

    def reading(self, r): return {c: float(r[c]) for c in D.SENSORS}

    def test_normal_fault_and_cooldown(self):
        s = SV.AnomalyService(self.path, cooldown_s=300)
        self.assertFalse(s.score("M01", self.reading(self.normal), T0)["is_anomaly"])
        a = s.score("M01", self.reading(self.fault), T0 + timedelta(minutes=1))
        self.assertTrue(a["is_anomaly"]); self.assertTrue(a["alert"]["notified"]); self.assertEqual(a["alert"]["severity"], "critical")
        b = s.score("M01", self.reading(self.fault), T0 + timedelta(minutes=3))      # inside cooldown: recorded, not notified
        self.assertTrue(b["alert"] is not None and not b["alert"]["notified"])
        c = s.score("M02", self.reading(self.fault), T0 + timedelta(minutes=3))      # other device is independent
        self.assertTrue(c["alert"]["notified"])
        self.assertEqual(len(s.open_alerts()), 3)
        s.act(a["alert"]["id"], "false_alarm"); self.assertEqual(len(s.open_alerts()), 2)

    def test_validation(self):
        s = SV.AnomalyService(self.path)
        bad = self.reading(self.normal); bad["temperature"] = float("nan")
        with self.assertRaises(ST.InvalidReading): s.score("M01", bad, T0)
        with self.assertRaises(ST.InvalidReading): s.score("M01", {"vibration": 1.0}, T0)
        with self.assertRaises(ValueError): s.act(1, "delete_everything")


if __name__ == "__main__":
    unittest.main(verbosity=2)
