import json
import unittest
import numpy as np
from config import ARTIFACTS
from career_forecasts import source_data, construct, load_career_forecasts, forecast, predict_one

class CareerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.artifact,cls.state=load_career_forecasts()
    def test_data(self):
        r,c,p=source_data()
        self.assertEqual((len(r),len(c),len(p)),(3692,3339,3332))
        self.assertTrue((r.date<c.date.max()).any())
    def test_saved_forecast_and_order_invariance(self):
        a=forecast(self.artifact,self.state,"India","Sri Lanka","Pune")
        b=forecast(self.artifact,self.state,"Sri Lanka","India","Pune")
        self.assertAlmostEqual(a["probability_a"]+b["probability_a"],1)
        self.assertEqual(a["pre_toss"],b["pre_toss"])
        self.assertEqual(a,json.loads((ARTIFACTS/"career_prediction.json").read_text()))
        for m in ("score","innings_sixes"):
            self.assertGreater(a["pre_toss"][m]["threshold"],0)
    def test_other_fixtures_and_missing_data(self):
        a=forecast(self.artifact,self.state,"Australia","England","Melbourne")
        self.assertIsNotNone(a["pre_toss"]["score"])
        b=forecast(self.artifact,self.state,"Afghanistan","England","Pune")
        self.assertIsNotNone(b["probability_a"])
        self.assertIsNone(b["pre_toss"]["innings_sixes"])
    def test_future_and_same_day_independence(self):
        r,c,p=source_data()
        day=r.date.max()
        rows,_=construct((r,c,p))
        c=c.copy();c.loc[c.date==day,"target"]+=20
        shifted,_=construct((r,c,p))
        for metric in ("score","score_order"):
            initial={x[1]:x[2] for x in rows[metric] if x[0]==day}
            other={x[1]:x[2] for x in shifted[metric] if x[0]==day}
            self.assertEqual(initial.keys(),other.keys())
            for k in initial: np.testing.assert_allclose(initial[k],other[k])
    def test_test_baselines(self):
        for m in ("winner","score","score_order","innings_sixes","innings_sixes_order","chase"):
            entry=self.artifact["models"][m]
            self.assertLess(entry["test_loss"],entry["test_baseline_loss"])
            self.assertGreater(entry["train"],1000)
    def test_chase_monotonic(self):
        x=self.state.metric_x("score","India","Sri Lanka","Pune")
        model=self.artifact["models"]["chase"]
        self.assertGreaterEqual(predict_one(model,np.r_[x,150,150-x[3]]),predict_one(model,np.r_[x,200,200-x[3]]))
if __name__=="__main__":unittest.main()
