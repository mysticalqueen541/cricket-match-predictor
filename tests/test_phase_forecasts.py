import unittest
import numpy as np
import pandas as pd
from phase_forecasts import DATA, load_phase_forecasts, phase_prediction,construct,METRICS
from config import TARGET

class PhaseTests(unittest.TestCase):
    def test_saved_models_and_coverage(self):
        model,h=load_phase_forecasts()
        df=pd.read_csv(DATA)
        self.assertEqual(len(df),model["matches"])
        self.assertTrue((df.date<str(TARGET)).all())
        self.assertTrue(df.match_id.is_unique)
        for metric in ("powerplay_runs","innings_sixes"):
            self.assertLess(model["models"][metric]["test_mae"],model["models"][metric]["test_baseline_mae"])
        p=phase_prediction(model,h,"India","Sri Lanka","Pune")
        self.assertTrue(p)
        for key,(mean,lo,hi) in p.items():
            self.assertTrue(0<=lo<=mean<=hi)
        self.assertIsNone(phase_prediction(model,h,"Unrecorded team","India","Pune"))
    def test_same_day_no_leakage(self):
        df=pd.DataFrame([["2025-01-01","A","B","Pune",42,1,5],["2025-01-01","A","B","Pune",52,1,6],["2025-01-02","A","B","Pune",70,0,9]],columns=["date","batting","bowling","venue",*METRICS])
        a,_=construct(df)
        np.testing.assert_array_equal(a[0][1],a[1][1])
        self.assertFalse(np.array_equal(a[0][1],a[2][1]))

if __name__=="__main__": unittest.main()
