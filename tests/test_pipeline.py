"""Synthetic fixtures ONLY for unit tests, never used or persisted as real data."""
import unittest
from datetime import date
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from collect_data import parse_espn,clean
from features import *
from train_model import train

def example():
    return pd.DataFrame([
        ["2022-01-01","A","B","A","Pune","test","1"],
        ["2022-01-01","A","C","C","Pune","test","2"],
        ["2022-01-02","A","B","B","Pune","test","3"],
        ["2026-12-27","A","B","A","Pune","test","4"],
    ],columns=["date","team_a","team_b","winner","venue","source","match_id"])

class Tests(unittest.TestCase):
    def test_espn_parser(self):
        html="""<table><tr><th>Team 1</th><th>Team 2</th><th>Winner</th><th>Margin</th><th>Ground</th><th>Match Date</th><th>Scorecard</th></tr>
        <tr><td>A</td><td>B</td><td>A</td><td>5 runs</td><td>Pune</td><td>Jan 1, 2022</td><td>T20I # 1</td></tr></table>"""
        f,c=clean(parse_espn(html,"test"))
        self.assertEqual(len(f),1)
        self.assertEqual(f.iloc[0].winner,"A")
    def test_cutoff_and_same_day(self):
        f,_=clean(example())
        features,state=build_features(f)
        self.assertEqual(len(f),3)
        self.assertTrue((features.iloc[:2].elo_diff==0).all())
        self.assertTrue((features.iloc[:2].form5_diff==0).all())
        self.assertEqual(state.experience["A"],3)
    def test_no_leakage(self):
        f,_=clean(example())
        original,_=build_features(f)
        changed=f.copy()
        changed.loc[changed.date==date(2022,1,2),"winner"]="A"
        new,_=build_features(changed)
        pd.testing.assert_frame_equal(original[FEATURES],new[FEATURES])
    def test_dedupe(self):
        f,report=clean(pd.concat([example(),example().iloc[:1]]))
        self.assertEqual(report["duplicate_rows"],1)
        self.assertEqual(len(f),3)
    def test_symmetric(self):
        f,_=build_features(clean(example())[0])
        x,y=augment(f[FEATURES],f.target)
        m=LogisticRegression().fit(x,y)
        np.testing.assert_allclose(symmetric_proba(m,f[FEATURES])+symmetric_proba(m,reverse(f[FEATURES])),1)
    def test_offline_train_path(self):
        # artificial matches across all splits to test execution; no cricket claims
        rows=[]
        for i,day in enumerate(pd.date_range("2022-01-01","2026-12-26",freq="5D")):
            rows.append([str(day.date()),"A","B","A" if i%3 else "B","Pune","test",str(i)])
        f,_=clean(pd.DataFrame(rows,columns=example().columns))
        features,model,best,metrics,importance,tests=train(f,{"Test Logistic":LogisticRegression()},min_split=10)
        self.assertEqual(best,"Test Logistic")
        self.assertEqual(set(metrics.split),{"validation","test"})
        self.assertEqual(len(importance),len(FEATURES))
        self.assertTrue(tests.probability_a.between(0,1).all())
if __name__=="__main__":
    unittest.main()
