"""Verify prediction-only UI, artifact consistency and chronological extra models."""
import unittest
import numpy as np
from streamlit.testing.v1 import AppTest
from dashboard_data import load_dashboard_data,load_scenario_model
from predict import prediction
from config import ROOT,TEAM_A,TEAM_B,VENUE,TARGET
from forecast_extras import load_extras,score_prediction,chase_prediction,construct,context_data
from features import State

class DashboardTests(unittest.TestCase):
    def test_saved_winner(self):
        d=load_dashboard_data()
        p=prediction({"model":load_scenario_model(d["report"]),"report":d["report"]},d["matches"],TEAM_A,TEAM_B,VENUE)
        self.assertAlmostEqual(p["probability_a"],d["forecast"]["probability_a"],places=7)
        self.assertAlmostEqual(p["probability_a"]+p["probability_b"],1,places=7)

    def test_extras(self):
        d=load_dashboard_data()
        artifact,h=load_extras(d["matches"])
        self.assertGreater(artifact["splits"]["test"],0)
        self.assertLess(artifact["score"]["test_mae"],artifact["score"]["test_baseline_mae"])
        self.assertLess(artifact["chase"]["test_log_loss"],artifact["chase"]["test_baseline_log_loss"])
        for a,b in ((TEAM_A,TEAM_B),(TEAM_B,TEAM_A)):
            score,lo,hi=score_prediction(artifact,h,a,b,VENUE)
            self.assertTrue(lo<=score<=hi)
            self.assertTrue(0<=lo and hi>0)
            easy=chase_prediction(artifact,h,a,b,VENUE,150)
            hard=chase_prediction(artifact,h,a,b,VENUE,200)
            self.assertTrue(0<=hard<=easy<=1)
            self.assertIsNone(chase_prediction(artifact,h,a,b,VENUE,400))
        self.assertIsNone(score_prediction(artifact,h,"Afghanistan",TEAM_A,VENUE))

    def test_no_stats_ui(self):
        app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertFalse(app.warning)
        self.assertEqual(len(app.dataframe),0)
        text=" ".join(m.value for m in app.markdown)
        self.assertIn("PRE-MATCH WINNER PREDICTION",text)
        self.assertIn("Projected first-innings score",text)
        for removed in ("Leading batters","Player battles","Team comparison","Head-to-head","Team ratings","Match records"):
            self.assertNotIn(removed,text)
        self.assertNotIn("Chase prediction",text)
        self.assertIn("India bats first",text)
        self.assertIn("Sri Lanka bats first",text)

    def test_chase_interaction(self):
        app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=30).run()
        app.selectbox[3].select(TEAM_A).run()
        app.number_input[0].set_value(180).run()
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        text=" ".join(m.value for m in app.markdown)
        self.assertIn("Winner if the target is 180",text)
        self.assertIn("Sri Lanka chase win",text)
        self.assertIn("India defend win",text)

    def test_different_team(self):
        app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=30).run()
        app.selectbox[0].select("Afghanistan").run()
        self.assertTrue(any("updated forecast" in m.value for m in app.info))
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertIn("Afghanistan", " ".join(m.value for m in app.markdown))
        app.selectbox[1].select("Afghanistan").run()
        self.assertTrue(any("different teams" in m.value for m in app.warning))

    def test_strict_temporal_context(self):
        d=load_dashboard_data()
        c=context_data(d["matches"])
        self.assertTrue((c.date<TARGET).all())
        f,_=construct(d["matches"],c)
        row=f.iloc[-1]
        changed=c.copy()
        day=row.date
        changed.loc[changed.date==day,"target"]+=10
        g,_=construct(d["matches"],changed)
        from forecast_extras import SCORE
        self.assertTrue(np.allclose(f[f.date==day][SCORE],g[g.date==day][SCORE]))
if __name__=="__main__":unittest.main()
