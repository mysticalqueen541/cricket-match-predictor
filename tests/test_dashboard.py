"""Verify prediction-only UI, artifact consistency and chronological extra models."""
import unittest
import numpy as np
from streamlit.testing.v1 import AppTest
from dashboard_data import load_dashboard_data,load_scenario_model
from predict import prediction
from config import ROOT,TEAM_A,TEAM_B,VENUE,TARGET
from forecast_extras import load_extras,score_prediction,chase_prediction,order_prediction,construct,context_data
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
        self.assertLess(artifact["order"]["test_log_loss"],artifact["order"]["test_baseline_log_loss"])
        self.assertTrue(0<order_prediction(artifact,h,TEAM_A,TEAM_B,VENUE)<1)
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

    def test_click_to_reveal(self):
        app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual(len(app.dataframe),0)
        self.assertEqual(len(app.selectbox),0)
        self.assertEqual(len(app.expander),0)
        self.assertEqual(len(app.number_input),0)
        self.assertEqual(app.pills(key="pitch").value,"Not known")
        self.assertEqual(app.segmented_control(key="match_time").value,"Night")
        app.pills(key="absent_India").select("Ishan Kishan").run()
        self.assertIn("Ishan Kishan",app.pills(key="absent_India").value)
        text=" ".join(m.value for m in app.markdown)
        self.assertNotIn("PRE-MATCH WINNER PREDICTION",text)
        self.assertNotIn("Predicted first-innings score",text)
        self.assertFalse(any(e.label=="Player battles" for e in app.expander))
        app.button(key="predict_button").click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        text=" ".join(m.value for m in app.markdown)
        self.assertIn("PRE-MATCH WINNER PREDICTION",text)
        self.assertIn("Predicted first-innings score",text)
        self.assertIn("Player battles",text)
        self.assertEqual(len(app.expander),0)
        self.assertEqual(len(app.dataframe),0)
        self.assertIn("India bats first",text)
        self.assertIn("Sri Lanka bats first",text)
        self.assertTrue(any("1 marked unavailable" in c.value for c in app.caption))
        self.assertFalse(any("Ishan Kishan" in m.value and "plain-table" in m.value for m in app.markdown))
        app.pills(key="pitch").select("Spin-friendly").run()
        self.assertNotIn("PRE-MATCH WINNER PREDICTION"," ".join(m.value for m in app.markdown))

    def test_chase_interaction(self):
        app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=30).run()
        app.pills(key="toss_India_Sri Lanka").select(TEAM_A).run()
        app.segmented_control(key="decision").set_value("Bat").run()
        app.text_input(key="target").set_value("180").run()
        self.assertNotIn("CHASE WINNER PREDICTION", " ".join(m.value for m in app.markdown))
        app.button(key="predict_button").click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        text=" ".join(m.value for m in app.markdown)
        self.assertIn("CHASE WINNER PREDICTION · TARGET 180",text)
        app.pills(key="chaser_India_Sri Lanka").select(TEAM_A).run()
        self.assertTrue(any("conflicts" in m.value for m in app.warning))
        self.assertNotIn("CHASE WINNER PREDICTION", " ".join(m.value for m in app.markdown))

    def test_different_team(self):
        app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=30).run()
        app.pills(key="team_a_picker").select("Afghanistan").run()
        self.assertTrue(any("PREDICT WINNER" in m.value for m in app.info))
        app.button(key="predict_button").click().run()
        self.assertFalse(app.exception)
        self.assertIn("Afghanistan", " ".join(m.value for m in app.markdown))
        app.pills(key="team_b_picker").select("Afghanistan").run()
        self.assertTrue(any("different teams" in m.value for m in app.warning))

    def test_search_without_dropdowns(self):
        app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=30).run()
        app.text_input(key="venue_picker_search").set_value("Cuttack").run()
        app.pills(key="venue_picker").select("Cuttack").run()
        self.assertEqual(app.pills(key="venue_picker").value,"Cuttack")
        app.text_input(key="team_b_picker_search").set_value("Nepal").run()
        app.pills(key="team_b_picker").select("Nepal").run()
        self.assertEqual(app.pills(key="team_b_picker").value,"Nepal")
        app.text_input(key="target").set_value("abc").run()
        self.assertTrue(any("1 to 400" in m.value for m in app.warning))
        self.assertEqual(len(app.button),0)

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
