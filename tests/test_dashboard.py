"""Smoke tests for the actual deployed snapshot and scenario inference."""
import unittest
import json
from streamlit.testing.v1 import AppTest
from dashboard_data import load_dashboard_data, load_scenario_model
from predict import prediction
from config import ROOT, TEAM_A, TEAM_B, VENUE

class DashboardTests(unittest.TestCase):
    def test_native_model_matches_saved_forecast(self):
        data = load_dashboard_data()
        self.assertEqual(len(data["matches"]), data["report"]["match_count"])
        model = load_scenario_model(data["report"])
        actual = prediction({"model":model,"report":data["report"]},data["matches"],TEAM_A,TEAM_B,VENUE)
        self.assertAlmostEqual(actual["probability_a"], data["forecast"]["probability_a"], places=7)
        self.assertAlmostEqual(actual["probability_b"], data["forecast"]["probability_b"], places=7)

    def test_visual_data_matches_history(self):
        app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=30).run()
        self.assertFalse(app.exception)
        charts=[json.loads(c.proto.spec) for c in app.get("plotly_chart")]
        self.assertEqual([c["data"][0]["type"] for c in charts],["scatter","pie","heatmap","scatter"])
        data=load_dashboard_data()["matches"].sort_values(["date","team_a","team_b","match_id"])
        for i,t in enumerate([TEAM_A,TEAM_B]):
            rows=data[(data.team_a==t)|(data.team_b==t)].tail(10)
            self.assertEqual(charts[2]["data"][0]["z"][i],(rows.winner==t).astype(int).tolist())
        pair=data[((data.team_a==TEAM_A)&(data.team_b==TEAM_B))|((data.team_a==TEAM_B)&(data.team_b==TEAM_A))].tail(10)
        self.assertEqual(charts[1]["data"][0]["values"],[int((pair.winner==t).sum()) for t in [TEAM_A,TEAM_B]])

    def test_dashboard_sections_and_scenario(self):
        app = AppTest.from_file(str(ROOT/"app.py"),default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertGreaterEqual(len(app.get("plotly_chart")),2)
        self.assertFalse(app.get("download_button"))
        forecast=load_dashboard_data()["forecast"]
        self.assertTrue(any(f'{forecast["probability_a"]:.2%}' in m.value for m in app.markdown))
        for section in ["Match stats","How it works","Match prediction"]:
            app.radio[0].set_value(section).run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            if section=="Match stats":
                self.assertGreaterEqual(len(app.get("plotly_chart")),5)
        app.selectbox[0].select("Afghanistan")
        app.button[0].click().run()
        self.assertTrue(any("Afghanistan" in m.value and "Sri Lanka" in m.value for m in app.markdown))
        self.assertFalse(app.exception)
        self.assertFalse(app.error)

if __name__=="__main__":
    unittest.main()
