"""Test saved probabilities, match-centre cards, ratings, and scenarios."""
import json
import hashlib
import pandas as pd
import unittest
from streamlit.testing.v1 import AppTest
from dashboard_data import load_dashboard_data,load_scenario_model
from predict import prediction
from config import ROOT,TEAM_A,TEAM_B,VENUE

class DashboardTests(unittest.TestCase):
    def test_native_model_matches_saved_forecast(self):
        data=load_dashboard_data()
        self.assertEqual(len(data["matches"]),data["report"]["match_count"])
        actual=prediction({"model":load_scenario_model(data["report"]),"report":data["report"]},data["matches"],TEAM_A,TEAM_B,VENUE)
        self.assertAlmostEqual(actual["probability_a"],data["forecast"]["probability_a"],places=7)
        self.assertAlmostEqual(actual["probability_b"],data["forecast"]["probability_b"],places=7)

    def test_cards_and_chart_records(self):
        data=load_dashboard_data();matches=data["matches"]
        app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        text="\n".join(m.value for m in app.markdown)
        self.assertIn(f'{data["forecast"]["probability_a"]:.2%}',text)
        for team in (TEAM_A,TEAM_B):
            rows=matches[(matches.team_a==team)|(matches.team_b==team)].sort_values(["date","team_a","team_b","match_id"])
            self.assertIn(f"{(rows.winner==team).sum()/len(rows):.1%}",text)
            tail=rows.tail(10)
            self.assertIn(f"{(tail.winner==team).sum()}/{len(tail)}",text)
        pair=matches[((matches.team_a==TEAM_A)&(matches.team_b==TEAM_B))|((matches.team_a==TEAM_B)&(matches.team_b==TEAM_A))]
        self.assertIn(f"{TEAM_A} · {(pair.winner==TEAM_A).sum()} wins",text)
        self.assertFalse(any(r.label=="Navigation" for r in app.radio))
        self.assertFalse(any("Team ratings" in m.value or "Match records" in m.value for m in app.markdown))
        self.assertIn("1223 runs",text)
        self.assertIn("Player battles",text)
        self.assertIn("37 recorded 2026 T20Is for India", " ".join(c.value for c in app.caption))
        self.assertFalse(app.warning)

    def test_verified_series_scorecards(self):
        from series_supplement import merge_series
        data=load_dashboard_data()
        path=ROOT/"data"/"processed"
        original=[pd.read_csv(path/name) for name in ["player_leaders_2026.csv","venue_context.csv","team_innings_record.csv","match_context.csv.gz"]]
        p,v,s,c=merge_series(data["matches"],*original)
        self.assertEqual(len(c),len(original[3])+2)
        self.assertEqual(v.matches.sum(),original[1].matches.sum()+2)
        self.assertEqual(int(p[(p.team=="India")&(p.player=="Ishan Kishan")].runs.iloc[0]),1223)
        self.assertEqual(int(p[(p.team=="India")&(p.player=="AR Patel")].wickets.iloc[0]),34)
        self.assertEqual(set(c.tail(2).target),{169,192})
        self.assertTrue((c.date<"2026-12-27").all())

    def test_cricket_insights_coverage(self):
        path=ROOT/'data'/'processed'
        meta=json.loads((path/'cricket_insights.json').read_text())
        self.assertEqual(meta['match_data_sha256'],hashlib.sha256((path/'matches.csv').read_bytes()).hexdigest())
        matches=pd.read_csv(path/'matches.csv')
        self.assertEqual(meta['cricsheet_matches_checked'],sum(matches.source=='Cricsheet'))
        venue=pd.read_csv(path/'venue_context.csv')
        self.assertEqual(venue.matches.sum(),meta['standard_venue_matches'])
        self.assertTrue((venue.matches==venue.bat_first_wins+venue.chase_wins).all())
        players=pd.read_csv(path/'player_leaders_2026.csv')
        self.assertIn(TEAM_A,players.team.values)
        self.assertIn(TEAM_B,players.team.values)
        self.assertNotIn('Afghanistan',players.team.values)

    def test_match_context(self):
        path=ROOT/'data'/'processed'
        meta=json.loads((path/'match_context.json').read_text())
        self.assertEqual(meta['match_data_sha256'],hashlib.sha256((path/'matches.csv').read_bytes()).hexdigest())
        ctx=pd.read_csv(path/'match_context.csv.gz')
        battles=pd.read_csv(path/'player_battles.csv.gz')
        self.assertEqual(len(ctx),meta['scenario_matches'])
        self.assertEqual(len(battles),meta['battle_rows'])
        self.assertTrue((ctx.date<meta['cutoff']).all())
        self.assertTrue((battles.balls>=12).all())
        app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertTrue(any("Player battles" in m.value for m in app.markdown))
        app.selectbox(key="toss_team").select(TEAM_A).run()
        self.assertFalse(app.exception)
        self.assertTrue(any("bats first" in m.value for m in app.markdown))

    def test_changed_selection_requires_prediction(self):
        app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=30).run()
        app.selectbox[0].select("Afghanistan").run()
        self.assertFalse(app.exception)
        self.assertTrue(any("Selections changed" in m.value for m in app.info))
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertTrue(any("Winner pick:" in m.value and "Afghanistan" in m.value for m in app.markdown))
        app.selectbox[1].select("Afghanistan").run()
        self.assertTrue(any("different teams" in m.value for m in app.warning))
        self.assertFalse(any("Winner pick:" in m.value for m in app.markdown))

if __name__=="__main__": unittest.main()
