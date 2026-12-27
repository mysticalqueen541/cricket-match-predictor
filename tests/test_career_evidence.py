"""Regression checks for the independent historical evidence tables."""
import json
import unittest
import pandas as pd
from config import PROCESSED, TARGET

class CareerEvidenceTests(unittest.TestCase):
    def test_complete_previous_battles(self):
        old=pd.read_csv(PROCESSED/"player_battles.csv.gz")
        new=pd.read_csv(PROCESSED/"career_battles.csv.gz")
        keys=["batting_team","bowling_team","batter","bowler"]
        compared=old.merge(new,on=keys,how="left",suffixes=("_old","_new"),validate="one_to_one")
        self.assertTrue(compared.balls_new.notna().all())
        for column in ("balls","runs","dismissals"):
            self.assertTrue((compared[column+"_new"]>=compared[column+"_old"]).all())
        self.assertTrue((new.last_date<str(TARGET)).all())
        self.assertFalse(new.duplicated(keys).any())
        self.assertTrue((new.dismissals<=new.matches).all())

    def test_coverage(self):
        meta=json.loads((PROCESSED/"career_evidence.json").read_text())
        results=pd.read_csv(PROCESSED/"career_results.csv.gz",dtype={"match_id":str})
        context=pd.read_csv(PROCESSED/"career_context.csv.gz",dtype={"match_id":str})
        p=pd.read_csv(PROCESSED/"career_players.csv.gz")
        r=pd.read_csv(PROCESSED/"career_recent_players.csv.gz")
        self.assertEqual(len(results),meta["decisive_results_including_supplements"])
        self.assertEqual(len(context),meta["full_innings_context_matches"])
        self.assertEqual(len(p),meta["active_players"])
        self.assertTrue(results.match_id.is_unique)
        self.assertTrue(context.match_id.is_unique)
        self.assertTrue(set(context.match_id)<=set(results.match_id))
        self.assertTrue((results.date<str(TARGET)).all())
        z=p.merge(r,on=["team","player_id"],suffixes=("_career","_recent"),validate="one_to_one")
        self.assertEqual(len(z),len(p))
        for col in ("runs","balls_faced","innings","wickets","legal_balls","runs_conceded"):
            self.assertTrue((z[col+"_career"]>=z[col+"_recent"]).all())
        self.assertGreaterEqual(len(context[context.venue=="Pune"]),5)
        row=pd.read_csv(PROCESSED/"career_battles.csv.gz").query("batter=='SS Iyer' and bowler=='PVD Chameera'").iloc[0]
        self.assertEqual((row.runs,row.balls,row.dismissals),(46,29,0))

if __name__=="__main__":
    unittest.main()
