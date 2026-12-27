import json,unittest
from career_forecasts import load_career_forecasts,forecast
from live_forecasts import load_live,live_forecast
from live_score import parse_scorecard,overs_to_balls

class LiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pre,cls.state=load_career_forecasts()
        cls.model=load_live()
    def predict(self,inn,r,w,b,target=None):
        return live_forecast(self.model,self.state,"India","Sri Lanka","Pune",inn,r,w,b,target)
    def test_prematch_unchanged(self):
        from config import ARTIFACTS
        result=json.loads((ARTIFACTS/"published_2026_12_27.json").read_text())
        self.assertAlmostEqual(result["probability_a"],.7856756436072457)
        self.assertEqual(result["pre_toss"]["score"]["threshold"],160)
        self.assertEqual(result["pre_toss"]["innings_sixes"]["threshold"],5)
    def test_live_update_and_projection(self):
        self.assertNotEqual(self.predict(1,40,0,30),self.predict(1,44,0,31))
        self.assertEqual(self.predict(1,181,10,111)["projected"],181)
        self.assertGreaterEqual(self.predict(1,140,4,72)["projected"],140)
    def test_chase(self):
        self.assertGreater(self.predict(2,90,2,60,161)["probability_batting"],self.predict(2,90,2,60,201)["probability_batting"])
        self.assertEqual(self.predict(2,181,5,112,181)["probability_batting"],1.)
        self.assertEqual(self.predict(2,179,9,120,181)["probability_batting"],0.)
        self.assertIsNone(self.predict(2,180,9,120,181)["probability_batting"])
        with self.assertRaises(ValueError):self.predict(2,30,1,121,181)
    def test_model_provenance(self):
        self.assertEqual(self.model["matches"],3322)
        self.assertEqual(self.model["delivery_records"],769174)
        self.assertEqual(self.model["test_year"],2026)
        self.assertGreater(self.model["models"]["chase_win"]["test_accuracy"],.8)

class ScorecardTests(unittest.TestCase):
    def fake(self,innings=None,extra=None):
        h={"matchId":151668,"matchFormat":"T20","state":"In Progress","team1":{"name":"India"},"team2":{"name":"Sri Lanka"}}
        h.update(extra or {})
        d={"scoreCard":innings or [],"matchHeader":h}
        text="example"+'"scorecardApiData":'+json.dumps(d)
        return "<script>self.__next_f.push("+json.dumps([1,text])+")</script>"
    def test_overs(self):
        self.assertEqual(overs_to_balls(16.3),99)
        self.assertEqual(overs_to_balls(20),120)
        with self.assertRaises(ValueError):overs_to_balls(16.6)
    def test_preview(self):
        self.assertEqual(parse_scorecard(self.fake(extra={"state":"Preview"}))["innings"],[])
    def test_running_score(self):
        i={"matchId":151668,"inningsId":1,"batTeamDetails":{"batTeamName":"India","batsmenData":{"bat_1":{"sixes":3},"bat_2":{"sixes":2}}},"scoreDetails":{"overs":8.3,"runs":70,"wickets":1}}
        score=parse_scorecard(self.fake([i]))["innings"][0]
        self.assertEqual((score["runs"],score["wickets"],score["balls"],score["sixes"]),(70,1,51,5))
        self.assertTrue(parse_scorecard(self.fake([i],{"revisedTarget":{"runs":150}}))["unsupported"])
        with self.assertRaises(ValueError):parse_scorecard(self.fake([i],{"matchId":2}))
if __name__=="__main__":unittest.main()

