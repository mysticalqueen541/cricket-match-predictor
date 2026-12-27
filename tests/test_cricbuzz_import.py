"""Synthetic validation fixtures only; no data is written to production."""
import copy
import unittest
from cricbuzz_import import validate_innings

class CricbuzzImportTest(unittest.TestCase):
    def setUp(self):
        self.reg={"A":"id1","B":"id2","C":"id3"}
        self.d={"batter":"A","non_striker":"B","bowler":"C","runs":{"batter":1,"extras":0,"total":1}}
        self.inn={"team":"Team 1","overs":[{"over":0,"deliveries":[copy.deepcopy(self.d) for _ in range(6)]}]}
        self.scorecard={"team":"Team 1","runs":6,"legal_balls":6,"wickets":0}
    def test_reconciles(self):
        validate_innings(self.inn,self.scorecard,self.reg)
    def test_missing_delivery_rejected(self):
        self.inn["overs"][0]["deliveries"].pop()
        with self.assertRaises(ValueError):
            validate_innings(self.inn,self.scorecard,self.reg)
    def test_incorrect_extras_rejected(self):
        self.inn["overs"][0]["deliveries"][0]["extras"]={"wides":2}
        with self.assertRaises(ValueError):
            validate_innings(self.inn,self.scorecard,self.reg)
    def test_missing_player_rejected(self):
        del self.reg["C"]
        with self.assertRaises(ValueError):
            validate_innings(self.inn,self.scorecard,self.reg)

if __name__=="__main__": unittest.main()
