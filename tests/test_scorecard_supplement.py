from datetime import date
import pandas as pd
import unittest
from merge_scorecard_supplement import (merge_frames, RESULT_COLUMNS, CONTEXT_COLUMNS, PHASE_COLUMNS,
    MATCH_FILE,PHASE_FILE)
from config import PROCESSED,TARGET

def base():
    return (pd.DataFrame(columns=RESULT_COLUMNS),pd.DataFrame(columns=CONTEXT_COLUMNS),pd.DataFrame(columns=PHASE_COLUMNS))

def sample():
    m=pd.DataFrame([dict(date="2024-01-01",first="Afghanistan",second="India",winner="India",venue="Delhi",
        first_runs=120,second_runs=121,target=121,context_eligible=1,source_url="https://example.org/one",
        crosscheck_url="https://example.net/two")])
    p=pd.DataFrame([dict(date="2024-01-01",first="Afghanistan",second="India",first_innings_runs=120,
        source_url="https://example.net/card",powerplay_runs=40,powerplay_wickets=2,innings_sixes=4)])
    return m,p

class ScorecardSupplementTests(unittest.TestCase):
    def test_merge_and_idempotence(self):
        m,p=sample()
        *frames,added=merge_frames(*base(),m,p,TARGET)
        assert added==dict(new_results=1,new_contexts=1,new_phases=1)
        *again,second=merge_frames(*frames,m,p,TARGET)
        assert second==dict(new_results=0,new_contexts=0,new_phases=0)
        assert all(a.equals(b) for a,b in zip(frames,again))

    def test_score_validation_and_cutoff(self):
        m,p=sample()
        m.loc[0,"target"]=130
        with self.assertRaisesRegex(ValueError,"regulation scores"): merge_frames(*base(),m,p,TARGET)
        m,p=sample();m.loc[0,"date"]=str(TARGET)
        with self.assertRaisesRegex(ValueError,"Post-cutoff"): merge_frames(*base(),m,p,TARGET)

    def test_reduced_overs_outcome_only(self):
        m,p=sample();m.loc[0,"context_eligible"]=0
        r,c,p,added=merge_frames(*base(),m,p.iloc[:0],TARGET)
        assert len(r)==1 and c.empty and p.empty

    def test_conflicting_source_never_overwrites(self):
        m,p=sample()
        r,c,ph,_=merge_frames(*base(),m,p,TARGET)
        m.loc[0,"winner"]="Afghanistan"
        with self.assertRaisesRegex(ValueError,"conflicts"): merge_frames(r,c,ph,m,p,TARGET)

    def test_phase_invalid_values(self):
        m,p=sample();p.loc[0,"innings_sixes"]=21
        with self.assertRaisesRegex(ValueError,"Impossible"): merge_frames(*base(),m,p,TARGET)

    def test_real_data_integrity(self):
        from career_forecasts import source_data
        r,c,p=source_data()
        m=pd.read_csv(MATCH_FILE,keep_default_na=False)
        ph=pd.read_csv(PHASE_FILE,keep_default_na=False)
        assert len(m)==170 and m.context_eligible.sum()==158 and len(ph)==24
        assert len(r[(r.team_a=="Afghanistan")|(r.team_b=="Afghanistan")])==170
        assert len(c[(c.batting_first=="Afghanistan")|(c.chasing=="Afghanistan")])==158
        assert len(p[(p.batting=="Afghanistan")|(p.bowling=="Afghanistan")])==22
        assert len(r)==3781 and len(c)==3497 and len(p)==3356
