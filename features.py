"""Pre-match features: all state updates occur AFTER every match on a date is featurized."""
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import date
from math import log1p
import pandas as pd

SIGNED = ["elo_diff", "form5_diff", "form10_diff", "h2h_edge", "venue_form_diff",
          "experience_diff", "venue_experience_diff", "rest_diff"]
SHARED = ["h2h_sample", "min_experience", "min_venue_experience"]
FEATURES = SIGNED + SHARED
LABELS = {"elo_diff": "Elo rating difference", "form5_diff": "Last 5 win rate difference",
          "form10_diff": "Last 10 win rate difference", "h2h_edge": "Head-to-head advantage",
          "venue_form_diff": "Venue win rate difference", "experience_diff": "Experience difference (log)",
          "venue_experience_diff": "Venue experience difference (log)", "rest_diff": "Rest difference (days)",
          "h2h_sample": "Head-to-head sample", "min_experience": "Lower team experience (log)",
          "min_venue_experience": "Lower venue experience (log)"}

def rate(values, n=10, prior=2):
    """Laplace-like shrinkage to 50%, including zero observations."""
    recent = list(values)[-n:]
    return (sum(recent) + prior / 2) / (len(recent) + prior)

def elo_probability(diff):
    return 1 / (1 + 10 ** (-float(diff) / 400))

@dataclass
class State:
    elo: dict = field(default_factory=lambda: defaultdict(lambda: 1500.0))
    form: dict = field(default_factory=lambda: defaultdict(lambda: deque(maxlen=10)))
    h2h: dict = field(default_factory=lambda: defaultdict(lambda: deque(maxlen=10)))
    venues: dict = field(default_factory=lambda: defaultdict(lambda: deque(maxlen=10)))
    experience: dict = field(default_factory=lambda: defaultdict(int))
    venue_count: dict = field(default_factory=lambda: defaultdict(int))
    last: dict = field(default_factory=dict)

    def snapshot(self, a, b, ground, day):
        pair = tuple(sorted([a, b]))
        h = self.h2h[pair]
        a_edge = 2 * rate(h) - 1
        if a != pair[0]:
            a_edge = -a_edge
        va, vb = self.venues[(a, ground)], self.venues[(b, ground)]
        ea, eb = self.experience[a], self.experience[b]
        vca, vcb = self.venue_count[(a, ground)], self.venue_count[(b, ground)]
        def rest(t):
            return min((day - self.last[t]).days, 90) if t in self.last else 30
        return dict(elo_diff=self.elo[a]-self.elo[b],
                    form5_diff=rate(self.form[a],5)-rate(self.form[b],5),
                    form10_diff=rate(self.form[a])-rate(self.form[b]),
                    h2h_edge=a_edge, venue_form_diff=rate(va)-rate(vb),
                    experience_diff=log1p(ea)-log1p(eb),
                    venue_experience_diff=log1p(vca)-log1p(vcb),
                    rest_diff=rest(a)-rest(b), h2h_sample=len(h),
                    min_experience=log1p(min(ea,eb)), min_venue_experience=log1p(min(vca,vcb)))

    def update_date(self, group):
        changes = defaultdict(float)
        # Elo changes based on the same start-of-day ratings, even for doubleheaders.
        for r in group.itertuples(index=False):
            a, b, ground = r.team_a, r.team_b, r.venue
            result = int(r.winner == a)
            delta = 32 * (result-elo_probability(self.elo[a]-self.elo[b]))
            changes[a] += delta
            changes[b] -= delta
            self.form[a].append(result)
            self.form[b].append(1-result)
            key = tuple(sorted([a,b]))
            self.h2h[key].append(result if a == key[0] else 1-result)
            for t, win in [(a,result),(b,1-result)]:
                self.experience[t] += 1
                self.venue_count[(t,ground)] += 1
                self.venues[(t,ground)].append(win)
                self.last[t] = r.date
        for t, delta in changes.items():
            self.elo[t] += delta

def build_features(matches, before=None):
    f = matches.copy()
    f["date"] = pd.to_datetime(f.date).dt.date
    if before is not None:
        f = f[f.date < before]
    f = f.sort_values(["date", "team_a", "team_b", "match_id"])
    state = State()
    rows = []
    for day, group in f.groupby("date", sort=True):
        for r in group.itertuples(index=False):
            rows.append({"date": day, "team_a": r.team_a, "team_b": r.team_b,
                         "venue": r.venue, "match_id": r.match_id, "winner": r.winner,
                         **state.snapshot(r.team_a,r.team_b,r.venue,day),
                         "target": int(r.winner == r.team_a)})
        state.update_date(group)
    return pd.DataFrame(rows), state

def reverse(x):
    flipped = x.copy()
    flipped[SIGNED] = -flipped[SIGNED]
    return flipped

def symmetric_proba(model, x):
    """Enforce P(A beats B)=1-P(B beats A)."""
    return (model.predict_proba(x[FEATURES])[:,1] + 1-model.predict_proba(reverse(x[FEATURES]))[:,1])/2

def augment(x, y):
    return pd.concat([x, reverse(x)],ignore_index=True), pd.concat([y,1-y],ignore_index=True)
