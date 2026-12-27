"""Merge the source-checked Cricbuzz Afghanistan match ledger, without overlapping fixtures."""
import json
import pandas as pd
from collect_data import clean
from config import MATCHES, RAW, PROCESSED

def main():
    base = pd.read_csv(MATCHES, dtype=str, keep_default_na=False)
    supplement = pd.read_csv(RAW / 'afghanistan_cricbuzz_supplement.csv', dtype=str, keep_default_na=False)
    supplement, counts = clean(supplement)
    if counts['retained'] != 81 or counts['input'] != 81:
        raise ValueError(f'Unexpected supplement counts: {counts}')
    if not (supplement.team_a.eq('Afghanistan') | supplement.team_b.eq('Afghanistan')).all():
        raise ValueError('Non-Afghanistan fixture in supplement')
    def key(r):
        return (str(r.date), *sorted([r.team_a, r.team_b]))
    lookup = {}
    for r in base.itertuples(index=False):
        lookup.setdefault(key(r), []).append(r)
    added = []
    for r in supplement.itertuples(index=False):
        existing = lookup.get(key(r), [])
        if existing:
            if len(existing) != 1 or existing[0].winner != r.winner:
                raise ValueError(f'Conflicting fixture, manual review required: {key(r)}')
            continue
        added.append(r._asdict())
    if not added:
        print('All 81 ledger fixtures already present; no changes.')
        return
    result, counts = clean(pd.concat([base, pd.DataFrame(added)], ignore_index=True))
    if len(result) != len(base) + len(added):
        raise ValueError('Unexpected row loss in merge')
    quality = json.loads((PROCESSED / 'data_quality.json').read_text())
    quality['counts'] = counts
    quality['sources'] = sorted(result.source.unique().tolist())
    quality['year_counts'] = {str(k): int(v) for k,v in result.date.map(lambda d:d.year).value_counts().sort_index().items()}
    quality['min_date'] = str(result.date.min())
    quality['max_date'] = str(result.date.max())
    quality['afghanistan_supplement'] = {
        'method': 'Manual verification from Cricbuzz public series/result and scorecard pages; not automated scraping.',
        'ledger': 'data/raw/afghanistan_cricbuzz_supplement.csv',
        'rows_added': len(added),
        'year_counts': {str(k): int(v) for k,v in supplement.date.map(lambda d:d.year).value_counts().sort_index().items()},
        'notes': 'No-results and abandoned fixtures excluded; confirmed Super Over wins retained. IDs containing Cricbuzz-local are local series/date identifiers, not official scorecard IDs. Dates use local match dates.'
    }
    quality['coverage_warnings'] = [
        'Cricsheet withholds Afghanistan matches; 81 decisive Afghanistan fixtures from Cricbuzz have been reconciled. Other archive gaps may remain.',
        'Cricsheet export ends 21 December 2026; only the two verified India–Sri Lanka matches were added after that date.',
        'Cricbuzz supplement is match-level results only, not ball-by-ball data.'
    ]
    result.to_csv(MATCHES,index=False)
    (PROCESSED/'data_quality.json').write_text(json.dumps(quality,indent=2),encoding='utf-8')
    print(f'Added {len(added)} verified fixtures; {len(result)} total.')
if __name__=='__main__':
    main()
