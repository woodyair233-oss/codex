# -*- coding: utf-8 -*-
"""
1:3 matched-control selection for the B1 matched cohort (endoscopically salvaged leak vs no leak).

Usage:
  python3 match_1to3.py cases.csv controls.csv matched_sets.csv [--ratio 3] [--seed 2026]

cases.csv / controls.csv columns (header names, any order):
  id, sex (男/女 or M/F), birth_date (YYYY-MM-DD) or age, surgery_date (YYYY-MM-DD),
  anast_cm (float), neoadj_rt (是/否 or 1/0)
Optional in controls.csv: eligible (是/否) -> rows with 否 are dropped.

Matching rules (protocol §5.4):
  exact:  sex, neoadj_rt, anastomosis stratum (<=5 / 5-8 / >8 cm)
  caliper: |anast_cm| <= 2, |age| <= 5 y, |surgery year| <= 1
  relaxation if < ratio candidates: age +-8, year +-2 (flagged relaxed=1); then accept fewer controls.
  Controls sampled without replacement using a fixed seed; cases processed in random order (seeded)
  so that early cases do not systematically exhaust the pool.
Outputs matched_sets.csv and prints a balance table (standardised mean differences).
"""
import sys, argparse, numpy as np, pandas as pd

def norm_yes(v):
    s = str(v).strip().lower()
    return 1 if s in ('是', '1', 'y', 'yes', 'true', '有') else 0
def norm_sex(v):
    s = str(v).strip().lower()
    return 'M' if s in ('男', 'm', 'male', '1') else 'F'
def stratum(x): return '<=5' if x <= 5 else ('5-8' if x <= 8 else '>8')

def load(path):
    d = pd.read_csv(path)
    d.columns = [c.strip().lower() for c in d.columns]
    d['sex'] = d['sex'].map(norm_sex)
    d['neoadj_rt'] = d['neoadj_rt'].map(norm_yes)
    d['surgery_date'] = pd.to_datetime(d['surgery_date'], errors='coerce')
    if 'age' not in d.columns or d['age'].isna().all():
        d['age'] = (d['surgery_date'] - pd.to_datetime(d['birth_date'], errors='coerce')).dt.days / 365.25
    d['year'] = d['surgery_date'].dt.year
    d['anast_cm'] = pd.to_numeric(d['anast_cm'], errors='coerce')
    d['stratum'] = d['anast_cm'].map(stratum)
    if 'eligible' in d.columns:
        d = d[d['eligible'].map(norm_yes) == 1]
    d = d.dropna(subset=['sex', 'neoadj_rt', 'age', 'year', 'anast_cm'])
    return d.reset_index(drop=True)

def candidates(case, pool, age_tol, year_tol):
    m = (pool.sex == case.sex) & (pool.neoadj_rt == case.neoadj_rt) & (pool.stratum == case.stratum) & \
        ((pool.anast_cm - case.anast_cm).abs() <= 2) & ((pool.age - case.age).abs() <= age_tol) & ((pool.year - case.year).abs() <= year_tol)
    return pool[m]

def smd(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    s = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return (a.mean() - b.mean()) / s if s > 0 else 0.0

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('cases'); ap.add_argument('controls'); ap.add_argument('out')
    ap.add_argument('--ratio', type=int, default=3); ap.add_argument('--seed', type=int, default=2026)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    cases, pool = load(a.cases), load(a.controls)
    used = set(); rows = []
    order = rng.permutation(len(cases))
    for k, i in enumerate(order, 1):
        case = cases.iloc[i]
        avail = pool[~pool['id'].isin(used)]
        relaxed = 0
        cand = candidates(case, avail, 5, 1)
        if len(cand) < a.ratio:
            cand = candidates(case, avail, 8, 2); relaxed = 1
        take = cand.sample(n=min(a.ratio, len(cand)), random_state=int(rng.integers(1e9))) if len(cand) else cand
        for rank, (_, ctl) in enumerate(take.iterrows(), 1):
            used.add(ctl['id'])
            rows.append({'set_id': k, 'case_id': case['id'], 'control_id': ctl['id'], 'control_rank': rank, 'relaxed': relaxed,
                         'case_age': round(case.age, 1), 'ctl_age': round(ctl.age, 1), 'case_anast': case.anast_cm, 'ctl_anast': ctl.anast_cm,
                         'case_year': int(case.year), 'ctl_year': int(ctl.year)})
        if len(take) == 0:
            rows.append({'set_id': k, 'case_id': case['id'], 'control_id': None, 'control_rank': 0, 'relaxed': relaxed})
    out = pd.DataFrame(rows); out.to_csv(a.out, index=False)
    matched = out.dropna(subset=['control_id'])
    print(f'cases {len(cases)}, controls in pool {len(pool)}, matched controls {len(matched)}, '
          f'cases with <{a.ratio} controls: {(out.groupby("case_id").control_id.count() < a.ratio).sum()}, relaxed sets: {out[out.relaxed==1].set_id.nunique()}')
    cs = cases.set_index('id').loc[matched.case_id.unique()]; ct = pool.set_index('id').loc[matched.control_id]
    print('balance (SMD): age %.3f  anast_cm %.3f  year %.3f' % (smd(cs.age, ct.age), smd(cs.anast_cm, ct.anast_cm), smd(cs.year, ct.year)))
    print('exact-match check: sex/RT/stratum mismatches =', int(((ct.sex.values != cs.loc[matched.case_id].sex.values) | (ct.neoadj_rt.values != cs.loc[matched.case_id].neoadj_rt.values)).sum()))

if __name__ == '__main__':
    main()
