#!/usr/bin/env python3
"""Locked-cohort CT analysis (Figure 2 benchmark) with the UNCHANGED evaluators and bootstraps:
  * Figure 2j definitions: exp22x_eval (reference-lesion space; match F1, change accuracy, burden accuracy; NB 5000, seed 20260921),
    agent answers mapped exactly as stateful_baseline/external_eval.py does;
  * status kappa / weighted F1: exp22b_stats.analyse (same seed);
  * correction retention: exp22b_retention.reflects on the same 60 events;
  * cost per 4 queries from the raw logs (LLM calls = turns, tool calls, tokens, latency) + state builds.
Arms: OncoState (deterministic reader, archived), stateless and generic stateful agents (existing Qwen3.5-9B raw logs), OncoState-Agent.
--repeats R restricts every agent arm to repeats < R (interim analysis on repeat 0 uses --repeats 1 for all arms).
  python ct_locked_report.py [--repeats 1]
Writes outputs/oncostate_llm_agent/ct/locked_{metrics,paired,cost,correction}_r{R}.csv"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXP1 = HERE.parent / 'exp1_agentic_longitudinal'
sys.path.insert(0, str(EXP1)); sys.path.insert(0, str(EXP1 / 'stateful_baseline'))
import analyze_stateful as AS  # noqa: E402
import exp22b_retention as RET  # noqa: E402
import exp22b_run as RUN  # noqa: E402
import exp22b_stats as S  # noqa: E402
import exp22x_eval as X  # noqa: E402
from external_eval import to_ref  # noqa: E402

OUT = HERE.parents[1] / 'outputs/oncostate_llm_agent/ct'
SB = AS.OUT
ARMS = {'Stateless tool agent': SB / 'stateless_raw.jsonl', 'Generic stateful tool agent': SB / 'generic_stateful_raw.jsonl',
        'OncoState-Agent (LLM)': OUT / 'raw/onco_agent_locked_main.jsonl'}
CORR = {'Stateless tool agent': SB / 'stateless_correction_raw.jsonl', 'Generic stateful tool agent': SB / 'generic_stateful_correction_raw.jsonl',
        'OncoState-Agent (LLM)': OUT / 'raw/onco_agent_locked_correction.jsonl'}
DET = 'OncoState (deterministic reader)'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--repeats', type=int, default=3); a = ap.parse_args()
    det, _ = AS.det_cached()
    patients = list(RUN.LOCKED)
    mats = {DET: np.stack([X.evaluate(det[(p, AS.ONCO)]['ref'], X.det_pred(det[(p, AS.ONCO)])) for p in patients])}
    per = {DET: {p: S.vec(det[(p, AS.ONCO)]['ev']) for p in patients}}; succ = {DET: {p: 1.0 for p in patients}}
    cost = []
    for name, path in ARMS.items():
        by = {}
        for r in AS.load_raw(path):
            if r['repeat_id'] < a.repeats:
                by.setdefault((r['patient_id'], r['repeat_id']), {})[r['query_id']] = r
        vec, sv, sc = {p: [] for p in patients}, {p: [] for p in patients}, {p: [] for p in patients}
        for (p, rep), qs in by.items():
            if p in vec and len(qs) == 4:
                ev, pred = RUN.agent_patient_ev(det[(p, AS.ONCO)]['ref'], qs)
                vec[p].append(X.evaluate(det[(p, AS.ONCO)]['ref'], to_ref(det[(p, AS.ONCO)]['ref'], pred)))
                sv[p].append(S.vec(ev)); sc[p].append(float(all(q['success'] for q in qs.values())))
                cost.append(dict(method=name, patient_id=p, repeat_id=rep, llm_calls=sum(q['n_turns'] for q in qs.values()),
                                 tool_calls=sum(q['n_tool_calls'] for q in qs.values()), tokens=sum(q['token_count'] for q in qs.values()),
                                 latency_sec=sum(q['latency_sec'] for q in qs.values()),
                                 tool_compute_sec=sum(c.get('compute_seconds_if_uncached', 0) for q in qs.values() for c in q['tool_calls']) +
                                 (next(iter(qs.values())).get('state_build_sec_uncached', 0) or 0),
                                 state_builds=1.0 if name.startswith('OncoState') else np.nan, all_valid=sc[p][-1]))
        missing = [p for p in patients if not vec[p]]
        if missing:
            print(f'{name}: {len(missing)} patients without a complete run -> arm skipped'); continue
        mats[name] = np.stack([np.mean(vec[p], 0) for p in patients])
        per[name] = {p: np.mean(sv[p], 0) for p in patients}; succ[name] = {p: float(np.mean(sc[p])) for p in patients}
    avail = {m: np.ones(len(patients), bool) for m in mats}
    point, boot, counts = X.bootstrap(mats, avail, patients)
    met = pd.DataFrame([dict(method=m, metric=k, estimate=point[m][k], ci95_lo=np.nanpercentile(boot[m][k], 2.5),
                             ci95_hi=np.nanpercentile(boot[m][k], 97.5)) for m in mats for k in ('match_f1', 'change_accuracy', 'burden_accuracy')])
    df, spoint, sboot, *_ = S.analyse(per, succ, patients)
    met = pd.concat([met, df[df.metric.isin(['status_kappa', 'status_weighted_f1'])][['method', 'metric', 'estimate', 'ci95_lo', 'ci95_hi']]])
    met['method'] = met.method.replace({'Full OncoAgent': DET})
    ag = 'OncoState-Agent (LLM)'
    pairs = []
    if ag in mats:
        for other in [m for m in mats if m != ag]:
            pairs += [dict(r, metric_set='fig2j') for r in X.paired_common(mats, avail, ag, other, counts)]
    pp = pd.DataFrame(pairs)
    c = pd.DataFrame(cost).groupby('method')[['llm_calls', 'tool_calls', 'tokens', 'latency_sec', 'tool_compute_sec', 'all_valid']].mean()
    cr = []
    for name, path in CORR.items():
        for r in AS.load_raw(path):
            if r['query_id'] in ('Q1', 'Q2', 'Q3'):
                t = json.loads(r['run_tag'])
                cr.append(dict(method=name, query=r['query_id'], ok=bool(r['success'] and RET.reflects(r['query_id'], r['structured_answer'], t['pb'], t['pf']))))
    cr = pd.DataFrame(cr)
    R = a.repeats
    met.to_csv(OUT / f'locked_metrics_r{R}.csv', index=False); pp.to_csv(OUT / f'locked_paired_r{R}.csv', index=False)
    c.to_csv(OUT / f'locked_cost_r{R}.csv'); cr.to_csv(OUT / f'locked_correction_r{R}.csv', index=False)
    print(met.pivot(index='method', columns='metric', values='estimate').round(3).to_string())
    if len(pp):
        print(pp[pp.metric.isin(['match_f1', 'change_accuracy', 'burden_accuracy'])].round(4).to_string(index=False))
    print(c.round(2).to_string())
    if len(cr):
        print(cr.groupby(['method', 'query']).ok.agg(['sum', 'count']).unstack().to_string())


if __name__ == '__main__':
    main()
