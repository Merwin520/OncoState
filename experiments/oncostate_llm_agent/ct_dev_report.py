#!/usr/bin/env python3
"""Development-cohort scoring of a CT OncoState-Agent run with the UNCHANGED Exp 2.2 evaluators (exp22b_run.agent_patient_ev ->
exp22b_common.evaluate; exp22x_eval.evaluate for the Figure 2 external definitions). Pooled point estimates only (no inference on dev).
The deterministic state reader (pred_from_rows of the same state) is printed as the ceiling.
  python ct_dev_report.py RAW_MAIN [--corrections RAW_CORR]"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP1 = HERE.parent / 'exp1_agentic_longitudinal'
sys.path.insert(0, str(EXP1)); sys.path.insert(0, str(EXP1 / 'stateful_baseline'))
import exp22b_common as C  # noqa: E402
import exp22b_retention as RET  # noqa: E402
import exp22b_run as RUN  # noqa: E402
import exp22b_stats as S  # noqa: E402
import exp22x_eval as X  # noqa: E402
from external_eval import to_ref  # noqa: E402

OUT = HERE.parents[1] / 'outputs/oncostate_llm_agent/ct'


def load(path):
    latest = {}
    for l in Path(path).read_text().splitlines():
        j = json.loads(l)
        if RUN.is_infra_failure(j):
            continue
        latest[(j['patient_id'], j['repeat_id'], j['query_id'], j.get('run_tag'))] = j
    return list(latest.values())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('raw'); ap.add_argument('--corrections', default=None); a = ap.parse_args()
    refs = pickle.loads((OUT / 'dev_refs.pkl').read_bytes())
    cache = pickle.loads((OUT / 'dev_tool_cache.pkl').read_bytes())
    recs = load(a.raw)
    by = {}
    for r in recs:
        by.setdefault((r['patient_id'], r['repeat_id']), {})[r['query_id']] = r
    sums, ext, det_sums, det_ext = [], [], [], []
    for (p, rep), qs in by.items():
        ev, pred = RUN.agent_patient_ev(refs[p], qs)
        sums.append(S.vec(ev)); ext.append(X.evaluate(refs[p], to_ref(refs[p], pred)))
    for (p, rep) in by:                                  # ceiling on exactly the same (patient, repeat) set as the agent
        ref = refs[p]
        dp = C.pred_from_rows(cache[('match', p)][0], cache[('les', p, 'baseline')][2], cache[('les', p, 'followup')][2])
        det_sums.append(S.vec(C.evaluate(ref, dp))); det_ext.append(X.evaluate(ref, to_ref(ref, dp)))
    for name, s, e in (('OncoState-Agent (LLM)', sums, ext), ('deterministic state reader', det_sums, det_ext)):
        m = S.metrics_from_sums(np.sum(s, 0), 1.0); mx = X.metrics(np.sum(e, 0))
        print(f'{name:28s} match F1 {m["match_f1"]:.4f} | status kappa {m["status_kappa"]:.4f} | status wF1 {m["status_weighted_f1"]:.4f} | '
              f'burden acc {m["burden_accuracy"]:.4f} | ext change acc {mx["change_accuracy"]:.4f} | ext burden acc {mx["burden_accuracy"]:.4f}')
    eps = [r for r in recs]
    print('episodes', len(eps), 'success', round(np.mean([r['success'] for r in eps]), 4), 'failures',
          {k: sum((r.get('failure_reason') or 'ok') == k for r in eps) for k in {(r.get('failure_reason') or 'ok') for r in eps}})
    print('LLM calls/episode', round(np.mean([r['n_turns'] for r in eps]), 2), '| tool calls/episode', round(np.mean([r['n_tool_calls'] for r in eps]), 2),
          '| tokens/episode', int(np.mean([r['token_count'] for r in eps])), '| latency s', round(np.mean([r['latency_sec'] for r in eps]), 1))
    for q in ('Q1', 'Q2', 'Q3', 'Q4'):
        e = [r for r in eps if r['query_id'] == q]
        print(q, 'success', round(np.mean([r['success'] for r in e]), 4))
    if a.corrections:
        cr = []
        for r in load(a.corrections):
            t = json.loads(r['run_tag'])
            cr.append((r['query_id'], bool(r['success'] and RET.reflects(r['query_id'], r['structured_answer'], t['pb'], t['pf']))))
        for q in ('Q1', 'Q2', 'Q3'):
            v = [ok for qq, ok in cr if qq == q]
            print('correction reflected', q, f'{sum(v)}/{len(v)}')


if __name__ == '__main__':
    main()
