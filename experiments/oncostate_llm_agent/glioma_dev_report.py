#!/usr/bin/env python3
"""Development-cohort scoring of an OncoState-Agent glioma run with the UNCHANGED multivisit scoring code (analyze.load_agent / score_frame).
  python glioma_dev_report.py RAW_JSONL [--cohort dev|locked]
Prints accuracy by query, failure reasons and LLM/tool calls per episode."""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / 'multivisit_longitudinal'))
import analyze as AN  # noqa: E402
import glioma_onco_agent as GA  # noqa: E402
import mu_glioma_adapter as A  # noqa: E402
import queries as Q  # noqa: E402
import timeline as T  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('raw'); ap.add_argument('--cohort', default='dev'); a = ap.parse_args()
    A.load_measure_cache(T.OUT / 'measurements_frozen.json')
    coh = GA.cohort(a.cohort)
    df = AN.load_agent(Path(a.raw))
    sc = AN.score_frame(df, coh)
    sc = sc[sc.evaluable]
    print('episodes', len(sc), 'patients', sc.patient_id.nunique(), 'repeats', sorted(sc.repeat_id.unique()))
    print('accuracy all', round(sc.correct.mean(), 4), '| longitudinal', round(sc[sc['query'].isin(Q.LONGITUDINAL)].correct.mean(), 4))
    print(sc.groupby('query').correct.agg(['mean', 'count']).round(4).to_string())
    print('failure reasons:', sc.failure_reason.value_counts(dropna=False).to_dict())
    print('LLM calls/episode', round(sc.llm_calls.mean(), 2), '| tool calls/episode', round(sc.n_tool_calls.mean(), 2),
          '| tokens/episode', int(sc.tokens.mean()), '| latency s', round(sc.latency_sec.mean(), 1))
    wrong = sc[~sc.correct & sc.success]
    for r in wrong.head(12).itertuples():
        print('WRONG', r.patient_id, r.current_visit, r.query, 'ans', r.answer, 'ref', r.reference)


if __name__ == '__main__':
    main()
