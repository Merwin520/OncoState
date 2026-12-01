#!/usr/bin/env python3
"""Development cohort (25 'dev' patients, disjoint from the 274 locked) for the CT OncoState-Agent: deterministic tool cache (same functions
as stateful_baseline/warm_cache.py), reference structures (exp22b_common.reference, setting A) and correction events built exactly like
exp22b_retention.events (real matching errors of the OncoState state), all events kept. Writes outputs/oncostate_llm_agent/ct/dev_*.pkl|json."""
import json
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP1 = HERE.parent / 'exp1_agentic_longitudinal'
sys.path.insert(0, str(EXP1))
import exp22b_agent as G  # noqa: E402
import exp22b_common as C  # noqa: E402

OUT = HERE.parents[1] / 'outputs/oncostate_llm_agent/ct'


def one(pid):
    G.lesions(pid, 'baseline'); G.lesions(pid, 'followup'); G.transform(pid); G.matching(pid)
    return {k: v for k, v in G._cache.items() if k[1] == pid}, C.reference(pid, 'A')


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    pids = [p['patient_id'] for p in C.pairs_all() if p.get('cohort') == 'dev']
    with Pool(25) as pool:
        parts = pool.map(one, pids, chunksize=1)
    cache = {k: v for c, _ in parts for k, v in c.items()}
    refs = {p: r for p, (_, r) in zip(pids, parts)}
    (OUT / 'dev_tool_cache.pkl').write_bytes(pickle.dumps(cache))
    (OUT / 'dev_refs.pkl').write_bytes(pickle.dumps(refs))
    evs = []
    for p in pids:
        rows = cache[('match', p)][0]; ref = refs[p]
        pairs = {(r['baseline_lesion_id'], r['followup_lesion_id']) for r in rows if r['status'] == 'persistent'}
        for g, cls in ref['gclass'].items():
            pb, pf = ref['inv_b'].get(g), ref['inv_f'].get(g)
            if cls == 'persistent' and pb is not None and pf is not None and (pb, pf) not in pairs:
                evs.append(dict(correction_id=f'D{len(evs):02d}', patient_id=p, pb=int(pb), pf=int(pf),
                                statement=f'Verified clinician correction (apply it): baseline lesion {pb} and follow-up lesion {pf} are the same lesion, '
                                          f'i.e. a matched pair.'))
    (OUT / 'dev_correction_events.json').write_text(json.dumps(evs, indent=1))
    print('dev patients', len(pids), 'cache entries', len(cache), 'correction events', len(evs))
