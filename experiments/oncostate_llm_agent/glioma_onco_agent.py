#!/usr/bin/env python3
"""OncoState-Agent on MU-Glioma-Post: an LLM agent that answers every query by reading the OncoState patient state.

Same LLM agent as the comparators: exp22b_agent.episode (Exp 1 harness, hash-checked through multivisit_longitudinal/agent_adapter.install),
same model (Qwen3.5-9B, local vLLM), MAX_TURNS, Responses-API loop, JSON parser patch, query texts, answer formats, definitions and
validator. What differs is what the agent works on:
  * comparators: raw visit records through list_visits / get_visit_record / calculate;
  * OncoState-Agent: the latest stored OncoState version through read_patient_state / calculate.
The OncoState state is synchronized by the unchanged Exp 2.8 code (run_oncostate.run_patient: synchronize / persistent_step / VersionStore)
when a visit arrives; this is the system's state maintenance and involves no LLM. read_patient_state returns a compact view of the stored
version: per observed visit the measured burden plus the longitudinal quantities that OncoState derives from its history with the frozen
definitions (queries.reference_answers applied to the history prefix). The LLM must find the right visit and fields, use the right
definition and return the requested JSON.

  python glioma_onco_agent.py --cohort dev|locked --mode natural|late --repeats 3 --workers 32 [--pilot N] [--mock]
Outputs: outputs/oncostate_llm_agent/glioma/{states,raw}/
"""
import argparse
import hashlib
import json
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
MV = HERE.parent / 'multivisit_longitudinal'
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(MV))
import agent_adapter as AA  # noqa: E402
import mu_glioma_adapter as A  # noqa: E402
import queries as Q  # noqa: E402
import run_oncostate as RO  # noqa: E402  (also puts the Exp 2.8 state package on sys.path)
import timeline as T  # noqa: E402
from state.versioning import VersionStore  # noqa: E402

OUT = HERE.parents[1] / 'outputs/oncostate_llm_agent/glioma'
SYSTEM_NAME = 'onco_agent'

OLD_INTRO = 'Each visit has a released tumour segmentation that has already been measured; you work through the tools listed below.'
NEW_INTRO = ('Each visit has a released tumour segmentation that has already been measured. The patient has an OncoState record: a '
             'persistent, versioned longitudinal state that is updated whenever a visit arrives. It holds every visit that has arrived, '
             'its measurements and treatment reports, and the longitudinal quantities derived from the history with the definitions '
             'below (previous / first visit, changes, nadir to date, step direction, reversal, treatments started). Read it with '
             'read_patient_state; it always reflects the current moment.')
assert OLD_INTRO in AA.SYSTEM
SYSTEM = AA.SYSTEM.replace(OLD_INTRO, NEW_INTRO)

TOOLS = [
    {'type': 'function', 'name': 'read_patient_state',
     'description': 'The latest stored OncoState version of the patient: current visit, observed visits in chronological order, and per '
                    'visit the burden (mL), days from diagnosis, treatment reports and the derived longitudinal quantities at that visit.',
     'parameters': {'type': 'object', 'properties': {'patient_id': {'type': 'string'}}, 'required': ['patient_id']}},
    AA.TOOLS[2],                                                       # calculate, identical
]

_view = threading.local()


# ------------------------------------------------------------------------------------------------------------- cohorts

import sys as _sys, pathlib as _pathlib  # noqa: E402
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1]))  # experiments/ (llm_backend.py)
def dev_cohort():
    """Development patients: exactly two valid ordered visits (excluded from the locked >=3-visit cohort, disjoint from it)."""
    m = pd.read_csv(T.OUT / 'cohort_manifest.csv')
    m = m[(m.included_or_excluded == 'excluded') & (m.exclusion_reason == 'fewer than 3 valid visits (2)') & (m.visit_valid == True)]  # noqa: E712
    coh = {p: list(g.sort_values('visit_index').visit_id) for p, g in m.groupby('patient_id')}
    return {p: v for p, v in coh.items() if len(v) == 2}


def cohort(name):
    return T.cohort() if name == 'locked' else dev_cohort()


# ------------------------------------------------------------------------------------------------------------- state
def build_states(coh, mode, root, sync_raw):
    """Run the unchanged OncoState synchronization for every patient (deterministic, no LLM). Returns {pid: [state per step]}."""
    if not sync_raw.exists():
        root.parent.mkdir(parents=True, exist_ok=True); sync_raw.parent.mkdir(parents=True, exist_ok=True)
        store = VersionStore(root)
        with open(sync_raw, 'w') as f:
            for pid, visits in coh.items():
                for r in RO.run_patient(pid, visits, mode, store):
                    f.write(json.dumps(r, default=str) + '\n')
                assert store.verify(pid), f'lineage broken for {pid}'
    ver = {}
    for l in sync_raw.read_text().splitlines():
        r = json.loads(l)
        if r['query'] == '_sync':
            ver[(r['patient_id'], r['step_index'])] = r['state_version']
    out = {}
    for pid in coh:
        lin = json.loads((root / pid / 'lineage.json').read_text())
        files = {v['state_version']: v['file'] for v in lin['versions']}
        n = len(T.steps(coh[pid], mode))
        out[pid] = [json.loads((root / pid / files[ver[(pid, i)]]).read_text()) for i in range(n)]
    return out


def r2(x):
    return None if x is None else round(float(x), 2)


def state_view(s):
    """Compact view of one stored OncoState version (what read_patient_state returns)."""
    order, cur = s['protocol_timepoints'], s['current_timepoint']
    upto = order[:order.index(cur) + 1]
    obs = [tp for tp in upto if s['observation_status'].get(tp) in ('observed', 'late_arrival')]
    h = s['history']
    burden = {tp: h[tp]['fields']['burden_ml']['value'] for tp in obs}
    tre = {tp: h[tp]['fields']['treatments_reported']['value'] for tp in obs}
    rows = []
    for k, tp in enumerate(obs):
        a = Q.reference_answers([(v, burden[v]) for v in obs[:k + 1]], tre)        # frozen definitions over the history prefix
        row = dict(visit=tp, days_from_diagnosis=h[tp]['fields']['days_from_diagnosis']['value'], burden_ml=burden[tp],
                   treatments_reported_since_previous_visit=[e['treatment'] for e in tre[tp]] if tre[tp] is not None else None)
        if k >= 1:
            row.update(previous_visit=a['Q2']['previous_visit'], previous_burden_ml=a['Q2']['previous_burden_ml'],
                       delta_from_previous_ml=a['Q3']['delta_ml'], pct_change_from_previous=a['Q3']['pct_change'],
                       first_visit=a['Q4']['first_visit'], first_burden_ml=a['Q4']['first_burden_ml'],
                       delta_from_first_ml=a['Q4']['delta_ml'], pct_change_from_first=a['Q4']['pct_change'],
                       nadir_visit_to_date=a['Q5']['nadir_visit'], nadir_burden_ml_to_date=a['Q5']['nadir_burden_ml'],
                       burden_minus_nadir_ml=a['Q5']['current_minus_nadir_ml'],
                       step_from_previous=a['Q6']['current_step'], reversal=a['Q6']['reversal'])
        row['treatments_started_by_this_visit'] = a['Q7']['treatments_started'] if 'Q7' in a else None
        rows.append(row)
    other = {tp: s['observation_status'][tp] for tp in upto if tp in s['observation_status'] and tp not in obs}
    return dict(patient_id=s['patient_id'], state_version=s['state_version'], current_visit=cur, observed_visits_in_order=obs,
                visits=rows, late_arrivals=[tp for tp in obs if s['observation_status'][tp] == 'late_arrival'],
                visits_not_observed=other)


# ------------------------------------------------------------------------------------------------------------- tools
def onco_toolbox_run(self, name, args):
    """Same contract as the comparators' Toolbox.run (JSON {'ok', 'result'|'error'}; every call logged)."""
    if name != 'read_patient_state':
        return AA._toolbox_run(self, name, args)                       # calculate (and unknown-tool errors) exactly as for the comparators
    t0 = time.time()
    try:
        pid = str(args.get('patient_id', ''))
        v = getattr(_view, 'v', None)
        if v is None or v['patient_id'] != pid:
            raise ValueError('unknown patient_id')
        res = {'ok': True, 'result': v}
    except Exception as e:
        res = {'ok': False, 'error': f'{type(e).__name__}: {e}'}
    self.calls.append(dict(name=name, args=args, seconds=round(time.time() - t0, 3), compute_seconds_if_uncached=0.0, ok=res['ok'],
                           visit_read=None, future_blocked=False, state_read=True))
    return json.dumps(res)


def install():
    G, GSA = AA.install(T.OUT / 'measurements_frozen.json')
    G.SYSTEM, G.TOOLS = SYSTEM, TOOLS
    G.Toolbox.run = onco_toolbox_run
    G.PROMPT_TEXT = SYSTEM + '\n\n' + json.dumps(TOOLS, sort_keys=True) + '\n\n' + '\n'.join(f'[{k}] {q}\nFormat: {f}' for k, (q, f) in Q.TEXT.items())
    G.PROMPT_HASH = hashlib.sha256(G.PROMPT_TEXT.encode()).hexdigest()
    return G


# ------------------------------------------------------------------------------------------------------------- run
def sequence(G, client, mode, pid, visits, rep, states):
    out, uid = [], uuid.uuid4().hex
    for i, (cur, avail, tag) in enumerate(T.steps(visits, mode)):
        _view.v = state_view(states[pid][i])
        assert _view.v['current_visit'] == cur and set(_view.v['observed_visits_in_order']) == set(avail)
        for q in T.queries_for(pid, avail, cur):
            log = []
            A.VisitClock.set(pid, visits, avail, cur, log)
            t0 = time.time()
            ep = G.episode(client, pid, rep, T.qid(cur, q, tag))
            ep.update(system=SYSTEM_NAME, mode=mode, step_index=i, current_visit=cur, available=avail, tag=tag, visit_depth=len(avail), query=q,
                      state_version=_view.v['state_version'], clock_log=[dict(visit=x['visit'], allowed=x['allowed']) for x in log],
                      wall_sec=round(time.time() - t0, 2))
            out.append(ep)
    for ep in out:
        ep['sequence_uid'] = uid
    out.append(dict(system=SYSTEM_NAME, mode=mode, patient_id=pid, repeat_id=rep, query='_end', sequence_uid=uid,
                    api_failed=any((not e.get('success', True)) and (e.get('failure_reason') or '').startswith('RuntimeError: api') for e in out)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cohort', required=True, choices=['dev', 'locked']); ap.add_argument('--mode', default='natural')
    ap.add_argument('--repeats', type=int, default=3); ap.add_argument('--workers', type=int, default=32)
    ap.add_argument('--pilot', type=int, default=0); ap.add_argument('--tag', default=''); ap.add_argument('--mock', action='store_true')
    a = ap.parse_args()
    G = install()
    coh = cohort(a.cohort)
    if a.mode == 'late':
        coh = {p: v for p, v in coh.items() if len(v) >= 4}
    states = build_states(coh, a.mode, OUT / f'states/{a.cohort}_{a.mode}', OUT / f'raw/oncostate_sync_{a.cohort}_{a.mode}.jsonl')
    if a.pilot:
        coh = dict(list(coh.items())[:a.pilot])
    raw = OUT / 'raw' / f'{"mock_" if a.mock else ""}{SYSTEM_NAME}_{a.cohort}_{a.mode}{a.tag}.jsonl'
    raw.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if raw.exists():
        for l in raw.read_text().splitlines():
            j = json.loads(l)
            if j['query'] == '_end':
                done[(j['patient_id'], j['repeat_id'])] = not j['api_failed']
    jobs = [(pid, v, r) for r in range(a.repeats) for pid, v in coh.items() if not done.get((pid, r), False)]
    print(f'{SYSTEM_NAME} {a.cohort} {a.mode}: sequences {len(jobs)} model {"MOCK" if a.mock else G.MODEL} prompt sha256 {G.PROMPT_HASH[:16]}', flush=True)
    if a.mock:
        client = MockClient()
    else:
        from llm_backend import make_client  # experiments/llm_backend.py
        client = make_client()
    n = 0
    with ThreadPoolExecutor(a.workers) as ex, open(raw, 'a') as f:
        futs = [ex.submit(sequence, G, client, a.mode, pid, v, r, states) for pid, v, r in jobs]
        for fu in as_completed(futs):
            for ep in fu.result():
                f.write(json.dumps(ep, default=str) + '\n')
            f.flush(); n += 1
            if n % 10 == 0:
                print(n, '/', len(jobs), time.strftime('%H:%M:%S'), flush=True)
    print('finished', n)


class MockClient:
    """Plumbing test only (never used for results): reads the state and copies the fields of the current visit."""
    class _R:
        def __init__(self, output, text=''):
            self.output, self.output_text, self.usage = output, text, None

    class _Call:
        type = 'function_call'

        def __init__(self, name, args):
            self.name, self.call_id, self.arguments = name, 'c0', json.dumps(args)

    def __init__(self):
        self.responses = self

    def create(self, model, input, tools, max_output_tokens):
        user = next(x['content'] for x in input if isinstance(x, dict) and x.get('role') == 'user')
        pid = user.split('\n')[0].split(': ')[1]
        q = user.split('Query: ')[1].split('\n')[0]
        outs = [json.loads(x['output']) for x in input if isinstance(x, dict) and x.get('type') == 'function_call_output']
        if not outs:
            return self._R([self._Call('read_patient_state', {'patient_id': pid})])
        v = outs[0]['result']; r = v['visits'][-1] if v['visits'][-1]['visit'] == v['current_visit'] else next(x for x in v['visits'] if x['visit'] == v['current_visit'])
        key = next(k for k, (t, _) in Q.TEXT.items() if q.endswith(t))
        ans = {'Q1': lambda: {'visit': r['visit'], 'burden_ml': r['burden_ml']},
               'Q2': lambda: {'previous_visit': r['previous_visit'], 'previous_burden_ml': r['previous_burden_ml']},
               'Q3': lambda: {'delta_ml': r['delta_from_previous_ml'], 'pct_change': r['pct_change_from_previous']},
               'Q4': lambda: {'first_visit': r['first_visit'], 'first_burden_ml': r['first_burden_ml'], 'delta_ml': r['delta_from_first_ml'], 'pct_change': r['pct_change_from_first']},
               'Q5': lambda: {'nadir_visit': r['nadir_visit_to_date'], 'nadir_burden_ml': r['nadir_burden_ml_to_date'], 'current_minus_nadir_ml': r['burden_minus_nadir_ml']},
               'Q6': lambda: {'current_step': r['step_from_previous'], 'reversal': r['reversal']},
               'Q7': lambda: {'treatments_started': r['treatments_started_by_this_visit']},
               'Q8': lambda: {'history': [{'visit': x['visit'], 'burden_ml': x['burden_ml']} for x in v['visits']]}}[key]()
        return self._R([], json.dumps(ans))


if __name__ == '__main__':
    main()
