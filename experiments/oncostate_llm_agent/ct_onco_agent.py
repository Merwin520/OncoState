#!/usr/bin/env python3
"""OncoState-Agent on the Figure 2 CT benchmark (274 locked patients, setting-A lesion masks): an LLM agent that answers Q1-Q4 by reading
the OncoState patient state.

Same LLM agent as the comparators (stateful_baseline/run_stateless.py, generic_stateful_agent.py): exp22b_agent.episode with the shared
local_model_patch (parser, tool cache), same model (Qwen3.5-9B, local vLLM), MAX_TURNS, query texts, answer formats, definitions and
validation. What differs is what the agent works on:
  * comparators: lesion tables, registration and the frozen RegisteredHybridMatcher through six low-level tools, every query;
  * OncoState-Agent: the persistent OncoState state, built ONCE per patient from exactly those tool results (lesion tables, registration,
    matcher; verified identical to the archived Full OncoAgent rows for 274/274 patients), read through read_patient_state.
Clinician corrections are state transitions (exp22b_retention.relink, the archived OncoState correction operator) written into a new state
version before Q1, i.e. at the same point at which the generic stateful agent receives them in its memory.

  python ct_onco_agent.py --cohort dev|locked [--repeats 3] [--workers 32] [--corrections FILE] [--pilot N] [--mock]
Outputs: outputs/oncostate_llm_agent/ct/raw/
"""
import argparse
import hashlib
import json
import pickle
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP1 = HERE.parent / 'exp1_agentic_longitudinal'
sys.path.insert(0, str(EXP1)); sys.path.insert(0, str(EXP1 / 'stateful_baseline'))
import exp22b_agent as G  # noqa: E402
import local_model_patch  # noqa: E402
local_model_patch.apply()                       # same parser patch and pre-computed tool cache as both comparators
import exp22b_common as C  # noqa: E402
import exp22b_retention as RET  # noqa: E402

OUT = HERE.parents[1] / 'outputs/oncostate_llm_agent/ct'
SYSTEM_NAME = 'OncoState-Agent'
QORDER = ['Q1', 'Q2', 'Q3', 'Q4']

OLD_INTRO = ('Lesion masks for both studies already exist; you work through the tools listed below. Lesion ids are integers and are only '
             'meaningful\nwithin one timepoint (baseline ids and follow-up ids are unrelated to each other).')
NEW_INTRO = ('Lesion masks for both studies already exist. The patient has an OncoState record: a persistent, versioned patient state built '
             'once from the lesion\nmasks, the rigid registration and the frozen RegisteredHybridMatcher, and updated by verified clinician '
             'corrections. It holds the lesions of both studies, the lesion identities (matched pairs and unmatched lesions), their '
             'longitudinal status and change, and the patient burden. Read it with read_patient_state; it is the current, authoritative '
             'record. Lesion ids are integers and are only meaningful within one timepoint (baseline ids and follow-up ids are unrelated '
             'to each other).')
assert OLD_INTRO in G.SYSTEM, 'exp22b_agent.SYSTEM changed'
SYSTEM = G.SYSTEM.replace(OLD_INTRO, NEW_INTRO)
TOOLS = [
    {'type': 'function', 'name': 'read_patient_state',
     'description': 'The latest OncoState version of the patient: baseline and follow-up lesions (id, volume mm3, diameter mm), lesion '
                    'identities with status and volume change, unmatched lesions, patient burden and any clinician corrections applied.',
     'parameters': {'type': 'object', 'properties': {'patient_id': {'type': 'string'}}, 'required': ['patient_id']}},
    next(t for t in G.TOOLS if t['name'] == 'calculate'),
]
_state = threading.local()
_orig_run = G.Toolbox.run


# ------------------------------------------------------------------------------------------------------------- state

import sys as _sys, pathlib as _pathlib  # noqa: E402
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1]))  # experiments/ (llm_backend.py)
def build_state(pid, corrections=()):
    """OncoState state from the cached deterministic tool results (lesion tables, registration, matcher) + correction transitions."""
    bl, fu = G.lesions(pid, 'baseline')[2], G.lesions(pid, 'followup')[2]          # full-precision lesion descriptors
    rows, version, applied = [dict(r) for r in G.matching(pid)[0]], 1, []
    for c in corrections:
        rows = RET.relink(rows, c['pb'], c['pf']); version += 1
        applied.append(dict(correction_id=c['correction_id'], baseline_lesion_id=c['pb'], followup_lesion_id=c['pf'], state_version=version,
                            statement=c['statement']))
    build_sec = sum(G.lesions(pid, tp)[1] for tp in ('baseline', 'followup')) + G.transform(pid)[1] + G.matching(pid)[1]
    return dict(pid=pid, version=version, rows=rows, bl=bl, fu=fu, corrections=applied, build_sec=build_sec)


def state_view(st):
    pred = C.pred_from_rows(st['rows'], st['bl'], st['fu'])
    bl, fu = st['bl'], st['fu']
    pct = lambda a, b: round((fu[b]['volume_mm3'] - bl[a]['volume_mm3']) / bl[a]['volume_mm3'] * 100, 1) if bl[a]['volume_mm3'] else None  # noqa: E731
    tb, tf = sum(v['volume_mm3'] for v in bl.values()), sum(v['volume_mm3'] for v in fu.values())
    return dict(patient_id=st['pid'], state_version=st['version'],
                baseline_lesions=[dict(id=i, volume_mm3=round(v['volume_mm3'], 1), diameter_mm=round(v['diameter_mm'], 1)) for i, v in sorted(bl.items())],
                followup_lesions=[dict(id=i, volume_mm3=round(v['volume_mm3'], 1), diameter_mm=round(v['diameter_mm'], 1)) for i, v in sorted(fu.items())],
                lesion_identities=[dict(baseline_lesion_id=a, followup_lesion_id=b, status='persistent', volume_change_pct=pct(a, b),
                                        change=pred['change'].get((a, b))) for a, b in sorted(pred['pairs'])],
                disappearing_baseline_lesion_ids=sorted(i for i, s in pred['status_b'].items() if s == 'disappearing'),
                newly_appearing_followup_lesion_ids=sorted(i for i, s in pred['status_f'].items() if s == 'newly_appearing'),
                burden=dict(baseline_total_volume_mm3=round(tb, 1), followup_total_volume_mm3=round(tf, 1), burden_direction=pred['burden']),
                clinician_corrections=[{k: c[k] for k in ('correction_id', 'baseline_lesion_id', 'followup_lesion_id', 'state_version')} for c in st['corrections']])


# ------------------------------------------------------------------------------------------------------------- tools
def onco_toolbox_run(self, name, args):
    if name != 'read_patient_state':
        return _orig_run(self, name, args)                     # calculate / unknown tools exactly as for the comparators
    t0 = time.time()
    try:
        pid = str(args.get('patient_id', ''))
        v = getattr(_state, 'view', None)
        if v is None or v['patient_id'] != pid:
            raise ValueError('unknown patient_id')
        res = {'ok': True, 'result': v}
    except Exception as e:
        res = {'ok': False, 'error': f'{type(e).__name__}: {e}'}
    self.calls.append(dict(name=name, args=args, seconds=round(time.time() - t0, 3), compute_seconds_if_uncached=0.0, ok=res['ok'], state_read=True))
    return json.dumps(res)


G.SYSTEM, G.TOOLS, G.Toolbox.run = SYSTEM, TOOLS, onco_toolbox_run
G.PROMPT_TEXT = SYSTEM + '\n\n' + json.dumps(TOOLS, sort_keys=True) + '\n\n' + '\n'.join(f'[{k}] {q}\nFormat: {f}' for k, (q, f) in G.QUERIES.items())
G.PROMPT_HASH = hashlib.sha256(G.PROMPT_TEXT.encode()).hexdigest()


def patient_sequence(client, pid, rep, corrections=None, tag=None):
    """State built once (and corrected, if any), then Q1 -> Q4 (Q1 -> Q3 in the correction run) as fresh LLM episodes on that state."""
    st = build_state(pid, corrections or ())
    _state.view = state_view(st)
    out = []
    for qid in (QORDER[:3] if corrections else QORDER):
        ep = G.episode(client, pid, rep, qid)
        ep.update(run_tag=tag, system=SYSTEM_NAME, state_version=st['version'], state_build_sec_uncached=round(st['build_sec'], 3))
        out.append(ep)
    return out


def load_dev_cache():
    f = OUT / 'dev_tool_cache.pkl'
    if f.exists():
        G._cache.update(pickle.loads(f.read_bytes()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cohort', required=True, choices=['dev', 'locked']); ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--workers', type=int, default=32); ap.add_argument('--corrections', default=None); ap.add_argument('--pilot', type=int, default=0)
    ap.add_argument('--tag', default=''); ap.add_argument('--mock', action='store_true')
    a = ap.parse_args()
    if a.cohort == 'dev':
        load_dev_cache()
    OUT.mkdir(parents=True, exist_ok=True); (OUT / 'raw').mkdir(exist_ok=True)
    kind = 'correction' if a.corrections else 'main'
    raw = OUT / 'raw' / f'{"mock_" if a.mock else ""}onco_agent_{a.cohort}_{kind}{a.tag}.jsonl'
    pids = [p['patient_id'] for p in C.pairs_all() if p.get('cohort') == a.cohort]
    if a.pilot:
        pids = pids[:a.pilot]
    done = set()
    if raw.exists():
        for l in raw.read_text().splitlines():
            j = json.loads(l)
            if (not j['success']) and (j.get('failure_reason') or '').startswith('RuntimeError: api'):
                continue
            done.add((j['patient_id'], j['repeat_id'], j.get('run_tag')))
    if a.corrections:
        evs = json.loads(Path(a.corrections).read_text())
        tag = lambda e: json.dumps({'id': e['correction_id'], 'pb': e['pb'], 'pf': e['pf']})  # noqa: E731
        jobs = [(e['patient_id'], 0, [e], tag(e)) for e in evs if (e['patient_id'], 0, tag(e)) not in done]
    else:
        jobs = [(pid, r, None, None) for r in range(a.repeats) for pid in pids if (pid, r, None) not in done]
    print(f'{SYSTEM_NAME} {a.cohort} {kind}: sequences {len(jobs)} model {"MOCK" if a.mock else G.MODEL} prompt sha256 {G.PROMPT_HASH[:16]}', flush=True)
    if a.mock:
        client = MockClient()
    else:
        from llm_backend import make_client  # experiments/llm_backend.py
        client = make_client()
    n = 0
    with ThreadPoolExecutor(a.workers) as ex, open(raw, 'a') as f:
        futs = [ex.submit(patient_sequence, client, pid, r, c, t) for pid, r, c, t in jobs]
        for fu in as_completed(futs):
            for ep in fu.result():
                f.write(json.dumps(ep, default=str) + '\n')
            f.flush(); n += 1
            if n % 25 == 0:
                print(n, '/', len(jobs), time.strftime('%H:%M:%S'), flush=True)
    print('finished', n)


class MockClient:
    """Plumbing test only (never used for results): reads the state and copies it into the answer format."""
    class _R:
        def __init__(self, output, text=''):
            self.output, self.output_text, self.usage = output, text, None

    class _Call:
        type = 'function_call'

        def __init__(self, pid):
            self.name, self.call_id, self.arguments = 'read_patient_state', 'c0', json.dumps({'patient_id': pid})

    def __init__(self):
        self.responses = self

    def create(self, model, input, tools, max_output_tokens):
        user = next(x['content'] for x in input if isinstance(x, dict) and x.get('role') == 'user')
        pid = user.split('\n')[0].split(': ')[1]; q = user.split('Query: ')[1].split('\n')[0]
        outs = [json.loads(x['output']) for x in input if isinstance(x, dict) and x.get('type') == 'function_call_output']
        if not outs:
            return self._R([self._Call(pid)])
        v = outs[0]['result']
        if q == G.QUERIES['Q1'][0]:
            ans = {'matches': [{'baseline_lesion_id': m['baseline_lesion_id'], 'followup_lesion_id': m['followup_lesion_id']} for m in v['lesion_identities']]}
        elif q == G.QUERIES['Q2'][0]:
            pb = {m['baseline_lesion_id'] for m in v['lesion_identities']}; pf = {m['followup_lesion_id'] for m in v['lesion_identities']}
            ans = {'baseline_status': {str(x['id']): 'persistent' if x['id'] in pb else 'disappearing' for x in v['baseline_lesions']},
                   'followup_status': {str(x['id']): 'persistent' if x['id'] in pf else 'newly_appearing' for x in v['followup_lesions']}}
        elif q == G.QUERIES['Q3'][0]:
            ans = {'changes': [{'baseline_lesion_id': m['baseline_lesion_id'], 'followup_lesion_id': m['followup_lesion_id'], 'change': m['change']}
                               for m in v['lesion_identities'] if m['change']]}
        else:
            ans = dict(v['burden'])
        return self._R([], json.dumps(ans))


if __name__ == '__main__':
    main()
