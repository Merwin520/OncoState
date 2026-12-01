#!/usr/bin/env python3
"""OncoState-Agent on the Exp 3.1 revision timeline (Figure 2e).

Same agent as the natural and late timelines: the agent (glioma_onco_agent.install: same model, prompt, read_patient_state + calculate, state_view).
Unchanged from Exp 3.1: the cohort (59 patients with >= 4 visits), the revision timeline (common.steps / install_revision: V2 reported
x1.6 until the V3 step, then the corrected record arrives with the revision note in the query text, RevQueryMap), 1 repeat as for the
stateless / stateful / long-context comparators. State maintenance is run_deterministic.oncostate_revision (durable OncoState: revise()
then persistent_step, no LLM); the stored version after every step is what read_patient_state returns. The rebuilt state answers are
checked against the archived outputs/exp31/raw/oncostate_revision.jsonl before any LLM call.

  OPENAI_BASE_URL=<server> OPENAI_API_KEY=<key> EXP22B_MODEL=<model> python glioma_revision_agent.py --workers 64
Output: outputs/oncostate_llm_agent/glioma/raw/onco_agent_revision.jsonl (resumable)."""
import argparse
import json
import shutil
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'exp31_strong_baselines'))
import glioma_onco_agent as GA  # noqa: E402
from common import OUT as OUT31, A, cohort, install_revision, steps  # noqa: E402
import run_llm as RL  # noqa: E402  (RevQueryMap, unchanged)
import run_deterministic as RD  # noqa: E402  (oncostate_revision, unchanged)
from state.versioning import VersionStore  # noqa: E402

T = GA.T
RAW = GA.OUT / 'raw/onco_agent_revision.jsonl'
STATES = GA.OUT / 'states/locked_revision'

import sys as _sys, pathlib as _pathlib  # noqa: E402
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1]))  # experiments/ (llm_backend.py)


def build_states(coh):
    """Durable OncoState on the revision timeline, one stored version per step (same code path as run_deterministic.oncostate_revision)."""
    shutil.rmtree(STATES, ignore_errors=True)                         # deterministic rebuild from scratch every run
    store, states, recs = VersionStore(STATES), {}, []
    orig_step = RD.persistent_step
    for pid, v in coh.items():
        seq = []

        def step(store_, src, pid_, cur, cfg, now):
            r = orig_step(store_, src, pid_, cur, cfg, now=now); seq.append(store_.latest(pid_)); return r
        RD.persistent_step = step
        try:
            recs += RD.oncostate_revision(pid, v, store, durable=True)
        finally:
            RD.persistent_step = orig_step
        assert len(seq) == len(steps(v, 'revision'))
        states[pid] = seq
    arch = {(r['patient_id'], r['step_index'], r['query']): r['structured_answer'] for r in map(json.loads, open(OUT31 / 'raw/oncostate_revision.jsonl'))}
    new = {(r['patient_id'], r['step_index'], r['query']): r['structured_answer'] for r in recs}
    bad = [k for k in arch.keys() | new.keys() if json.dumps(arch.get(k), sort_keys=True, default=str) != json.dumps(new.get(k), sort_keys=True, default=str)]
    assert not bad and len(arch) == len(new), f'rebuilt states differ from Exp 3.1: {len(bad)} answers, e.g. {bad[:3]}'
    return states


def sequence(G, client, pid, visits, rep, states):
    out, uid = [], uuid.uuid4().hex
    for i, (cur, avail, tag) in enumerate(steps(visits, 'revision')):
        view = GA.state_view(states[pid][i])
        assert view['current_visit'] == cur and set(view['observed_visits_in_order']) == set(avail)
        for q in T.queries_for(pid, avail, cur):
            log = []
            A.VisitClock.set(pid, visits, avail, cur, log)
            GA._view.v = view
            t0 = time.time()
            ep = G.episode(client, pid, rep, T.qid(cur, q, tag))
            ep.update(system=GA.SYSTEM_NAME, mode='revision', step_index=i, current_visit=cur, available=avail, tag=tag, visit_depth=len(avail),
                      query=q, state_version=view['state_version'], clock_log=[dict(visit=x['visit'], allowed=x['allowed']) for x in log],
                      wall_sec=round(time.time() - t0, 2))
            out.append(ep)
    for ep in out:
        ep['sequence_uid'] = uid
    out.append(dict(system=GA.SYSTEM_NAME, mode='revision', patient_id=pid, repeat_id=rep, query='_end', sequence_uid=uid,
                    api_failed=any((not e.get('success', True)) and (e.get('failure_reason') or '').startswith('RuntimeError: api') for e in out)))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=64); ap.add_argument('--pilot', type=int, default=0)
    ap.add_argument('--build-only', action='store_true'); a = ap.parse_args()
    G = GA.install()
    install_revision(); G.QUERIES = RL.RevQueryMap()
    coh = cohort(4)
    states = build_states(coh)
    print('states rebuilt; answers identical to Exp 3.1 oncostate_revision for', len(coh), 'patients', flush=True)
    if a.build_only:
        return
    global RAW
    if a.pilot:
        coh = dict(list(coh.items())[:a.pilot]); RAW = RAW.with_name('pilot_' + RAW.name)
    done = set()
    if RAW.exists():
        for l in RAW.read_text().splitlines():
            j = json.loads(l)
            if j['query'] == '_end' and not j['api_failed']:
                done.add(j['patient_id'])
    jobs = [(p, v) for p, v in coh.items() if p not in done]
    from llm_backend import make_client  # experiments/llm_backend.py
    client = make_client()
    print(f'revision: sequences {len(jobs)} model {G.MODEL} prompt sha256 {G.PROMPT_HASH[:16]}', flush=True)
    n = 0
    with ThreadPoolExecutor(a.workers) as ex, open(RAW, 'a') as f:
        for fu in as_completed([ex.submit(sequence, G, client, p, v, 0, states) for p, v in jobs]):
            for ep in fu.result():
                f.write(json.dumps(ep, default=str) + '\n')
            f.flush(); n += 1
            if n % 10 == 0:
                print(n, '/', len(jobs), time.strftime('%H:%M:%S'), flush=True)
    print('finished', n)


if __name__ == '__main__':
    main()
