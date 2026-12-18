"""Does the specification check in score.py catch intent faults? Inject known faults into the
mjcf/checker seed-0 model of each under-specified task (all four are solved) and score them.

    uv run -q --with rtree python paper/experiments/q2/inject_intent.py   # writes paper/generated/intent_injection.json

Needs the untracked workspaces in q2/runs_grid; the committed JSON is the record.
"""
import sys, json, mujoco, numpy as np
from pathlib import Path
Q = Path(__file__).resolve().parent; sys.path.insert(0, str(Q))
GEN = Q.parents[1] / 'generated'
RESULTS = []
from score import score
def run(task, mut, label):
    t = json.loads((Q/'tasks'/f'{task}.json').read_text())
    ws = Q/'runs_grid'/task/'mjcf_checker'/'s0'/'ws'
    spec = mujoco.MjSpec.from_file(str(ws/'robot.xml'))
    if mut: mut(spec)
    spec.compile()
    out = ws/'_inj.xml'; out.write_text(spec.to_xml())
    try:
        sc = score(out, t, None)
    finally:
        out.unlink()
    bad = [k for k, v in sc['requirements'].items() if not v]
    RESULTS.append({'task': task, 'fault': label, 'caught': not sc['solved'], 'failed_checks': bad})
    print(f'{task:17s} {label:34s} solved={sc["solved"]} failed={bad}')
def joint(spec, n): return next(j for j in spec.joints if j.name == n)
def site(spec, n): return next(s for s in spec.sites if s.name == n)
def flip(n):
    def f(s): j = joint(s, n); j.axis = [-x for x in j.axis]
    return f
def movej(n, dv):
    def f(s): j = joint(s, n); j.pos = [a + b for a, b in zip(j.pos, dv)]
    return f
def moves(n, dv):
    def f(s): x = site(s, n); x.pos = [a + b for a, b in zip(x.pos, dv)]
    return f
def tilt(n, deg):
    def f(s):
        j = joint(s, n); a = np.array(j.axis, float); a /= np.linalg.norm(a)
        p = np.cross(a, [0, 0, 1]) if abs(a[2]) < .9 else np.cross(a, [1, 0, 0]); p /= np.linalg.norm(p)
        r = np.radians(deg); j.axis = (np.cos(r) * a + np.sin(r) * np.cross(p, a)).tolist()
    return f
for task, cases in {
  'intent_leg': [(None, 'unchanged'), (flip('knee'), 'knee axis flipped'), (tilt('hip_roll', 10), 'hip roll tilted 10 deg'),
                 (moves('foot', [0, 0, 0.005]), 'foot site 5 mm up'), (movej('knee', [0.015, 0, 0]), 'knee 15 mm forward')],
  'intent_arm': [(None, 'unchanged'), (tilt('elbow_pitch', 10), 'elbow tilted 10 deg'), (moves('tool', [0, 0, -0.02]), 'tool site 20 mm down')],
  'intent_quadruped': [(None, 'unchanged'), (flip('FL_knee'), 'FL knee flipped'), (movej('FR_hip_flex', [0.01, 0, 0]), 'FR hip 10 mm forward'),
                       (moves('RL_foot', [0, 0, 0.004]), 'RL foot site 4 mm up')],
  'intent_cart': [(None, 'unchanged'), (flip('right_wheel'), 'right wheel axis flipped'), (movej('left_wheel', [0.003, 0, 0]), 'left axle 3 mm off'),
                  (tilt('left_wheel', 5), 'left wheel tilted 5 deg')],
}.items():
    for mut, label in cases:
        try: run(task, mut, label)
        except Exception as e: print(task, label, 'ERR', e)
inj = [r for r in RESULTS if r['fault'] != 'unchanged']
out = {'injected': len(inj), 'caught': sum(r['caught'] for r in inj),
       'unchanged_models_pass': all(not r['caught'] for r in RESULTS if r['fault'] == 'unchanged'), 'cases': RESULTS}
(GEN / 'intent_injection.json').write_text(json.dumps(out, indent=1) + '\n')
print(out['caught'], 'of', out['injected'], 'caught')
