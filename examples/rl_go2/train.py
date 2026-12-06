"""Train the Go2 to walk on command with Brax PPO on MJX (the PPO settings of examples/rl_microduck,
which are also Playground's Go1 joystick settings).

usage: python3 train.py [--steps 200000000] [--envs 8192] [--smoke]
                        [--xml go2_mjx.xml] [--out policy.pkl] [--seed 0] [--dr]
--smoke runs a tiny CPU-sized job to check that everything wires up.
--xml trains on another model of the Go2 (the paper's fault-injection study trains on faulty ones);
--dr randomises body masses, centres of mass and friction per environment (go2_env.domain_randomize).
Writes policy.pkl (Brax params) and reports progress through train_report on Scale Train.
"""
import argparse
import functools
import json
import pickle
import time

import jax
import numpy as np
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as ppo

from go2_env import XML, Go2Joystick, domain_randomize

try:
    from train_report import report
except ImportError:
    def report(kind, payload):
        print(kind, json.dumps(payload)[:300])

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=200_000_000)
ap.add_argument("--envs", type=int, default=8192)
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--xml", default=str(XML))
ap.add_argument("--out", default="policy.pkl")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--dr", action="store_true")
a = ap.parse_args()
if a.smoke:
    a.steps, a.envs = 20_000, 32

print("devices", jax.devices(), flush=True)
report("start", {"devices": str(jax.devices()), "steps": a.steps, "envs": a.envs, "xml": a.xml,
                 "seed": a.seed, "dr": a.dr})
env = Go2Joystick(xml=a.xml)
t0 = time.time()


def progress(step, metrics):
    if not any(k.startswith("eval/") for k in metrics):
        return
    m = {k: float(v) for k, v in metrics.items() if k.startswith("eval/") and np.ndim(v) == 0}
    m = {k: round(v, 4) for k, v in m.items() if "std" not in k}
    m["step"], m["minutes"] = int(step), round((time.time() - t0) / 60, 2)
    print(json.dumps(m), flush=True)
    report("progress", m)


make_networks = functools.partial(ppo_networks.make_ppo_networks, policy_hidden_layer_sizes=(128, 128, 128, 128))
make_policy, params, _ = ppo.train(
    environment=env, num_timesteps=a.steps, num_evals=4 if a.smoke else 11, episode_length=1000,
    normalize_observations=True, action_repeat=1, unroll_length=20, num_minibatches=4 if a.smoke else 32,
    num_updates_per_batch=4, discounting=0.97, learning_rate=3e-4, entropy_cost=1e-2, num_envs=a.envs,
    batch_size=16 if a.smoke else 256, max_grad_norm=1.0, network_factory=make_networks, seed=a.seed,
    randomization_fn=domain_randomize if a.dr else None,
    progress_fn=progress, num_eval_envs=8 if a.smoke else 128)

with open(a.out, "wb") as f:
    pickle.dump(jax.device_get(params), f)
report("done", {"minutes": round((time.time() - t0) / 60, 2)})
print("done", flush=True)
