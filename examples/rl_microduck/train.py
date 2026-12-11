"""Train the duck to walk on command with Brax PPO on MJX.

usage: python3 train.py [--steps 150000000] [--envs 8192] [--smoke]
                        [--xml duck_mjx.xml] [--out policy.pkl] [--seed 0] [--dr | --kdr]
--smoke runs a tiny CPU-sized job to check that everything wires up.
--xml trains on another model of the duck (the paper's fault-injection study trains on faulty ones);
--dr randomises body masses, centres of mass and friction per environment (duck_env.domain_randomize);
--kdr adds kinematic noise: joint anchors, hinge axes and collision geoms (domain_randomize_kinematic).
Writes policy.pkl (Brax params) and reports progress and the policy through train_report
when it runs on Scale Train.
"""
import argparse
import base64
import functools
import json
import pickle
import time

import jax
import numpy as np
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as ppo

from duck_env import DuckJoystick, XML, domain_randomize, domain_randomize_kinematic

try:
    from train_report import report
except ImportError:
    def report(kind, payload):
        print(kind, json.dumps(payload)[:300])

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=150_000_000)
ap.add_argument("--envs", type=int, default=8192)
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--xml", default=str(XML))
ap.add_argument("--out", default="policy.pkl")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--dr", action="store_true")
ap.add_argument("--kdr", action="store_true", help="--dr plus kinematic noise (duck_env.domain_randomize_kinematic)")
a = ap.parse_args()
if a.smoke:
    a.steps, a.envs = 20_000, 32

print("devices", jax.devices(), flush=True)
report("start", {"devices": str(jax.devices()), "steps": a.steps, "envs": a.envs, "xml": a.xml,
                 "seed": a.seed, "dr": a.dr, "kdr": a.kdr})
env = DuckJoystick(xml=a.xml)
t0 = time.time()


V_TOP = {"v": None}   # the training ducks' average top commanded speed (speed ramp), from training metrics


def progress(step, metrics):
    if "episode/v_top" in metrics:
        V_TOP["v"] = round(float(metrics["episode/v_top"]) / max(float(metrics.get("episode/length", 1000)), 1), 3)
    if not any(k.startswith("eval/") for k in metrics):
        return   # a training-metrics call: only remember the speed ramp
    m = {k: float(v) for k, v in metrics.items() if k.startswith("eval/") and np.ndim(v) == 0}
    m = {k: round(v, 4) for k, v in m.items() if "std" not in k}
    m["train/v_top"] = V_TOP["v"]
    m["step"], m["minutes"] = int(step), round((time.time() - t0) / 60, 2)
    print(json.dumps(m), flush=True)
    report("progress", m)


def send_policy(kind, params, **extra):
    """Report the observation normaliser and policy (half precision) in base64 chunks."""
    normalizer, policy = jax.device_get(params[0]), jax.device_get(params[1])
    blob = pickle.dumps({"normalizer": jax.tree.map(np.asarray, normalizer),
                         "policy": jax.tree.map(lambda x: np.asarray(x, np.float16), policy)})
    text = base64.b64encode(blob).decode()
    parts = [text[i:i + 60_000] for i in range(0, len(text), 60_000)]
    for i, p in enumerate(parts):
        report(kind, {"i": i, "n": len(parts), "data": p, **extra})
    return len(blob), len(parts)


def snapshot(step, make_policy, params):   # a policy at every evaluation, for mid-run GIFs
    send_policy("snapshot_chunk", params, step=int(step))
    print(json.dumps({"snapshot": int(step)}), flush=True)


make_networks = functools.partial(ppo_networks.make_ppo_networks, policy_hidden_layer_sizes=(128, 128, 128, 128))
make_policy, params, _ = ppo.train(
    environment=env, num_timesteps=a.steps, num_evals=4 if a.smoke else 15, episode_length=1000,
    normalize_observations=True, action_repeat=1, unroll_length=20, num_minibatches=4 if a.smoke else 32,
    num_updates_per_batch=4, discounting=0.97, learning_rate=3e-4, entropy_cost=1e-2, num_envs=a.envs,
    batch_size=16 if a.smoke else 256, max_grad_norm=1.0, network_factory=make_networks, seed=a.seed,
    randomization_fn=domain_randomize_kinematic if a.kdr else domain_randomize if a.dr else None,
    progress_fn=progress, policy_params_fn=snapshot, log_training_metrics=True, training_metrics_steps=5_000_000, num_eval_envs=8 if a.smoke else 128)

with open(a.out, "wb") as f:
    pickle.dump(jax.device_get(params), f)

size, n = send_policy("policy_chunk", params)
report("done", {"minutes": round((time.time() - t0) / 60, 2), "policy_bytes": size, "chunks": n})
print("done", size, "bytes in", n, "chunks", flush=True)
