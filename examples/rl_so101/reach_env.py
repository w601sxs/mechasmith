"""Reaching for the mechasmith SO-101 arm, in MJX (Brax pipeline env).

The policy moves the tip of the gripper (site `gripper`) to a target point and holds it there. It
outputs a change of the five arm joints' position targets (0.05 rad per unit, every 0.02 s); the
gripper stays shut. Observation: joint angles and velocities, the tip's position, the target, the
target minus the tip, and the last action. Reward per step: minus the distance, a bonus that peaks
at the target (exp(-(d / 1 cm)^2)), and small penalties on action and joint speed.

Targets are tip positions of the correct arm (`targets_xml`, default this example's model) at random
joint angles inside 70% of each range, above 5 cm: the same targets whatever model the policy
trains on. A policy trained on a faulty model is then asked to reach the same points with the
correct arm (paper/experiments/q3/evaluate.py). Episodes last 3 s (150 decisions).
"""
from pathlib import Path

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from brax.envs.base import PipelineEnv, State
from brax.io import mjcf

XML = Path(__file__).with_name("so101_mjx.xml")
ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
STEP_RAD = 0.05
EPISODE = 150
N_TARGETS = 4096


def reach_targets(xml=XML, n=N_TARGETS, seed=0) -> np.ndarray:
    """Tip positions of the arm in `xml` at random joint angles within 70% of each range, above 5 cm."""
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)
    js = [m.joint(j).id for j in ARM]
    s = m.site("gripper").id
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        for j in js:
            lo, hi = m.jnt_range[j]
            mid, half = (lo + hi) / 2, (hi - lo) / 2
            d.qpos[m.jnt_qposadr[j]] = mid + 0.7 * half * rng.uniform(-1, 1)
        mujoco.mj_kinematics(m, d)
        if d.site_xpos[s][2] > 0.05:
            out.append(d.site_xpos[s].copy())
    return np.array(out, np.float32)


class SO101Reach(PipelineEnv):
    def __init__(self, xml=XML, targets_xml=XML, **kw):
        sys = mjcf.load_model(mujoco.MjModel.from_xml_path(str(xml)))   # mjcf.load would fuse the fixed base into the world
        n_frames = int(round(0.02 / sys.mj_model.opt.timestep))
        super().__init__(sys, backend="mjx", n_frames=n_frames, **kw)
        m = sys.mj_model
        self._arm_q = jp.array([m.jnt_qposadr[m.joint(j).id] for j in ARM])
        self._arm_v = jp.array([m.jnt_dofadr[m.joint(j).id] for j in ARM])
        self._arm_u = jp.array([m.actuator(j).id for j in ARM])
        self._lo = jp.array([m.jnt_range[m.joint(j).id][0] for j in ARM])
        self._hi = jp.array([m.jnt_range[m.joint(j).id][1] for j in ARM])
        self._site = m.site("gripper").id
        self._targets = jp.array(reach_targets(targets_xml))

    @property
    def action_size(self):
        return len(ARM)

    def _tip(self, ps):
        return ps.site_xpos[self._site]

    def reset(self, rng):
        rng, k1, k2 = jax.random.split(rng, 3)
        q = jp.zeros(self.sys.nq).at[self._arm_q].set(jax.random.uniform(k1, (len(ARM),), minval=-0.1, maxval=0.1))
        ps = self.pipeline_init(q, jp.zeros(self.sys.nv))
        target = self._targets[jax.random.randint(k2, (), 0, self._targets.shape[0])]
        info = dict(rng=rng, target=target, ctrl=q[self._arm_q], last_act=jp.zeros(len(ARM)), step=jp.zeros((), jp.int32))
        return State(ps, self._obs(ps, info), jp.zeros(()), jp.zeros(()), {"distance": jp.zeros(())}, info)

    def step(self, state, action):
        info0 = state.info
        ctrl = jp.clip(info0["ctrl"] + STEP_RAD * jp.clip(action, -1, 1), self._lo, self._hi)
        u = jp.zeros(self.sys.nu).at[self._arm_u].set(ctrl)
        ps = self.pipeline_step(state.pipeline_state, u)
        dist = jp.linalg.norm(self._tip(ps) - info0["target"])
        qd = ps.qd[self._arm_v]
        reward = (-dist + 0.5 * jp.exp(-jp.square(dist / 0.01))
                  - 0.01 * jp.sum(jp.square(action)) - 0.001 * jp.sum(jp.square(qd)))
        step = info0["step"] + 1
        rng, k = jax.random.split(info0["rng"])
        new_ep = step >= EPISODE
        info = dict(info0, ctrl=ctrl, last_act=action, rng=rng, step=jp.where(new_ep, 0, step),
                    target=jp.where(new_ep, self._targets[jax.random.randint(k, (), 0, self._targets.shape[0])],
                                    info0["target"]))
        metrics = dict(state.metrics, distance=dist)
        return state.replace(pipeline_state=ps, obs=self._obs(ps, info), reward=reward, done=jp.zeros(()),
                             metrics=metrics, info=info)

    def _obs(self, ps, info):
        tip = self._tip(ps)
        return jp.concatenate([ps.q[self._arm_q], ps.qd[self._arm_v] * 0.1, tip, info["target"],
                               info["target"] - tip, info["last_act"]])
