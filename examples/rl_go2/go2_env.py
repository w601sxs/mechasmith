"""Joystick walking for the mechasmith Unitree Go2, in MJX (Brax pipeline env).

The task follows MuJoCo Playground's Go1 joystick task (locomotion/go1/joystick.py), the
closest Playground quadruped, ported to a Brax PipelineEnv so it runs on the same PPO stack as
examples/rl_microduck and on mechasmith's unedited MJX export of the Go2 (go2_mjx.xml).

That export drives the motors by torque (motor actuators with the datasheet torque limits), so the
environment closes a PD loop at every physics step: torque = Kp (target - q) - Kd qdot, clipped to
the actuator's force range. The policy outputs joint position targets as offsets from the home pose
(scaled by 0.5 rad), one decision every 0.02 s (5 physics steps of 4 ms).

Observation: body linear velocity and rates in the body frame, gravity direction, joint angles
from home, joint velocities, the last action and the velocity command (forward, sideways, turn).
Rewards (Playground's Go1 scales): track the commanded planar speed and turn rate, stay level, hold
the home pose loosely, lift the feet (air time, swing clearance), do not slide the feet, small
torques, energy and action changes, stand still on a zero command.

Commands are drawn per 8 s segment: forward U(-0.6, 1.5) m/s, sideways U(-0.5, 0.5) m/s, turn
U(-1, 1) rad/s; one in ten is zero. An episode ends when the robot falls (trunk below 15 cm or
tipped past 60 degrees) or after 20 s. Occasional pushes make it robust.
"""
from pathlib import Path

import jax
import jax.numpy as jp
import mujoco
from brax import math
from brax.envs.base import PipelineEnv, State
from brax.io import mjcf

# mechasmith's training model of the Go2: `mechasmith build go2 --sim mjx`, then copy
# build/go2/robot_mjx.xml here as go2_mjx.xml (unedited).
XML = Path(__file__).with_name("go2_mjx.xml")
FEET = ["FL_foot_collision", "FR_foot_collision", "RL_foot_collision", "RR_foot_collision"]
FOOT_RADIUS = 0.022
KP, KD = 50.0, 1.0                     # Playground's Go1 uses 35, 0.5; the Go2 is 25% heavier and sagged 7 cm at 35
REWARDS = dict(tracking_lin_vel=1.0, tracking_ang_vel=0.5, lin_vel_z=-0.5, ang_vel_xy=-0.05, orientation=-5.0,
               pose=0.5, termination=-1.0, stand_still=-1.0, torques=-0.0002, action_rate=-0.01, energy=-0.001,
               feet_clearance=-2.0, feet_slip=-0.1, feet_air_time=0.1, dof_pos_limits=-1.0)
TRACKING_SIGMA = 0.25
MAX_FOOT_HEIGHT = 0.1                  # swing clearance target (m, foot bottom)
CMD_LO = (-0.6, -0.5, -1.0)
CMD_HI = (1.5, 0.5, 1.0)
SEGMENT = 400                          # control steps per command segment (8 s)
EPISODE = 1000


class Go2Joystick(PipelineEnv):
    def __init__(self, xml=XML, action_scale=0.5, kick_vel=0.3, **kw):
        sys = mjcf.load(str(xml))
        super().__init__(sys, backend="mjx", n_frames=5, **kw)
        m = sys.mj_model
        self._home = jp.array(m.keyframe("home").qpos)
        self._default = self._home[7:]
        lo, hi = jp.array(m.jnt_range[1:, 0]), jp.array(m.jnt_range[1:, 1])
        mid, half = (lo + hi) / 2, (hi - lo) / 2
        self._lo, self._hi = lo, hi
        self._soft_lo, self._soft_hi = mid - 0.95 * half, mid + 0.95 * half
        self._tau = jp.array(m.actuator_forcerange[:, 1])
        self._action_scale = action_scale
        self._kick_vel = kick_vel
        self._pose_w = jp.array([1.0, 1.0, 0.1] * 4)
        self._feet = jp.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in FEET])
        # which rows of MJX's (fixed) contact list are each foot against the floor
        ps = jax.jit(self.pipeline_init)(self._home, jp.zeros(sys.nv))
        geom = jax.device_get(ps.contact.geom)
        self._foot_rows = jp.array([[float(g1 == f or g2 == f) for g1, g2 in geom] for f in self._feet.tolist()])

    # PD on torque-controlled motors, at every physics step
    def pipeline_step(self, pipeline_state, target):
        def f(s, _):
            tau = KP * (target - s.q[7:]) - KD * s.qd[6:]
            tau = jp.clip(tau, -self._tau, self._tau)
            return self._pipeline.step(self.sys, s, tau, self._debug), None
        return jax.lax.scan(f, pipeline_state, (), self._n_frames)[0]

    def foot_contact(self, ps):
        d = jp.where(self._foot_rows > 0, ps.contact.dist[None, :], 1.0)
        return d.min(axis=1) < 0.002

    def foot_pos(self, ps):
        return ps.geom_xpos[self._feet]

    def sample_command(self, rng):
        k1, k2 = jax.random.split(rng)
        cmd = jax.random.uniform(k1, (3,), minval=jp.array(CMD_LO), maxval=jp.array(CMD_HI))
        return jp.where(jax.random.uniform(k2) < 0.1, jp.zeros(3), cmd)

    def reset(self, rng):
        rng, k1, k2 = jax.random.split(rng, 3)
        q = self._home.at[7:].add(jax.random.uniform(k1, (self._default.shape[0],), minval=-0.05, maxval=0.05))
        ps = self.pipeline_init(q, jp.zeros(self.sys.nv))
        info = dict(rng=rng, last_act=jp.zeros(self.sys.nu), command=self.sample_command(k2), step=0,
                    air_time=jp.zeros(4), last_contact=jp.ones(4, dtype=bool), feet_pos=self.foot_pos(ps),
                    rewards={k: 0.0 for k in REWARDS})
        obs = self._obs(ps, info)
        metrics = {f"reward/{k}": 0.0 for k in REWARDS}
        return State(ps, obs, jp.zeros(()), jp.zeros(()), metrics, info)

    def step(self, state, action):
        info0 = state.info
        rng, kick_rng, cmd_rng = jax.random.split(info0["rng"], 3)
        push = jax.random.uniform(kick_rng, (2,), minval=-1.0, maxval=1.0) * self._kick_vel
        push = jp.where(info0["step"] % 150 == 149, push, jp.zeros(2))
        ps0 = state.pipeline_state
        ps0 = ps0.replace(qvel=ps0.qvel.at[:2].add(push))
        target = self._default + action * self._action_scale
        ps = self.pipeline_step(ps0, target)
        x, xd = ps.x, ps.xd
        cmd = info0["command"]
        moving = jp.linalg.norm(cmd) > 0.1

        contact = self.foot_contact(ps)
        contact_filt = contact | info0["last_contact"]
        first_contact = (info0["air_time"] > 0.0) & contact_filt
        air_time = info0["air_time"] + self.dt
        feet = self.foot_pos(ps)
        feet_v = (feet - info0["feet_pos"]) / self.dt

        up = math.rotate(jp.array([0.0, 0.0, 1.0]), x.rot[0])
        fallen = (x.pos[0, 2] < 0.15) | (up[2] < 0.5)
        done = fallen.astype(jp.float32)

        local_v = math.rotate(xd.vel[0], math.quat_inv(x.rot[0]))
        local_w = math.rotate(xd.ang[0], math.quat_inv(x.rot[0]))
        q, qd = ps.q[7:], ps.qd[6:]
        tau = ps.qfrc_actuator[6:]
        speed_xy = jp.sqrt(jp.linalg.norm(feet_v[:, :2], axis=1))
        r = dict(
            tracking_lin_vel=jp.exp(-jp.sum(jp.square(cmd[:2] - local_v[:2])) / TRACKING_SIGMA),
            tracking_ang_vel=jp.exp(-jp.square(cmd[2] - local_w[2]) / TRACKING_SIGMA),
            lin_vel_z=jp.square(local_v[2]),
            ang_vel_xy=jp.sum(jp.square(local_w[:2])),
            orientation=jp.sum(jp.square(up[:2])),
            pose=jp.exp(-jp.sum(jp.square(q - self._default) * self._pose_w)),
            termination=done * (info0["step"] < EPISODE - 10),
            stand_still=jp.sum(jp.abs(q - self._default)) * ~moving,
            torques=jp.sqrt(jp.sum(jp.square(tau))) + jp.sum(jp.abs(tau)),
            action_rate=jp.sum(jp.square(action - info0["last_act"])),
            energy=jp.sum(jp.abs(qd) * jp.abs(tau)),
            feet_clearance=jp.sum(jp.abs(feet[:, 2] - FOOT_RADIUS - MAX_FOOT_HEIGHT) * speed_xy * ~contact),
            feet_slip=jp.sum(jp.sum(jp.square(feet_v[:, :2]), axis=1) * contact),
            feet_air_time=jp.sum((jp.clip(air_time, max=0.5) - 0.1) * first_contact) * moving,
            dof_pos_limits=jp.sum(jp.clip(self._soft_lo - q, min=0.0) + jp.clip(q - self._soft_hi, min=0.0)),
        )
        r = {k: v * REWARDS[k] for k, v in r.items()}
        reward = jp.clip(sum(r.values()) * self.dt, 0.0, 10000.0)

        step = info0["step"] + 1
        info = dict(info0)
        info["air_time"] = air_time * ~contact_filt
        info["last_contact"] = contact
        info["last_act"] = action
        info["feet_pos"] = feet
        info["rng"] = rng
        resample = (step % SEGMENT == 0) | fallen
        info["command"] = jp.where(resample, self.sample_command(cmd_rng), cmd)
        info["step"] = jp.where(fallen | (step > EPISODE), 0, step)
        info["rewards"] = r
        metrics = dict(state.metrics)
        metrics.update({f"reward/{k}": v for k, v in r.items()})
        return state.replace(pipeline_state=ps, obs=self._obs(ps, info), reward=reward, done=done, metrics=metrics,
                             info=info)

    def _obs(self, ps, info):
        inv = math.quat_inv(ps.x.rot[0])
        return jp.concatenate([
            math.rotate(ps.xd.vel[0], inv),                        # body velocity
            math.rotate(ps.xd.ang[0], inv) * 0.25,                 # body rates (IMU gyro)
            math.rotate(jp.array([0.0, 0.0, -1.0]), inv),          # gravity direction (IMU)
            ps.q[7:] - self._default,                              # joint angles from home
            ps.qd[6:] * 0.05,                                      # joint velocities
            info["last_act"],
            info["command"],
        ])


def domain_randomize(sys, rng):
    """Brax randomization_fn, as in examples/rl_microduck: per environment, scale every body's mass
    by U(0.8, 1.2), move its centre of mass by up to 5 mm per axis, floor friction U(0.6, 1.4)."""
    @jax.vmap
    def draw(key):
        k1, k2, k3 = jax.random.split(key, 3)
        mass = sys.body_mass * jax.random.uniform(k1, sys.body_mass.shape, minval=0.8, maxval=1.2)
        ipos = sys.body_ipos + jax.random.uniform(k2, sys.body_ipos.shape, minval=-0.005, maxval=0.005)
        mu = jax.random.uniform(k3, (), minval=0.6, maxval=1.4)
        return mass, ipos, sys.geom_friction.at[:, 0].set(mu)
    mass, ipos, friction = draw(rng)
    in_axes = jax.tree_util.tree_map(lambda x: None, sys)
    in_axes = in_axes.tree_replace({"body_mass": 0, "body_ipos": 0, "geom_friction": 0})
    sys = sys.tree_replace({"body_mass": mass, "body_ipos": ipos, "geom_friction": friction})
    return sys, in_axes
