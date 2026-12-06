# Teaching the mechasmith Go2 to walk

The same RL loop as `examples/rl_microduck` (MJX and Brax PPO, same versions and PPO settings), on
mechasmith's Unitree Go2. The task follows MuJoCo Playground's Go1 joystick task.

1. Export the training model and copy it here, unedited:
   ```bash
   uv run mechasmith build go2 --sim mjx
   cp build/go2/robot_mjx.xml examples/rl_go2/go2_mjx.xml
   ```
2. Check that everything wires up, on CPU (about a minute):
   ```bash
   cd examples/rl_go2
   uv run --no-project --python 3.12 --with jax==0.7.2 --with brax==0.14.2 --with mujoco==3.17.0 \
       --with mujoco-mjx==3.17.0 python train.py --smoke
   ```
3. Train on one GPU: `python train.py --steps 200000000` (after
   `pip install "jax[cuda12]==0.7.2" brax==0.14.2 mujoco==3.17.0 mujoco-mjx==3.17.0`).

The task (`go2_env.py`): the export drives the motors by torque, so the environment closes a PD
loop (Kp 50, Kd 1) at every 4 ms physics step around the policy's joint targets (home pose plus
0.5 rad times the action), 50 decisions a second. The policy sees body velocity and rates,
gravity, joint angles and velocities, its last action and the command (forward and sideways speed,
turn rate). Rewards and scales are Playground's Go1 joystick ones: velocity tracking, level body,
loose pose prior, foot air time and swing clearance, no foot slip, small torques, energy and action
changes. Commands: forward -0.6 to 1.5 m/s, sideways +-0.5 m/s, turn +-1 rad/s, a new one every
8 s; pushes every 3 s.

The paper's fault-injection study (Q3) trains it on faulty Go2 models:
`paper/experiments/q3/run_q3.py --robot go2`, submitted with `scale_train_go2.sh`.
