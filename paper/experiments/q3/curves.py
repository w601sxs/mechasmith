"""Learning curves of the Q3 runs, for Q4: paper/figures/q4_curves.pdf and paper/generated/q4.json.

    python curves.py                        # from curves/<run>.json
    python curves.py --extract <dir>        # first rebuild curves/ from saved `train_job.py results` dumps

train.py posts a `progress` payload at each of its 15 evaluations and `done` when training ends;
run_q3_job.sh then posts `q3:<run>`. A job runs its runs one after another (and restarts after a
preemption), so the progress records between two `done`s, in time order, belong to the run whose
`q3:` result follows the later one. A drop in `step` marks a restarted run and discards its records.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
KEEP = ["step", "minutes", "eval/episode_reward", "eval/avg_episode_length",
        "eval/episode_reward/tracking_lin_vel", "eval/sps"]


def extract(dumps: Path) -> None:
    out = HERE / "curves"
    out.mkdir(exist_ok=True)
    for f in sorted(dumps.glob("*.txt")):
        text, dec, i, objs = f.read_text(), json.JSONDecoder(), 0, []
        while (j := text.find('{\n  "id"', i)) >= 0:
            o, i = dec.raw_decode(text, j)
            objs.append(o)
        seg, done = [], None
        for o in sorted(objs, key=lambda o: o["creation_time"]):
            kind, p = o["payload_type"], o["payload"]
            if kind == "progress":
                if seg and p["step"] <= seg[-1]["step"]:
                    seg = []
                seg.append({k: p.get(k) for k in KEEP})
            elif kind == "done":
                done, seg = (seg, p["minutes"]), []
            elif kind.startswith("q3:") and done:
                run = kind[3:]
                (out / f"{run}.json").write_text(json.dumps(
                    {"run": run, "job": o["job_id"], "train_minutes": done[1], "points": done[0]}, indent=1))
                done = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", type=Path)
    a = ap.parse_args()
    if a.extract:
        extract(a.extract)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = {"no DR": "clean-s{}", "DR": "clean-s{}-dr"}
    colors = {"no DR": "#2a78d6", "DR": "#eb6834"}
    summary = {}
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.3), constrained_layout=True)
    for g, pat in groups.items():
        runs = [json.loads((HERE / "curves" / f"{pat.format(s)}.json").read_text()) for s in range(3)]
        steps = np.array([p["step"] for p in runs[0]["points"]]) / 1e6
        rew = np.array([[p["eval/episode_reward"] for p in r["points"]] for r in runs])
        length = np.array([[p["eval/avg_episode_length"] for p in r["points"]] for r in runs])
        for ax, y in zip(axes, (rew, length)):
            ax.fill_between(steps, y.min(0), y.max(0), color=colors[g], alpha=0.18, linewidth=0)
            ax.plot(steps, y.mean(0), color=colors[g], linewidth=1.5, label=g)
        final = rew[:, -1]
        reach = [float(steps[np.argmax(r >= 0.9 * r[-1])]) for r in rew]
        summary[g] = {"seeds": 3, "final_reward_mean": round(float(final.mean()), 1),
                      "final_reward_sd": round(float(final.std(ddof=1)), 1),
                      "final_episode_length_mean": round(float(length[:, -1].mean()), 1),
                      "steps_to_90pct_mstep": reach,
                      "steps_to_length_950_mstep": [float(steps[np.argmax(r >= 950)]) if (r >= 950).any() else None
                                                    for r in length],
                      "train_minutes": [r["train_minutes"] for r in runs],
                      "eval_sps_mean": round(float(np.mean([r["points"][-1]["eval/sps"] for r in runs])))}
    axes[0].set_ylabel("eval. episode reward")
    axes[1].set_ylabel("eval. episode length")
    for ax in axes:
        ax.set_xlabel("environment steps (M)")
        ax.grid(alpha=0.25, linewidth=0.5)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, loc="lower right")
    (PAPER / "figures").mkdir(exist_ok=True)
    fig.savefig(PAPER / "figures" / "q4_curves.pdf")
    (PAPER / "generated" / "q4.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
