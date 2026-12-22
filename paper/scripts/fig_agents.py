"""Figures for the agent study (Q2): the teaser (Fig. teaser) and the qualitative examples.

    uv run --with rtree --with matplotlib python paper/scripts/fig_agents.py [--out paper/figures]

Reads the run workspaces in paper/experiments/q2/runs_grid/ (untracked; written by run.py) and the
per-run scores in paper/experiments/q2/results/. Each model is the MJCF the run ended with (the
file score.py scores: robot.xml, or out/robot.xml for mechasmith), loaded with MuJoCo at qpos0 and
rendered offscreen. Parts that the independent checker (paper/experiments/checker/checker.py)
reports as floating are drawn red, the rest of an invalid model grey, and a valid model blue.
Every number printed in a figure is read from the checker or the result file, and the script stops
if the two disagree. Nothing here changes a model or its score.

The teaser's error line is produced by mechasmith itself: two boxes 3 mm apart, attached.

Writes figures/teaser.pdf and figures/q2_examples.pdf.
"""
from __future__ import annotations

import argparse
import json
import textwrap
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import ConnectionPatch, Rectangle  # noqa: E402

PAPER = Path(__file__).resolve().parents[1]
Q2 = PAPER / "experiments" / "q2"
RUNS = Q2 / "runs_grid"
sys.path.insert(0, str(PAPER / "experiments" / "checker"))
from checker import _part_geoms, check  # noqa: E402

RED = (0.84, 0.15, 0.16, 1.0)        # floating parts
GREY = (0.74, 0.76, 0.79, 1.0)       # the rest of an invalid model
BLUE = (0.42, 0.58, 0.78, 1.0)       # valid models

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
    "mathtext.fontset": "stix", "font.size": 7, "pdf.fonttype": 42, "ps.fonttype": 42,
})
MONO = {"family": "monospace", "size": 5.6}
# The library's name as printed in the figures. AnonLib for the double-blind submission
# (LIB_NAME=mechasmith for the camera-ready); keep it the same as \\ms in main.tex.
LIB = __import__("os").environ.get("LIB_NAME", "AnonLib")

# Runs shown. Teaser: the G1 with the most floating parts in the grid, and a mechasmith G1 with
# the same joints and mass. Examples: one invalid raw-MJCF run per robot, next to the mechasmith
# run with the same seed and only build feedback.
TEASER = (("rebuild_g1", "mjcf/basic", 0), ("rebuild_g1", "mechasmith/basic", 0))
EXAMPLES = [  # (task, label, invalid run (cond, seed), valid run (cond, seed), view azimuth)
    ("rebuild_robotiq_2f85", "Robotiq 2F-85", ("mjcf/basic", 1), ("mechasmith/basic", 0), 140.0),
    ("rebuild_go2", "Go2", ("mjcf/basic", 0), ("mechasmith/basic", 0), 140.0),
    ("rebuild_so101", "SO-101", ("mjcf/basic", 0), ("mechasmith/basic", 0), 130.0),
    ("specify_leg", "5-DoF leg (specify)", ("mjcf/basic", 0), ("mechasmith/basic", 0), 140.0),
]
COND = {"mjcf/basic": "MJCF", "codecad/basic": "code CAD", "mechasmith/basic": LIB}


def deliverable(task: str, cond: str, seed: int) -> Path:
    """The MJCF a run ended with: robot.xml (mjcf, codecad) or out/robot.xml (mechasmith)."""
    ws = RUNS / task / cond.replace("/", "_") / f"s{seed}" / "ws"
    return ws / "out" / "robot.xml" if cond.startswith("mechasmith") else ws / "robot.xml"


def score(task: str, cond: str, seed: int) -> dict:
    return json.loads((Q2 / "results" / f"{task}__{cond.replace('/', '_')}__s{seed}.json").read_text())["score"]


class Shot:
    """One offscreen render of a model, with what the checker found and a world-to-pixel map."""

    def __init__(self, task, cond, seed):
        self.task, self.cond, self.seed = task, cond, seed
        self.xml = deliverable(task, cond, seed)
        self.check = check(str(self.xml))
        self.score = score(task, cond, seed)
        # The figure must show what the paper's numbers say.
        assert self.check["valid"] == self.score["valid"], (task, cond, seed)
        assert len(self.check["floating_parts"]) == self.score["floating"], (task, cond, seed)
        assert len(self.check["detached_bodies"]) == self.score["detached"], (task, cond, seed)
        self.m = mujoco.MjModel.from_xml_path(str(self.xml))
        self.d = mujoco.MjData(self.m)
        mujoco.mj_forward(self.m, self.d)
        m = self.m
        self.parts = set(_part_geoms(m))
        gname = lambda g: m.geom(g).name or f"geom{g}"     # the checker's naming
        floating = {f["geom"] for f in self.check["floating_parts"]}
        for g in range(m.ngeom):
            if g not in self.parts:
                m.geom_rgba[g] = (0, 0, 0, 0)                # floor, collision-only geoms
            elif gname(g) in floating:
                m.geom_rgba[g] = RED
            else:
                m.geom_rgba[g] = BLUE if self.check["valid"] else GREY
            m.geom_matid[g] = -1
        m.vis.headlight.ambient[:] = 0.42
        m.vis.headlight.diffuse[:] = 0.58
        m.vis.headlight.specular[:] = 0.08

    @property
    def n_parts(self):
        return self.check["parts"]

    def bounds(self):
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        for g in self.parts:
            r = self.m.geom_rbound[g] if self.m.geom_rbound[g] > 0 else 0.01
            lo = np.minimum(lo, self.d.geom_xpos[g] - 0.6 * r)
            hi = np.maximum(hi, self.d.geom_xpos[g] + 0.6 * r)
        return lo, hi

    def render(self, lookat, distance, azimuth=140.0, elevation=-15.0, size=1400):
        """RGB on white (uncropped) and a function mapping world points to pixel (x, y)."""
        m, d = self.m, self.d
        m.vis.global_.offwidth = max(m.vis.global_.offwidth, size)
        m.vis.global_.offheight = max(m.vis.global_.offheight, size)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = lookat
        cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
        opt = mujoco.MjvOption()
        opt.sitegroup[:] = 0
        opt.flags[mujoco.mjtVisFlag.mjVIS_LIGHT] = 0
        with mujoco.Renderer(m, size, size) as r:
            r.update_scene(d, cam, opt)
            rgb = r.render().copy()
            r.enable_depth_rendering()
            r.update_scene(d, cam, opt)
            depth = r.render().copy()
        fg = depth < depth.max() - 1e-6
        rgb[~fg] = 255

        az, el = np.radians(azimuth), np.radians(elevation)
        fwd = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        right = np.cross(fwd, [0, 0, 1.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        eye = np.asarray(lookat) - distance * fwd
        f = (size / 2) / np.tan(np.radians(m.vis.global_.fovy) / 2)

        def project(p):
            v = np.asarray(p) - eye
            z = v @ fwd
            return size / 2 + f * (v @ right) / z, size / 2 - f * (v @ up) / z

        return rgb, fg, project


def crop_box(fgs, pad=0.03):
    """One crop rectangle covering the foreground of several same-size renders."""
    ys, xs = np.nonzero(np.logical_or.reduce(fgs))
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    p = int(pad * max(y1 - y0, x1 - x0))
    h, w = fgs[0].shape
    return max(0, y0 - p), min(h, y1 + p + 1), max(0, x0 - p), min(w, x1 + p + 1)


def shared_frame(shots, scale=1.45):
    """Each model centred on its own parts, all at one camera distance, so a pair is to scale."""
    spans = [np.linalg.norm(np.subtract(*s.bounds()[::-1])) for s in shots]
    return [(s.bounds()[0] + s.bounds()[1]) / 2 for s in shots], scale * max(spans)


def attachment_error() -> str:
    """The error mechasmith raises for a part drawn 3 mm from the part it is attached to."""
    from mechasmith import Assembly, AttachmentError, BOUGHT, Component, box, color
    grey = color("#888888")
    torso = Component.world("torso", box((-60, -50, 0), (60, 50, 200)), BOUGHT, grey)
    asm = Assembly("g1", root=torso, floating=True)
    waist = Component.world("waist", box((-30, -30, -63), (30, 30, -3)), BOUGHT, grey)
    try:
        asm.attach(torso, waist)
    except AttachmentError as e:
        return f"{type(e).__name__}: {e}"
    raise RuntimeError("expected an AttachmentError")


# ---------------------------------------------------------------- figures

def teaser(out: Path):
    raw, ms = Shot(*TEASER[0]), Shot(*TEASER[1])
    sr, sm = raw.score, ms.score
    # Same task answer by the scores that do not look at geometry.
    assert sr["joint_success"] == sm["joint_success"] == 1.0
    assert abs(sr["mass_g"] - sm["mass_g"]) < 1.0

    (c_raw, c_ms), dist = shared_frame([raw, ms], scale=1.25)
    az, el = 150.0, -8.0
    full = [s.render(c, dist, az, el) for s, c in ((raw, c_raw), (ms, c_ms))]
    y0, y1, x0, x1 = crop_box([f[1] for f in full])
    # Close-up of the waist, where the raw model's motor floats 3 mm under the torso.
    zoom_d, zaz, zel = 0.24, 180.0, 0.0
    zooms = [s.render(s.d.body("waist_roll_link").xpos, zoom_d, zaz, zel, size=700) for s in (raw, ms)]
    zy0, zy1, zx0, zx1 = 170, 560, 150, 550

    fig = plt.figure(figsize=(3.25, 2.55))
    W, H = fig.get_size_inches()
    top, bot = 0.90, 0.255                               # robot band, in figure fractions
    for k, (shot, (rgb, fg, proj), (zrgb, _, _)) in enumerate(zip((raw, ms), full, zooms)):
        x_left = 0.005 + 0.5 * k
        ax = fig.add_axes([x_left, bot, 0.27, top - bot])
        ax.imshow(rgb[y0:y1, x0:x1])
        ax.set_axis_off()
        zx = fig.add_axes([x_left + 0.275, bot + 0.30, 0.205, 0.205 * W / H * (zy1 - zy0) / (zx1 - zx0)])
        zx.imshow(zrgb[zy0:zy1, zx0:zx1])
        zx.set_xticks([]), zx.set_yticks([])
        for sp in zx.spines.values():
            sp.set_linewidth(0.6), sp.set_color("0.35")
        # Box on the full view around the zoomed region, and a leader line.
        c = shot.d.body("waist_roll_link").xpos
        half = zoom_d * np.tan(np.radians(shot.m.vis.global_.fovy) / 2) * 0.55
        px = [proj(c + np.array([0, sy * half, sz * half])) for sy in (-1, 1) for sz in (-1, 1)]
        xs, ys = [p[0] - x0 for p in px], [p[1] - y0 for p in px]
        ax.add_patch(Rectangle((min(xs), min(ys)), max(xs) - min(xs), max(ys) - min(ys),
                               fill=False, lw=0.6, ec="0.25"))
        fig.add_artist(ConnectionPatch((max(xs), min(ys)), (0, 1), "data", "axes fraction",
                                       axesA=ax, axesB=zx, lw=0.5, color="0.35"))
        fig.add_artist(ConnectionPatch((max(xs), max(ys)), (0, 0), "data", "axes fraction",
                                       axesA=ax, axesB=zx, lw=0.5, color="0.35"))
        zx.text(0.5, -0.06, "waist", transform=zx.transAxes, ha="center", va="top", fontsize=6,
                color="0.3")

    fig.text(0.25, 0.975, "(a) Agent writes raw MJCF", ha="center", va="top", fontsize=7.5, weight="bold")
    fig.text(0.75, 0.975, f"(b) Agent writes {LIB}", ha="center", va="top", fontsize=7.5,
             weight="bold")
    n_float, n_parts, n_det = sr["floating"], raw.n_parts, sr["detached"]
    fig.text(0.25, 0.235, "Loads in MuJoCo without error.\n"
             f"Checker: {n_float} of {n_parts} parts floating,\n{n_det} bodies detached.",
             ha="center", va="top", fontsize=6.6, linespacing=1.25)
    fig.text(0.75, 0.235, f"Checker: {sm['floating']} floating, {sm['detached']} detached.\n"
             f"In {LIB}, a 3 mm gap is an error:",
             ha="center", va="top", fontsize=6.6, linespacing=1.25)
    err = attachment_error()
    fig.text(0.75, 0.118, textwrap.fill(err, 32), ha="center", va="top", fontdict=MONO, color=RED[:3],
             linespacing=1.2, bbox=dict(boxstyle="round,pad=0.25", fc="0.96", ec="0.75", lw=0.4))
    fig.add_artist(plt.Line2D([0.5, 0.5], [0.04, 0.95], lw=0.5, color="0.7"))
    fig.savefig(out / "teaser.pdf")
    plt.close(fig)
    print(f"teaser: {TEASER[0]} floating {n_float}/{n_parts}, detached {n_det}; {TEASER[1]} valid;"
          f" mass {sr['mass_g']} vs {sm['mass_g']} g; error: {err}")


def examples(out: Path):
    fig = plt.figure(figsize=(6.75, 1.5))
    n = len(EXAMPLES)
    w = 1.0 / n
    for i, (task, label, (cb, sb), (cg, sg), az) in enumerate(EXAMPLES):
        bad, good = Shot(task, cb, sb), Shot(task, cg, sg)
        assert not bad.check["valid"] and good.check["valid"] and good.score["solved"]
        (cb_, cg_), dist = shared_frame([bad, good])
        rs = [s.render(c, dist, az, -15.0, size=1000) for s, c in ((bad, cb_), (good, cg_))]
        y0, y1, x0, x1 = crop_box([r[1] for r in rs])
        for k, ((rgb, _, _), tag) in enumerate(zip(rs, (COND[cb], COND[cg]))):
            ax = fig.add_axes([i * w + 0.004 + k * (w / 2 - 0.004), 0.25, w / 2 - 0.008, 0.56])
            ax.imshow(rgb[y0:y1, x0:x1])
            ax.set_axis_off()
            fig.text(i * w + (2 * k + 1) * w / 4, 0.815, tag, ha="center", va="bottom", fontsize=6.4,
                     color="0.3", style="italic" if k else "normal")
        s = bad.score
        what = f"{s['floating']} of {bad.n_parts} parts floating"
        what += f", {s['detached']} detached" if s["detached"] else ""
        if task.startswith("rebuild"):
            assert s["joint_success"] == 1.0 and s["sign_ok"] and s["mass_err"] < 0.01
            rest = "joints and mass match the reference"
        else:
            assert all(s["requirements"].values())
            rest = "every stated requirement met"
        fig.text(i * w + w / 2, 0.985, label, ha="center", va="top", fontsize=7.5, weight="bold")
        fig.text(i * w + w / 2, 0.215, f"{COND[cb]}: {what};\n{rest}", ha="center", va="top",
                 fontsize=6.4, linespacing=1.2)
        if i:
            fig.add_artist(plt.Line2D([i * w, i * w], [0.04, 0.96], lw=0.5, color="0.75"))
        print(f"{task}: {cb} s{sb} {what}; {cg} s{sg} valid and solved; {rest}")
    fig.savefig(out / "q2_examples.pdf")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(PAPER / "figures"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    teaser(out)
    examples(out)
