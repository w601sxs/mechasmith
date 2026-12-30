"""Can a vision-language model see an intent fault in renders? (Added after review.)

For each of the 19 repair faults (make_repair_tasks.py), render the faulty model and the solved model
it was made from as one contact sheet: three home-pose views and, for every joint, the home pose next
to the joint moved in its positive direction, viewed along the joint's axis. Sites are drawn as red
dots. A model gets the brief, the conventions and the sheet, and answers whether the model meets the
brief. A model detects a fault if it says FAIL on the faulty model; it is specific if it says PASS
on the correct one.

    uv run -q --with rtree --with matplotlib --with anthropic --with openai python vlm_baseline.py render
    ANTHROPIC_BASE_URL=... ANTHROPIC_API_KEY=... uv run ... python vlm_baseline.py ask [--samples 3]
    uv run ... python vlm_baseline.py aggregate      # writes paper/generated/vlm.json, table_vlm.tex

Sheets go to vlm/sheets/ (untracked); answers to results_vlm/ (committed).
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

Q = Path(__file__).resolve().parent
sys.path.insert(0, str(Q))
import score as S  # noqa: E402
from make_repair_tasks import FAULTS, SRC  # noqa: E402

SHEETS = Q / "vlm" / "sheets"
OUT = Q / "results_vlm"
GEN = Q.parents[1] / "generated"
MODELS = ["claude-opus-5-5", "azure/gpt-6.2-sol"]
# The element each fault changes, for scoring whether an answer names it.
TARGET = {"knee_flipped": "knee", "hip_roll_tilt10": "hip_roll", "foot_up5": "foot", "knee_fwd15": "knee",
          "elbow_tilt10": "elbow", "tool_down20": "tool", "FL_knee_flipped": "FL_knee",
          "FR_hip_fwd10": "FR_hip", "RL_foot_up4": "RL_foot", "right_wheel_flipped": "right_wheel",
          "left_axle_off3": "left_wheel", "left_wheel_tilt5": "left_wheel", "R2_femur_flipped": "R2_femur",
          "tool_roll_off5": "tool_roll", "carriage_tilt10": "carriage", "hip_abduct_flipped": "hip_abduct",
          "shoulder_2_flipped": "shoulder_2", "right_elbow_flipped": "right_elbow",
          "rocker_pivot_off10": "rocker"}

# Views: (name, azimuth, elevation, what the image axes are). The camera looks along
# (cos el cos az, cos el sin az, sin el); image right is that direction crossed with +z.
VIEWS = {"front": (180.0, -5.0, "seen from the front (+x): image right is +y (the robot's left), up is +z"),
         "side": (90.0, -5.0, "seen from the robot's right (-y): image right is +x (forward), up is +z"),
         "top": (90.0, -89.0, "seen from above: image right is +x (forward), image up is +y (left)")}


def cases():
    for task, faults in FAULTS.items():
        for label, _ in faults:
            rid = f"repair_{task}__{label}"
            src = SRC[task.split("_")[0]] / task / "mjcf_checker" / "s0" / "ws" / "robot.xml"
            yield rid, task, label, {"faulty": Q / "repair" / rid / "robot.xml", "correct": src}


FRAME = {}


def _frame(m, d):
    """Centre and radius of the robot's geometry at home (the floor plane left out)."""
    g = [i for i in range(m.ngeom) if m.geom_type[i] != int(mujoco.mjtGeom.mjGEOM_PLANE)]
    lo = (d.geom_xpos[g] - m.geom_rbound[g, None]).min(0)
    hi = (d.geom_xpos[g] + m.geom_rbound[g, None]).max(0)
    return (lo + hi) / 2, float(np.linalg.norm(hi - lo)) / 2


def _render(m, d, view, size=420):
    az, el, _ = VIEWS[view]
    centre, radius = FRAME[id(m)]
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = centre
    cam.distance, cam.azimuth, cam.elevation = 2.6 * radius, az, el
    opt = mujoco.MjvOption()
    opt.sitegroup[:] = 1
    with mujoco.Renderer(m, size, size) as r:
        r.update_scene(d, cam, opt)
        rgb = r.render().copy()
        r.enable_depth_rendering()
        r.update_scene(d, cam, opt)
        depth = r.render().copy()
    rgb[depth >= depth.max() - 1e-6] = 255
    return rgb


def _moved(m, j):
    """A copy of the home state with joint j turned (or slid) in its positive direction."""
    d = S._home(m)
    lo, hi = m.jnt_range[j] if m.jnt_limited[j] else (-np.inf, np.inf)
    step = 0.6 if int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_HINGE) else 0.03
    q0 = d.qpos[m.jnt_qposadr[j]]
    q = min(q0 + step, hi) if hi > q0 + 1e-6 else q0 + step
    if m.neq:
        try:
            S._hold(S._quasistatic(m), d, {j: q}, 20)
        except Exception:
            d.qpos[m.jnt_qposadr[j]] = q
    else:
        d.qpos[m.jnt_qposadr[j]] = q
    mujoco.mj_kinematics(m, d)
    return d, q - q0


def sheet(xml: Path, out: Path):
    m = mujoco.MjModel.from_xml_path(str(xml))
    m.vis.global_.offwidth, m.vis.global_.offheight = 1000, 1000
    for g in range(m.ngeom):
        if int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_PLANE):
            m.geom_rgba[g, 3] = 0
    m.site_size[:, 0] = np.maximum(m.site_size[:, 0], 0.004 * max(m.stat.extent / 0.3, 1))
    m.site_rgba[:] = (0.9, 0.1, 0.1, 1)
    m.site_group[:] = 0
    home = S._home(m)
    mujoco.mj_kinematics(m, home)
    FRAME[id(m)] = _frame(m, home)
    joints = [j for j in range(m.njnt) if int(m.jnt_type[j]) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))]
    cols = 4
    rows = 1 + -(-len(joints) // cols)
    fig = plt.figure(figsize=(cols * 3.2, rows * 1.9 + 0.6), dpi=110)
    for k, v in enumerate(VIEWS):
        ax = fig.add_subplot(rows, 3, k + 1)
        ax.imshow(_render(m, home, v))
        ax.set_title(__import__("textwrap").fill(f"home pose, {VIEWS[v][2]}", 60), fontsize=6)
        ax.axis("off")
    for i, j in enumerate(joints):
        b = home.xaxis[j]
        view = ("front", "side", "top")[int(np.argmax(np.abs(b)))]
        d, dq = _moved(m, j)
        unit = "rad" if int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_HINGE) else "m"
        r, c = 1 + i // cols, i % cols
        pair = np.concatenate([_render(m, home, view, 300), _render(m, d, view, 300)], axis=1)
        ax = fig.add_subplot(rows, cols, r * cols + c + 1)
        ax.imshow(pair)
        ax.set_title(f"{m.joint(j).name}: home (left), {dq:+.2f} {unit} (right), {view} view", fontsize=6)
        ax.axis("off")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


PROMPT = """You are reviewing a robot model (MuJoCo MJCF) written for the brief below. You see renders, not the file.

The sheet: the first row shows the robot at its home (zero) pose from the front, the right side and above;
each caption says which way the image axes point in the world. Then, for every joint, a pair: the home pose
(left) and the same joint moved in its positive direction (right), viewed along the joint's axis; the caption
gives the joint's name and how far it moved. Red dots are sites. World conventions: x forward, y left, z up.

BRIEF:
{brief}

Does this model meet the brief? Check every joint's axis and which way positive motion moves the robot, which
way each knee or elbow bends, symmetry between sides, where joints sit and where the sites are. Reply with a
JSON object only: {{"verdict": "PASS" or "FAIL", "faults": ["one short line per fault, naming the joint or site"]}}."""


def _ask(model, brief, png):
    b64 = base64.b64encode(png.read_bytes()).decode()
    text = PROMPT.format(brief=brief)
    for attempt in range(6):
        try:
            if "/" in model and not model.startswith("anthropic/"):
                import openai
                base = os.environ["ANTHROPIC_BASE_URL"].rsplit("/anthropic", 1)[0] + "/v1"
                c = openai.OpenAI(base_url=base, api_key=os.environ["ANTHROPIC_API_KEY"], timeout=600)
                kw = {"reasoning_effort": "high"} if "gpt" in model else {}
                r = c.chat.completions.create(model=model, max_completion_tokens=16000, messages=[{"role": "user", "content": [
                    {"type": "text", "text": text},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}]}], **kw)
                return r.choices[0].message.content or ""
            import anthropic
            c = anthropic.Anthropic()
            r = c.messages.create(model=model, max_tokens=8000, messages=[{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}},
                {"type": "text", "text": text}]}])
            return "".join(b.text for b in r.content if b.type == "text")
        except Exception as e:  # noqa: BLE001
            if attempt == 5:
                return f"ERROR {type(e).__name__}: {e}"
            time.sleep(10 * (attempt + 1))


def _parse(ans: str) -> dict:
    m = re.search(r"\{.*\}", ans, re.S)
    try:
        j = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        j = {}
    v = str(j.get("verdict", "")).upper()
    if v not in ("PASS", "FAIL"):
        v = "FAIL" if re.search(r"\bFAIL\b", ans) else ("PASS" if re.search(r"\bPASS\b", ans) else "NONE")
    return {"verdict": v, "faults": j.get("faults", [])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["render", "ask", "aggregate"])
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--models", nargs="*", default=MODELS)
    a = ap.parse_args()
    if a.mode == "render":
        for rid, task, label, xmls in cases():
            for kind, xml in xmls.items():
                sheet(xml, SHEETS / f"{rid}__{kind}.png")
                print("rendered", rid, kind)
        return
    if a.mode == "ask":
        from concurrent.futures import ThreadPoolExecutor
        jobs = []
        for rid, task, label, xmls in cases():
            brief = json.loads((Q / "tasks" / f"{task}.json").read_text())["brief"]
            for kind in xmls:
                for model in a.models:
                    for s in range(a.samples):
                        f = OUT / model.replace("/", "_") / f"{rid}__{kind}__s{s}.json"
                        if not f.exists():
                            jobs.append((f, model, brief, SHEETS / f"{rid}__{kind}.png", rid, label, kind, s))

        def run(job):
            f, model, brief, png, rid, label, kind, s = job
            ans = _ask(model, brief, png)
            if ans.startswith("ERROR"):
                print("error", rid, kind, model, ans[:200])
                return
            p = _parse(ans)
            named = any(TARGET[label].lower() in str(x).lower() for x in p["faults"])
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps({"case": rid, "fault": label, "model_kind": kind, "model": model, "sample": s,
                                     **p, "names_target": named, "answer": ans}, indent=1) + "\n")
            print("done", rid, kind, model, s, p["verdict"])

        with ThreadPoolExecutor(8) as ex:
            list(ex.map(run, jobs))
        return
    res = {}
    for model in a.models:
        rows = [json.loads(f.read_text()) for f in (OUT / model.replace("/", "_")).glob("*.json")]
        fa = [r for r in rows if r["model_kind"] == "faulty"]
        co = [r for r in rows if r["model_kind"] == "correct"]
        res[model] = {"faulty_n": len(fa), "flagged": sum(r["verdict"] == "FAIL" for r in fa),
                      "flagged_and_named": sum(r["verdict"] == "FAIL" and r["names_target"] for r in fa),
                      "correct_n": len(co), "passed": sum(r["verdict"] == "PASS" for r in co),
                      "per_fault": {c: f"{sum(r['verdict'] == 'FAIL' and r['names_target'] for r in fa if r['case'] == c)}"
                                       f"/{sum(1 for r in fa if r['case'] == c)}" for c in sorted({r['case'] for r in fa})}}
    # Split by fault size: a flipped axis against the offsets and tilts of a few mm or degrees. A
    # hit names the faulty element in a FAIL answer; on the correct model the same is a false alarm.
    for model in a.models:
        rows = [json.loads(f.read_text()) for f in (OUT / model.replace("/", "_")).glob("*.json")]
        for grp in ("flip", "small"):
            for kind in ("faulty", "correct"):
                sel = [r for r in rows if r["model_kind"] == kind and ("flipped" in r["fault"]) == (grp == "flip")]
                res[model][f"{grp}_{kind}"] = [sum(r["verdict"] == "FAIL" and r["names_target"] for r in sel), len(sel)]
    (GEN / "vlm.json").write_text(json.dumps(res, indent=1) + "\n")
    name = {"claude-opus-5-5": "Opus 5.5", "azure/gpt-6.2-sol": "GPT-6.2 Sol"}
    lines = ["% Generated by paper/experiments/q2/vlm_baseline.py. Do not edit by hand.",
             r"\begin{tabular}{lcccc}", r"\toprule",
             r"& \multicolumn{2}{c}{Flipped axis (7)} & \multicolumn{2}{c}{Offset or tilt (12)} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
             r"Model & faulty & correct & faulty & correct \\", r"\midrule"]
    for model, r in res.items():
        cell = lambda k: f"{r[k][0]}/{r[k][1]}"
        lines.append(f"{name.get(model, model)} & {cell('flip_faulty')} & {cell('flip_correct')} & "
                     f"{cell('small_faulty')} & {cell('small_correct')} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "table_vlm.tex").write_text("\n".join(lines) + "\n")
    print(json.dumps({m: {k: v for k, v in r.items() if k != "per_fault"} for m, r in res.items()}, indent=1))


if __name__ == "__main__":
    main()
