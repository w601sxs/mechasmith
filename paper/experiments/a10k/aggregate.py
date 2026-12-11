"""Tables for the Articraft-10K experiments.

    python aggregate.py     # -> paper/generated/{a10k_q2.json, table_a10k_audit.tex, table_a10k_q2.tex,
                            #    a10k2_q2.json, table_a10k2_q2.tex}

Audit: results/*.json (audit.py). Same prompts: q2/runs_grid/a10k_*/<condition>/s*/result.json
(grid_a10k.sh) and published/*.json (the dataset's own asset for each prompt, score_published.py).

The agent run workspaces (q2/runs_grid*) are not in the repository. When they are present this
script snapshots each run's task, condition, seed, tokens, turns and score into runs.json (which is
committed); when they are absent it reads runs.json instead, so a fresh clone reproduces the tables.

Fresh prompts (a10k2_*, grid_a10k2.sh): 45 prompts none of the first runs saw, mechasmith frozen, and four
conditions so that feedback is matched both ways (mechasmith with and without its report, Articraft with
its own signals and with the joint sweep). Snapshotted under "fresh" in runs.json.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from scipy.stats import fisher_exact

HERE = Path(__file__).resolve().parent
GEN = HERE.parents[1] / "generated"
RUNS = HERE.parent / "q2" / "runs_grid"
OLD_RUNS = HERE.parent / "q2" / "runs_grid_a10k_hinge_workaround"
SNAPSHOT = HERE / "runs.json"
CONDS = [("mechasmith_report", "\\ms{} (report)"), ("articraft_native", "Articraft SDK (native)"),
         ("published", "Articraft-10K asset")]
KINDS = {"robotic_arms": "arm", "serial_elbow_arm": "arm", "shoulderelbowwrist_arm": "arm",
         "multisegment_foldout_arm": "arm", "cantilever_articulated_arm": "arm",
         "radial_arm_with_sliding_carriage": "arm", "opposed_twinslide_gripper": "gripper",
         "robotic_leg": "leg", "drone": "drone"}


def kind(task_id: str) -> str:
    return KINDS[task_id.split("_", 1)[1].rsplit("_", 1)[0]]


def slides(task_id: str) -> bool:
    t = json.loads((HERE.parent / "q2" / "tasks" / f"{task_id}.json").read_text())
    return t["requires"]["prismatic"][0] > 0


def _scan(root: Path, prefix: str = "a10k_") -> list[dict]:
    out = []
    for p in sorted(root.glob(f"{prefix}*/*/s*/result.json")):
        r = json.loads(p.read_text())
        out.append({"task": r["task"], "cond": p.parent.parent.name, "seed": r["seed"], "score": r["score"],
                    "tokens": (r.get("input_tokens") or 0) + (r.get("output_tokens") or 0), "turns": r.get("turns")})
    return out


def agent_runs() -> dict[str, list[dict]]:
    """{"grid": [...], "hinge_workaround": [...]} from the workspaces if present, else from runs.json."""
    if RUNS.is_dir():
        snap = {"grid": _scan(RUNS), "hinge_workaround": _scan(OLD_RUNS) if OLD_RUNS.is_dir() else [],
                "fresh": _scan(RUNS, "a10k2_")}
        if not snap["hinge_workaround"] and SNAPSHOT.exists():
            snap["hinge_workaround"] = json.loads(SNAPSHOT.read_text())["hinge_workaround"]
        SNAPSHOT.write_text(json.dumps(snap, indent=0, sort_keys=True) + "\n")
        return snap
    if not SNAPSHOT.exists():
        raise SystemExit(f"neither {RUNS} nor {SNAPSHOT} exists: nothing to aggregate")
    return json.loads(SNAPSHOT.read_text())


def rows(which: str = "grid") -> list[dict]:
    out = list(agent_runs().get(which, []))
    prefix = "a10k_" if which == "grid" else "a10k2_"
    for p in sorted((HERE / "published").glob(f"{prefix}*.json")):
        r = json.loads(p.read_text())
        out.append({"task": r["task"], "cond": "published", "seed": 0, "score": r["score"], "tokens": None, "turns": None})
    return out


METRICS = ["loads", "valid", "valid_lenient", "requirements", "reaches_limits", "reaches_limits_lenient",
           "solved", "solved_lenient"]


def flag(s: dict, k: str) -> bool:
    if k == "requirements":
        return bool(s.get("requirements")) and all(s["requirements"].values())
    return bool(s.get(k))


def q2() -> dict:
    rs = rows()
    res = {}
    for c, _ in CONDS:
        mine = [r for r in rs if r["cond"] == c]
        if not mine:
            continue
        d = {"n": len(mine), **{k: sum(flag(r["score"], k) for r in mine) for k in METRICS}}
        toks = sorted(r["tokens"] for r in mine if r["tokens"])
        d["median_tokens"] = toks[len(toks) // 2] if toks else None
        by = defaultdict(lambda: [0, 0])
        for r in mine:
            by[kind(r["task"])][0] += flag(r["score"], "solved_lenient")
            by[kind(r["task"])][1] += 1
        d["solved_lenient_by_kind"] = {k: v for k, v in sorted(by.items())}
        # mechasmith has no prismatic joint: the prompts that ask for none, on their own
        rot = [r for r in mine if not slides(r["task"])]
        d["no_slide"] = {"n": len(rot), **{k: sum(flag(r["score"], k) for r in rot) for k in ("valid", "solved", "solved_lenient")}}
        sl = [r for r in mine if slides(r["task"])]
        d["slide"] = {"n": len(sl), **{k: sum(flag(r["score"], k) for r in sl) for k in ("valid", "solved", "solved_lenient")}}
        res[c] = d
    # the slide prompts' first mechasmith runs, before asm.slide existed (a hinge patched into a slide)
    old = [r["score"] for r in agent_runs()["hinge_workaround"] if r["cond"] == "mechasmith_report"]
    if old:
        res["mechasmith_report_before_slide"] = {"n": len(old), **{k: sum(flag(s, k) for s in old)
                                                                  for k in ("valid", "solved", "solved_lenient")}}
    if "mechasmith_report" in res and "articraft_native" in res:
        a, b = res["mechasmith_report"], res["articraft_native"]
        for k in ("solved", "solved_lenient", "reaches_limits_lenient"):
            _, p = fisher_exact([[a[k], a["n"] - a[k]], [b[k], b["n"] - b[k]]])
            res[f"fisher_p_{k}"] = round(float(p), 4)
    return res


FRESH = [("mechasmith_report", "\\ms{} (report)"), ("mechasmith_basic", "\\ms{} (basic)"),
         ("articraft_sweep", "Articraft SDK (native + sweep)"), ("articraft_native", "Articraft SDK (native)"),
         ("published", "Articraft-10K asset")]


def fresh() -> dict:
    """The fresh prompts: solved counts per condition, tokens, and Fisher tests at matched feedback."""
    rs = rows("fresh")
    res = {}
    for c, _ in FRESH:
        mine = [r for r in rs if r["cond"] == c]
        if not mine:
            continue
        d = {"n": len(mine), **{k: sum(flag(r["score"], k) for r in mine) for k in METRICS}}
        toks = sorted(r["tokens"] for r in mine if r["tokens"])
        d["median_tokens"] = toks[len(toks) // 2] if toks else None
        d["failed_by"] = {k: sum(not flag(r["score"], k) for r in mine)
                          for k in ("loads", "valid_lenient", "requirements", "reaches_limits_lenient")}
        res[c] = d
    pairs = [("mechasmith_report", "articraft_sweep"), ("mechasmith_basic", "articraft_native"),
             ("mechasmith_report", "articraft_native"), ("articraft_sweep", "articraft_native"),
             ("mechasmith_report", "mechasmith_basic")]
    for x, y in pairs:
        if x in res and y in res:
            for k in ("solved", "solved_lenient"):
                a, b = res[x], res[y]
                _, p = fisher_exact([[a[k], a["n"] - a[k]], [b[k], b["n"] - b[k]]])
                res[f"fisher_p_{k}_{x}_vs_{y}"] = round(float(p), 4)
    return res


def fresh_table(res: dict) -> str:
    out = ["% Generated by paper/experiments/a10k/aggregate.py. Do not edit by hand.",
           "\\begin{tabular}{lrrrrr}", "\\toprule",
           "Source (45 fresh prompts) & valid & joints & reach & solved, strict / lenient & median tokens \\\\",
           "\\midrule"]
    for c, label in FRESH:
        if c not in res:
            continue
        d = res[c]
        tok = f"{d['median_tokens'] / 1e6:.2f}\\,M" if d.get("median_tokens") else "--"
        out.append(f"{label} & {d['valid_lenient']}/{d['n']} & {d['requirements']}/{d['n']} & "
                   f"{d['reaches_limits_lenient']}/{d['n']} & {d['solved']}/{d['n']}, {d['solved_lenient']}/{d['n']} & {tok} \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(out) + "\n"


def pct(a, n):
    return f"{a}/{n} ({round(100 * a / n)}\\%)" if n else "--"


def audit_table(s: dict) -> str:
    q = s["passed_articraft_qc"]
    n = q["n"]
    lines = [("valid at rest", "valid", "valid_lenient"),
             ("a part floating or detached", "floating", "floating_lenient"),
             ("an overlap at rest", "overlap", "overlap_lenient"),
             ("a joint blocked before its limit", "joint_blocked", "joint_blocked_lenient"),
             ("\\quad over more than half its range", "joint_half_blocked", "joint_half_blocked_lenient"),
             ("sound (valid, every joint reaches its limits)", "sound", "sound_lenient")]
    out = ["% Generated by paper/experiments/a10k/aggregate.py. Do not edit by hand.",
           "\\begin{tabular}{lrr}", "\\toprule", f"Records passing Articraft's QC (of {s['all']['n']}) & strict & lenient \\\\",
           "\\midrule"]
    for label, k, kl in lines:
        out.append(f"{label} & {pct(q[k], n)} & {pct(q[kl], n)} \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(out) + "\n"


def q2_table(res: dict) -> str:
    def f(a, n):
        return f"{a}/{n}" if n else "--"
    out = ["% Generated by paper/experiments/a10k/aggregate.py. Do not edit by hand.",
           "\\begin{tabular}{lrrrrrr}", "\\toprule",
           "& \\multicolumn{2}{c}{All 45 prompts} & \\multicolumn{2}{c}{35 without a slide} & \\multicolumn{2}{c}{10 with a slide} \\\\",
           "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
           "Source & strict & lenient & strict & lenient & strict & lenient \\\\", "\\midrule"]
    for c, label in CONDS:
        if c not in res:
            continue
        d, a, b = res[c], res[c]["no_slide"], res[c]["slide"]
        out.append(f"{label} & {f(d['solved'], d['n'])} & {f(d['solved_lenient'], d['n'])} & {f(a['solved'], a['n'])} & "
                   f"{f(a['solved_lenient'], a['n'])} & {f(b['solved'], b['n'])} & {f(b['solved_lenient'], b['n'])} \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(out) + "\n"


def main():
    s = json.loads((GEN / "a10k.json").read_text())
    (GEN / "table_a10k_audit.tex").write_text(audit_table(s))
    res = q2()
    (GEN / "a10k_q2.json").write_text(json.dumps(res, indent=1))
    if res:
        (GEN / "table_a10k_q2.tex").write_text(q2_table(res))
    print(json.dumps(res, indent=1))
    fr = fresh()
    if fr:
        (GEN / "a10k2_q2.json").write_text(json.dumps(fr, indent=1))
        (GEN / "table_a10k2_q2.tex").write_text(fresh_table(fr))
        print(json.dumps(fr, indent=1))


if __name__ == "__main__":
    main()
