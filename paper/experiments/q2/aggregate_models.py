"""Aggregate the agent-model study (grid_models.sh) and the repair loop (grid_repair.sh).

    python aggregate_models.py     # copies scores to results_models/, writes paper/generated/models.json,
                                   # table_models.tex, table_hard.tex, repair.json and table_repair.tex

Models: Opus 5.5 (runs_grid: its intent and held-out runs, seeds 0-2, and its hard runs), GPT-6.2 Sol,
DeepSeek V4 Pro and Claude Haiku 5.5 (runs_models/<model>/), each on the under-specified (intent_*),
held-out (heldout_*) and hard (hard_*) briefs under mjcf/basic, mjcf/checker, codecad/checker and
mechasmith/report, 3 seeds. A run is a connectivity fault if the checker finds floating, detached,
overlapping or split parts; an intent fault if it fails a requirement of the brief (specify tasks) or
a joint, sign or mass of the reference (held-out rebuilds). Rates come with Wilson 95% intervals.
Without the untracked workspaces the committed results_models/ is read instead.
"""
from __future__ import annotations

import json
from collections import defaultdict
from math import sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent
GEN = HERE.parents[1] / "generated"
OUT = HERE / "results_models"
CONDITIONS = ["mjcf/basic", "mjcf/checker", "codecad/checker", "mechasmith/report"]
MODELS = {"claude-opus-5-5": "Opus 5.5", "azure/gpt-6.2-sol": "GPT-6.2 Sol",
          "azure/DeepSeek-V4-Pro": "DeepSeek V4 Pro", "claude-haiku-5-5": "Haiku 5.5"}
GROUPS = {"intent": "Under-specified", "heldout": "Held-out", "hard": "Hard"}
KINDS = [  # (key, label, predicate on a requirement name)
    ("axis", "Axis direction", lambda k: k.startswith("axis_") or k in ("parallel", "horizontal")),
    ("sign", "Wrong way (bend, sign)", lambda k: k in ("bends_back", "moves")),
    ("place", "Joint line, plane, mirror",
     lambda k: k in ("vertical_line", "mirror", "axle_centred", "intersect") or k.startswith("coaxial_")),
    ("loop", "Closed loop, coupling", lambda k: k.startswith("drive_") or k == "sweep"),
    ("site", "Contact or tool site", lambda k: k in ("ground_sites", "tip_site", "foot_lowest")),
    ("type", "Base, joint type, reach", lambda k: k in ("floating", "fixed_base", "continuous", "hinges", "reach")),
]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, c - h), min(1.0, c + h))


def kinds(r: dict) -> set[str]:
    s = r["score"]
    if not s.get("loads"):
        return {"noload"}
    out = set() if s.get("valid") else {"connect"}
    if r["task"].startswith("heldout_"):          # a rebuild: the reference's joints, signs and mass
        if s.get("joints_missing"):
            out.add("type")
        if not s.get("sign_ok", True):
            out.add("sign")
        if s.get("joint_success", 1.0) < 1.0 and s.get("sign_ok", True):
            out.add("place")
        if s.get("mass_err", 0) >= 0.10:
            out.add("mass")
        return out
    for k, ok in s.get("requirements", {}).items():
        if not ok:
            out |= {key for key, _, f in KINDS if f(k)}
    return out


INTENT = {key for key, _, _ in KINDS} | {"mass"}


def collect() -> list[dict]:
    rows = []
    if (HERE / "runs_grid").is_dir():
        OUT.mkdir(exist_ok=True)
        srcs = [(p, "claude-opus-5-5") for g in ("intent_", "heldout_", "hard_")
                for p in sorted((HERE / "runs_grid").glob(f"{g}*/*/s[012]/result.json"))]
        for d in sorted((HERE / "runs_models").glob("*")) if (HERE / "runs_models").is_dir() else []:
            srcs += [(p, None) for p in sorted(d.glob("*/*/s*/result.json"))]
        for p, model in srcs:
            r = json.loads(p.read_text())
            if r["condition"] not in CONDITIONS:
                continue
            r["model"] = model or r["model"]
            slim = {k: r.get(k) for k in ("task", "condition", "seed", "model", "stop", "turns", "input_tokens",
                                          "output_tokens", "wall_s", "leak", "score")}
            name = f"{r['model'].replace('/', '_')}__{r['task']}__{r['condition'].replace('/', '_')}__s{r['seed']}.json"
            (OUT / name).write_text(json.dumps(slim, indent=1) + "\n")
    return [json.loads(p.read_text()) for p in sorted(OUT.glob("*.json"))]


def main():
    rs = collect()
    agg = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))   # model -> group -> counter
    per = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))   # model -> condition -> counter (all groups)
    hard = defaultdict(lambda: defaultdict(lambda: [0, 0]))            # model -> hard task -> [solved, n]
    hard_kinds = defaultdict(lambda: defaultdict(int))
    for r in rs:
        m, g = r["model"], r["task"].split("_")[0]
        ks = kinds(r)
        for bucket in (agg[m][g], per[m][r["condition"]]):
            bucket["n"] += 1
            bucket["connect"] += "connect" in ks or "noload" in ks
            bucket["intent"] += bool(ks & INTENT)
            bucket["solved"] += bool(r["score"].get("solved"))
            bucket["tokens"] += (r.get("input_tokens") or 0) + (r.get("output_tokens") or 0)
            for k in ks:
                bucket[f"k_{k}"] += 1
        if g == "hard":
            hard[m][r["task"]][0] += bool(r["score"].get("solved"))
            hard[m][r["task"]][1] += 1
            for k in ks:
                hard_kinds[m][k] += 1
    out = {"models": {}, "per_condition": {}, "hard_per_task": {}, "hard_kinds": {}}
    for m in MODELS:
        if m not in agg:
            continue
        out["models"][m] = {}
        for g, c in agg[m].items():
            n = c["n"]
            out["models"][m][g] = {**dict(c), "intent_rate": round(c["intent"] / n, 3),
                                   "intent_ci": [round(x, 3) for x in wilson(c["intent"], n)],
                                   "connect_rate": round(c["connect"] / n, 3),
                                   "solved_rate": round(c["solved"] / n, 3)}
        out["per_condition"][m] = {cnd: dict(v) for cnd, v in per[m].items()}
        out["hard_per_task"][m] = {t: f"{v[0]}/{v[1]}" for t, v in hard[m].items()}
        out["hard_kinds"][m] = dict(hard_kinds[m])
    (GEN / "models.json").write_text(json.dumps(out, indent=1) + "\n")

    ms = [m for m in MODELS if m in agg]
    pct = lambda k, n: f"{round(100 * k / n)}" if n else "--"
    lines = [r"% Generated by paper/experiments/q2/aggregate_models.py. Do not edit by hand.",
             r"\begin{tabular}{l" + "rrr" * len(GROUPS) + "}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{GROUPS[g]}}}" for g in GROUPS) + r" \\",
             " ".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(GROUPS))),
             "Model & " + " & ".join(["conn. & intent & solved"] * len(GROUPS)) + r" \\", r"\midrule"]
    for m in ms:
        cells = []
        for g in GROUPS:
            c = agg[m].get(g, {"n": 0})
            n = c["n"]
            cells += [pct(c.get("connect", 0), n), pct(c.get("intent", 0), n), f"{c.get('solved', 0)}/{n}" if n else "--"]
        lines.append(MODELS[m] + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "table_models.tex").write_text("\n".join(lines) + "\n")

    tasks = sorted({t for m in ms for t in hard[m]})
    short = lambda t: t.removeprefix("hard_").replace("_", " ")
    lines = [r"% Generated by paper/experiments/q2/aggregate_models.py. Do not edit by hand.",
             r"\begin{tabular}{l" + "c" * len(ms) + "}", r"\toprule",
             "Hard brief & " + " & ".join(MODELS[m] for m in ms) + r" \\", r"\midrule"]
    for t in tasks:
        lines.append(short(t).capitalize() + " & " + " & ".join(
            f"{hard[m][t][0]}/{hard[m][t][1]}" if t in hard[m] else "--" for m in ms) + r" \\")
    lines.append(r"\midrule")
    for key, label, _ in KINDS:
        lines.append(label + " & " + " & ".join(str(hard_kinds[m].get(key, 0)) for m in ms) + r" \\")
    lines.append("Connectivity fault & " + " & ".join(str(hard_kinds[m].get("connect", 0)) for m in ms) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "table_hard.tex").write_text("\n".join(lines) + "\n")
    repair()
    print(json.dumps(out["models"], indent=1))


def repair():
    """The repair loop: of the runs given one injected fault, how many end solved, per model and condition."""
    root = HERE / "runs_repair"
    rec = HERE / "results_repair"
    if root.is_dir():
        rec.mkdir(exist_ok=True)
        for p in sorted(root.glob("*/*/*/s*/result.json")):
            r = json.loads(p.read_text())
            slim = {k: r.get(k) for k in ("task", "condition", "seed", "model", "stop", "turns", "input_tokens",
                                          "output_tokens", "score")}
            (rec / f"{r['model'].replace('/', '_')}__{r['task']}__{r['condition'].replace('/', '_')}__s{r['seed']}.json"
             ).write_text(json.dumps(slim, indent=1) + "\n")
    rs = [json.loads(p.read_text()) for p in sorted(rec.glob("*.json"))] if rec.is_dir() else []
    conds = ["mjcf/basic", "mjcf/checker", "mjcf/spec"]
    # Two settings: told the model may have errors (repair_*) or only asked to deliver it (repairnh_*,
    # added after review). Per model, setting and condition: [solved, n, broke connectivity, intent left].
    c = defaultdict(lambda: [0, 0, 0, 0])
    per_fault = defaultdict(lambda: [0, 0])
    for r in rs:
        s = r["score"]
        setting = "nohint" if r["task"].startswith("repairnh_") else "hint"
        x = c[(r["model"], setting, r["condition"])]
        x[0] += bool(s.get("solved"))
        x[1] += 1
        x[2] += not s.get("valid", False)
        x[3] += bool(kinds(r) & INTENT)
        y = per_fault[(r["model"], r["task"], r["condition"])]
        y[0] += bool(s.get("solved"))
        y[1] += 1
    out = {}
    for (m, st, cnd), v in c.items():
        out.setdefault(m, {}).setdefault(st, {})[cnd] = {"fixed": v[0], "n": v[1], "invalid": v[2], "intent_left": v[3]}
    out["per_fault"] = {}
    for (m, t, cnd), v in per_fault.items():
        out["per_fault"].setdefault(m, {}).setdefault(t, {})[cnd] = f"{v[0]}/{v[1]}"
    (GEN / "repair.json").write_text(json.dumps(out, indent=1) + "\n")
    ms = [m for m in MODELS if any(k[0] == m for k in c)]

    def cell(m, st, cnd):
        v = c.get((m, st, cnd))
        if not v or not v[1]:
            return "--"
        return f"{v[0]}" + (f" ({v[3]})" if st == "nohint" else "")
    lines = [r"% Generated by paper/experiments/q2/aggregate_models.py. Do not edit by hand.",
             r"\begin{tabular}{lcccccc}", r"\toprule",
             r"& \multicolumn{3}{c}{Told it may have errors} & \multicolumn{3}{c}{Only asked to deliver it} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
             r"Model & run & +chk & +spec & run & +chk & +spec \\", r"\midrule"]
    for m in ms:
        lines.append(MODELS[m] + " & " + " & ".join(cell(m, st, cnd) for st in ("hint", "nohint") for cnd in conds)
                     + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "table_repair.tex").write_text("\n".join(lines) + "\n")

if __name__ == "__main__":
    main()
