"""Q2: one agent, one task, one interface. Writes runs/<task>/<condition>/s<seed>/result.json.

    python run.py --task tasks/rebuild_so101.json --condition mechasmith/report --seed 0 \
        --menagerie path/to/mujoco_menagerie [--model claude-opus-5-5] [--effort high]
    python run.py --oracle ...      # no API: submit the known answer, to test the pipeline

Conditions are an interface and a feedback level:

  interface   mjcf        the agent writes robot.xml (MuJoCo MJCF) by hand
              codecad     the agent writes build.py, which models parts with build123d and writes
                          robot.xml with mesh files
              mechasmith  the agent writes design.py with mechasmith; it is exported to robot.xml
  feedback    basic       the `run` tool says whether the deliverable builds and loads, with the error
              checker     also a `check` tool: the independent checker's JSON (any interface)
              report      mechasmith only: `run` returns mechasmith's own report (sweeps, tests)

Every condition gets the same tools otherwise (write_file, read_file, list_files, run, done), the
same turn budget and examples of the same robots in its own format where possible, and is scored
by score.py on the MJCF it ends with. Examples of the robot being rebuilt are withheld, and the
submitted files are scanned for references to them (`leak`).

The agent loop is a manual Messages API loop so that every condition sees identical tools and
budgets, tools run here (they build models locally), and --oracle can replace the model.
Server-side refusal fallbacks are off: a fallback would let another model finish the run, and
the run records which models served it.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "checker"))

INTERFACES = {"mjcf": "robot.xml", "codecad": "build.py", "mechasmith": "design.py"}
CONDITIONS = ["mjcf/basic", "mjcf/checker", "codecad/basic", "codecad/checker",
              "mechasmith/basic", "mechasmith/checker", "mechasmith/report"]
EXAMPLE_DESIGNS = ["duck_leg", "so101", "robotiq_2f85", "crazyflie2", "microduck", "go2", "g1"]
TIMEOUT = 900
OUT_CHARS = 6000
READ_CHARS = 20000

CUT_OFF = ("(Your previous reply hit the 16000-token output limit and was discarded, including its "
           "thinking. Deliberate less before you write files.)")

SYSTEM = """You are a robotics engineer building a simulation model of a robot. You work in a
directory with the tools write_file, read_file, list_files, run{check} and done. {how}
Read the examples in examples/ before you start. When the model meets the brief as well as you can
make it, call done. Units: millimetres in the brief; MuJoCo uses metres."""

HOW = {
    "mjcf": "Write the model as MuJoCo MJCF in robot.xml (mesh files, if any, under meshes/). "
            "`run` loads robot.xml with MuJoCo and reports errors or a summary.",
    "codecad": "Write build.py: a Python script that models the parts with build123d "
               "(https://build123d.readthedocs.io), exports them as mesh files under meshes/, and "
               "writes the MuJoCo MJCF model robot.xml that uses them. `run` executes build.py and "
               "loads robot.xml with MuJoCo.",
    "mechasmith": "Write the robot as a mechasmith design in design.py (docs/api.md is the API, "
                  "docs/AGENTS.md how to use it). `run` builds it and exports out/robot.xml.",
}
CHECK = (", check", " `check` runs an independent checker on the exported MJCF: floating parts, "
                    "detached bodies, overlapping parts and parts split in pieces.")


# ---------------------------------------------------------------- workspace

def setup(ws: Path, interface: str, task: dict):
    hide = set(task.get("hide", []))
    ex = ws / "examples"
    ex.mkdir(parents=True)
    for name in [n for n in EXAMPLE_DESIGNS if n not in hide]:
        if interface == "mechasmith":
            shutil.copy(ROOT / "designs" / f"{name}.py", ex / f"{name}.py")
        elif interface == "mjcf":
            src = ROOT / "build" / name / "robot.xml"
            if src.exists():
                shutil.copy(src, ex / f"{name}.xml")
    if interface == "codecad":
        shutil.copy(HERE / "examples" / "codecad_two_link.py", ex / "two_link.py")
    if interface == "mechasmith":
        (ws / "docs").mkdir()
        shutil.copy(ROOT / "docs" / "api.md", ws / "docs" / "api.md")
        shutil.copy(ROOT / "AGENTS.md", ws / "docs" / "AGENTS.md")
    brief = task["brief"] + ("\n\n" + json.dumps(task["facts"], indent=1) if "facts" in task else "")
    (ws / "BRIEF.md").write_text(brief + "\n")
    return brief


def _inside(ws: Path, path: str) -> Path:
    p = (ws / path).resolve()
    if ws.resolve() not in p.parents and p != ws.resolve():
        raise ValueError(f"{path} is outside the working directory")
    return p


def _tail(s: str) -> str:
    return s if len(s) <= OUT_CHARS else "...\n" + s[-OUT_CHARS:]


def _read(s: str, offset: int) -> str:
    """One part of a file: tool output is tailed, but files are read in full, part by part."""
    part = s[offset:offset + READ_CHARS]
    end = offset + len(part)
    if offset == 0 and end >= len(s):
        return part
    more = f"next part: offset={end}" if end < len(s) else "end of file"
    return f"[characters {offset}-{end} of {len(s)}; {more}]\n{part}"


def deliverable(ws: Path, interface: str) -> Path:
    return ws / "out" / "robot.xml" if interface == "mechasmith" else ws / "robot.xml"


def _load_summary(xml: Path) -> str:
    import mujoco
    try:
        m = mujoco.MjModel.from_xml_path(str(xml))
    except Exception as e:
        return f"MuJoCo could not load {xml.name}: {e}"
    return (f"{xml.name} loads: {m.nbody - 1} bodies, {m.njnt} joints, {m.nu} actuators, "
            f"{m.nsite} sites, mass {m.body_subtreemass[0] * 1000:.1f} g")


def tool_run(ws: Path, interface: str, feedback: str) -> str:
    env = {**os.environ, "PYTHONPATH": ""}
    if interface == "mjcf":
        x = ws / "robot.xml"
        return _load_summary(x) if x.exists() else "robot.xml does not exist yet"
    if interface == "codecad":
        if not (ws / "build.py").exists():
            return "build.py does not exist yet"
        p = subprocess.run([sys.executable, "build.py"], cwd=ws, capture_output=True, text=True,
                           timeout=TIMEOUT, env=env)
        head = f"build.py exited with {p.returncode}\n{_tail(p.stdout + p.stderr)}\n"
        x = ws / "robot.xml"
        return head + (_load_summary(x) if x.exists() else "robot.xml was not written")
    if not (ws / "design.py").exists():
        return "design.py does not exist yet"
    cmd = [sys.executable, "-m", "mechasmith.cli", "build", "design.py", "--out", "out"]
    if feedback != "report":
        cmd.append("--no-sweep")
    p = subprocess.run(cmd, cwd=ws, capture_output=True, text=True, timeout=TIMEOUT, env=env)
    if p.returncode != 0:
        return f"build failed:\n{_tail(p.stderr)}"
    if feedback == "report":
        rep = json.loads(p.stdout)
        for k in ("renders", "viewer", "scene", "urdf", "out", "design", "timing_s"):
            rep.pop(k, None)
        return "built out/robot.xml\n" + _tail(json.dumps(rep, indent=1))
    return "built out/robot.xml\n" + _load_summary(ws / "out" / "robot.xml")


def tool_check(ws: Path, interface: str) -> str:
    from checker import check
    x = deliverable(ws, interface)
    if not x.exists():
        return f"{x.relative_to(ws)} does not exist yet: call run first"
    r = check(str(x))
    r.pop("model", None)
    return _tail(json.dumps(r, indent=1))


def tools_for(feedback: str) -> list[dict]:
    t = [
        {"name": "write_file", "description": "Write a text file in the working directory (replaces it).",
         "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                          "required": ["path", "content"], "additionalProperties": False}, "strict": True},
        {"name": "read_file", "description": f"Read a text file in the working directory, {READ_CHARS} characters "
                                              "at a time from `offset` (default 0); says where the next part starts.",
         "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer"}},
                          "required": ["path"], "additionalProperties": False}, "strict": True},
        {"name": "list_files", "description": "List the files in the working directory.",
         "input_schema": {"type": "object", "properties": {}, "additionalProperties": False}, "strict": True},
        {"name": "run", "description": "Build the deliverable and load it with MuJoCo; returns errors or a summary.",
         "input_schema": {"type": "object", "properties": {}, "additionalProperties": False}, "strict": True},
        {"name": "done", "description": "Finish: the current deliverable is your answer.",
         "input_schema": {"type": "object", "properties": {}, "additionalProperties": False}, "strict": True},
    ]
    if feedback == "checker":
        t.insert(4, {"name": "check", "description": "Run the independent checker on the exported MJCF.",
                     "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
                     "strict": True})
    return t


def execute(ws: Path, interface: str, feedback: str, name: str, args: dict) -> tuple[str, bool]:
    try:
        if name == "write_file":
            p = _inside(ws, args["path"])
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(args["content"])
            return f"wrote {args['path']} ({len(args['content'])} chars)", False
        if name == "read_file":
            return _read(_inside(ws, args["path"]).read_text(), int(args.get("offset") or 0)), False
        if name == "list_files":
            return "\n".join(str(p.relative_to(ws)) for p in sorted(ws.rglob("*"))
                             if p.is_file() and "meshes" not in p.parts and "out" not in p.parts[:1]), False
        if name == "run":
            return tool_run(ws, interface, feedback), False
        if name == "check" and feedback == "checker":
            return tool_check(ws, interface), False
        return f"unknown tool {name}", True
    except subprocess.TimeoutExpired:
        return f"{name} timed out after {TIMEOUT} s", True
    except Exception as e:
        return f"{type(e).__name__}: {e}", True


# ---------------------------------------------------------------- agent loop

def agent(ws: Path, interface: str, feedback: str, brief: str, a) -> dict:
    import anthropic
    client = anthropic.Anthropic()
    chk = CHECK if feedback == "checker" else ("", "")
    system = SYSTEM.format(check=chk[0], how=HOW[interface] + chk[1])
    messages = [{"role": "user", "content": brief}]
    log = {"turns": 0, "input_tokens": 0, "output_tokens": 0, "served_by": [], "stop": None, "tool_calls": {}}
    transcript = ws.parent / "transcript.jsonl"
    while log["turns"] < a.max_turns:
        r = client.messages.create(model=a.model, max_tokens=16000, system=system, tools=tools_for(feedback),
                                   messages=messages, output_config={"effort": a.effort})
        log["turns"] += 1
        log["input_tokens"] += r.usage.input_tokens + (r.usage.cache_read_input_tokens or 0)
        log["output_tokens"] += r.usage.output_tokens
        if r.model not in log["served_by"]:
            log["served_by"].append(r.model)
        with transcript.open("a") as fh:
            fh.write(json.dumps({"turn": log["turns"], "stop": r.stop_reason,
                                 "content": [b.to_dict() for b in r.content]}) + "\n")
        if r.stop_reason == "max_tokens":
            # A cut-off turn is dropped (a truncated thinking or tool_use block cannot be sent back)
            # and the agent is told so; the run goes on within the turn budget.
            log["cut_off"] = log.get("cut_off", 0) + 1
            last = messages[-1]
            if isinstance(last["content"], str):
                last["content"] = [{"type": "text", "text": last["content"]}]
            last["content"] = last["content"] + [{"type": "text", "text": CUT_OFF}]
            continue
        messages.append({"role": "assistant", "content": r.content})
        if r.stop_reason in ("refusal", "end_turn"):
            log["stop"] = r.stop_reason
            break
        results, finished = [], False
        for b in r.content:
            if b.type != "tool_use":
                continue
            log["tool_calls"][b.name] = log["tool_calls"].get(b.name, 0) + 1
            if b.name == "done":
                finished = True
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": "ok"})
                continue
            out, err = execute(ws, interface, feedback, b.name, b.input)
            results.append({"type": "tool_result", "tool_use_id": b.id, "content": out, "is_error": err})
        messages.append({"role": "user", "content": results})
        if finished:
            log["stop"] = "done"
            break
    else:
        log["stop"] = "turn_budget"
    return log


# Our designs that answer a different reference: designs/so101.py follows the SO-ARM100
# repository's "old calibration" (zero pose: arm stretched out along -y), Menagerie's SO-101 the
# new one (a different zero pose), so its joints cannot match and it is no oracle for that task.
NOT_AN_ANSWER = {"rebuild_so101"}


def oracle(ws: Path, interface: str, task: dict, menagerie: Path) -> dict:
    """Submit the known answer: the reference MJCF itself, or our mechasmith design of the robot."""
    if interface == "mjcf" and task["kind"] == "rebuild":
        src = menagerie / task["reference"]
        for p in src.parent.iterdir():
            dst = ws / p.name
            (shutil.copytree if p.is_dir() else shutil.copy)(p, dst)
        shutil.copy(src, ws / "robot.xml")
    elif interface == "mechasmith" and task["kind"] == "rebuild" and \
            (ROOT / "designs" / f"{task['hide'][0]}.py").exists() and task["id"].endswith(task["hide"][0]) and \
            task["id"] not in NOT_AN_ANSWER:
        shutil.copy(ROOT / "designs" / f"{task['hide'][0]}.py", ws / "design.py")
        print(tool_run(ws, interface, "basic")[:300])
    else:
        return {"stop": "no_oracle"}
    return {"stop": "oracle"}


def leaked(ws: Path, task: dict) -> bool:
    words = list(task.get("hide", [])) + ["designs/", "EXAMPLES", "mechasmith.cli", "menagerie"]
    for p in ws.rglob("*.py"):
        if "examples" in p.parts:
            continue
        s = p.read_text(errors="ignore")
        if any(w in s for w in words):
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=Path, required=True)
    ap.add_argument("--condition", choices=CONDITIONS, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--menagerie", type=Path, required=True)
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--max-turns", type=int, default=60)
    ap.add_argument("--runs", type=Path, default=HERE / "runs")
    ap.add_argument("--oracle", action="store_true")
    a = ap.parse_args()
    task = json.loads(a.task.read_text())
    interface, feedback = a.condition.split("/")
    run_dir = a.runs / task["id"] / a.condition.replace("/", "_") / (f"s{a.seed}" + ("_oracle" if a.oracle else ""))
    if (run_dir / "result.json").exists():
        print(f"done already: {run_dir}")
        return
    shutil.rmtree(run_dir, ignore_errors=True)
    ws = run_dir / "ws"
    ws.mkdir(parents=True)
    brief = setup(ws, interface, task)
    t0 = time.time()
    log = oracle(ws, interface, task, a.menagerie) if a.oracle else agent(ws, interface, feedback, brief, a)
    if log["stop"] == "no_oracle":
        shutil.rmtree(run_dir)
        print(f"no oracle for {task['id']} {a.condition}")
        return
    if interface == "codecad" and (ws / "build.py").exists() and not a.oracle:
        tool_run(ws, interface, feedback)          # the final build.py defines the answer
    if interface == "mechasmith" and (ws / "design.py").exists() and not a.oracle:
        tool_run(ws, interface, "basic")
    from score import score
    x = deliverable(ws, interface)
    sc = score(x, task, a.menagerie) if x.exists() else {"task": task["id"], "loads": False, "valid": False,
                                                          "solved": False, "error": "no deliverable"}
    result = {"task": task["id"], "condition": a.condition, "seed": a.seed, "model": None if a.oracle else a.model,
              "effort": a.effort, "oracle": a.oracle, "wall_s": round(time.time() - t0, 1),
              "leak": leaked(ws, task), **log, "score": sc}
    (run_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["score"]))


if __name__ == "__main__":
    main()
