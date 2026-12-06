"""Compile an Articraft model.py to URDF with Articraft's own compiler (Q2 `articraft` interface).

Runs inside Articraft's environment (https://github.com/mattzh72/articraft, Apache 2.0):

    uv run --project $ARTICRAFT_ROOT python articraft_compile.py <model.py> <out_dir> basic|native

basic   export the URDF without Articraft's checks (what `basic` feedback means elsewhere: it builds)
native  Articraft's compile harness: its baseline QC (floating part groups, disconnected islands,
        real 3D overlaps at the current pose) and the script's run_tests(), with the compile
        signals rendered exactly as Articraft shows them to its own agent

Writes <out_dir>/robot.urdf on success (meshes live under the asset root Articraft picks for the
script) and prints the feedback text. Exit status 0 if a URDF was written.
"""
from __future__ import annotations

import sys
from pathlib import Path


def _record_allowances() -> dict:
    """Record the script's allow_overlap / allow_isolated_part calls (link names, as Articraft keys them)."""
    from sdk._core.v0._testing import core
    got = {"overlaps": [], "isolated": []}
    orig_o, orig_i = core.TestContextCoreMixin.allow_overlap, core.TestContextCoreMixin.allow_isolated_part

    def allow_overlap(self, link_a, link_b, *, reason, elem_a=None, elem_b=None):
        n = lambda x: None if x is None else core._named_ref(x, kind="x")
        got["overlaps"].append([n(link_a), n(link_b), n(elem_a), n(elem_b)])
        return orig_o(self, link_a, link_b, reason=reason, elem_a=elem_a, elem_b=elem_b)

    def allow_isolated_part(self, part, *, reason):
        got["isolated"].append(core._named_ref(part, kind="part"))
        return orig_i(self, part, reason=reason)
    core.TestContextCoreMixin.allow_overlap, core.TestContextCoreMixin.allow_isolated_part = allow_overlap, allow_isolated_part
    return got


def main():
    script, out, mode = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), sys.argv[3]
    root = Path(__import__("os").environ["ARTICRAFT_ROOT"]).resolve()
    sys.path.insert(0, str(root))
    from agent.compiler import compile_urdf_report
    from agent.feedback import compile_signal_bundle_from_exception, render_compile_signals

    out.mkdir(parents=True, exist_ok=True)
    allowed = _record_allowances() if mode in ("native", "audit") else None
    try:
        rep = compile_urdf_report(script, run_checks=(mode in ("native", "audit")))
    except BaseException as e:            # noqa: BLE001 - the agent's script may raise anything
        if mode in ("native", "audit"):
            print(render_compile_signals(compile_signal_bundle_from_exception(e)))
        else:
            print(f"model.py failed to compile: {type(e).__name__}: {e}")
        if mode != "audit":
            sys.exit(1)
        # audit (Articraft-10K): a published script whose tests call SDK helpers that have since been
        # removed still has a model; export it without the checks so the model itself can be judged.
        try:
            rep = compile_urdf_report(script, run_checks=False)
        except BaseException as e2:       # noqa: BLE001
            print(f"model.py failed to compile without checks: {type(e2).__name__}: {e2}")
            sys.exit(1)
        print("AUDIT: exported without checks")
    if allowed is not None:
        import json
        (out / "allowances.json").write_text(json.dumps(allowed))
    (out / "robot.urdf").write_text(rep.urdf_xml)
    if mode in ("native", "audit"):
        print(render_compile_signals(rep.signal_bundle))
        for w in rep.warnings:
            print(w)
    else:
        print("model.py compiled to URDF")


if __name__ == "__main__":
    main()
