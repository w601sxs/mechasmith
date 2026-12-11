"""The Articraft-10K joint sweep (audit.py) applied to our own bundled designs, for a like-for-like
comparison with tab:a10k_audit.

    uv run --with rtree python paper/experiments/a10k/audit_ours.py     # after building every design

Reads build/<design>/robot.xml and writes paper/generated/a10k_audit_ours.json.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "checker"))
from audit import sweep  # noqa: E402

DESIGNS = ["so101", "robotiq_2f85", "crazyflie2", "microduck", "microduck_jetpack", "go2", "g1", "duck_leg"]


def main():
    out = {}
    for d in DESIGNS:
        sw = sweep(ROOT / "build" / d / "robot.xml", {}, {})
        fr = [v for v in sw.values() if "usable_fraction" in v]
        out[d] = {"joints": len(fr),
                  **{f"{k}{s}": int(sum(v[f"usable_fraction{s}"] < t for v in fr))
                     for k, t in (("blocked", 0.999), ("over_half", 0.5)) for s in ("", "_lenient")},
                  "min_fraction": round(float(min((v["usable_fraction"] for v in fr), default=1.0)), 3)}
        print(d, out[d], flush=True)
    (ROOT / "paper" / "generated" / "a10k_audit_ours.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
