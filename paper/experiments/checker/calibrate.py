"""How often does the checker flag models that are right? (paper, app:checker)

    python calibrate.py --menagerie path/to/mujoco_menagerie [--out ../../generated/calibrate.json]

Runs the checker on the reference models from
MuJoCo Menagerie (written by hand from vendor CAD, none by us) and on our exported designs, and
writes one row per model with every flag it raises. A flag on a reference model is either a
false positive of the checker or a real defect of the reference; the rows list them so they can
be told apart by looking. With several --touch values it shows how the connection flags on the
references fall as the touch tolerance grows (visual meshes of real robots have small gaps).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
from checker import check  # noqa: E402

MENAGERIE = ["robotstudio_so101/so101.xml", "trs_so_arm100/so_arm100.xml", "robotiq_2f85/2f85.xml",
             "bitcraze_crazyflie_2/cf2.xml", "unitree_go2/go2.xml", "unitree_g1/g1.xml"]
OURS = ["duck_leg", "so101", "robotiq_2f85", "crazyflie2", "microduck", "microduck_jetpack", "go2", "g1"]


def row(source: str, name: str, xml: Path, touch: float) -> dict:
    t = time.time()
    r = check(str(xml), touch_mm=touch)
    return {"source": source, "model": name, "touch_mm": touch, "valid": r["valid"], "parts": r["parts"], "pieces": r["pieces"],
            "pins": r["pins"], "floating": r["floating_parts"], "detached": r["detached_bodies"],
            "split_bodies": r["split_bodies"], "overlaps": r["overlaps"], "split_parts": r["split_parts"],
            "seconds": round(time.time() - t, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--menagerie", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "paper" / "generated" / "calibrate.json")
    ap.add_argument("--only", choices=["menagerie", "ours"])
    ap.add_argument("--touch", type=float, nargs="+", default=[0.2], help="touch tolerances to try, mm")
    a = ap.parse_args()
    rows = []
    if a.only != "ours":
        rows += [row("menagerie", Path(p).stem, a.menagerie / p, t) for t in a.touch for p in MENAGERIE]
    if a.only != "menagerie":
        rows += [row("mechasmith", d, ROOT / "build" / d / "robot.xml", t) for t in a.touch for d in OURS]
    for r in rows:
        print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in r.items()}), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
